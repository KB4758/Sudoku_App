import random
import torch
torch.set_num_threads(8)
import os

from model import SudokuAI
from environment import create_puzzle, step


# Training settings
blanks = 2
batch_size = 128
iterations = 10000
training_puzzle_count = 10000
test_puzzle_count = 500
evaluation_interval = 100
entropy_coefficient = 0.1
learning_rate = 0.001
target_accuracy = 0.95



# Create model and optimizer
model = SudokuAI()
optimizer = torch.optim.Adam(
    model.parameters(), lr=learning_rate
)

start_iteration = 0


# Load previous training
if os.path.exists("checkpoint.pth"):
    checkpoint = torch.load("checkpoint.pth")

    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])

    start_iteration = checkpoint["iteration"]

    print(f"Resuming from iteration {start_iteration}")

elif os.path.exists("model.pth"):
    model.load_state_dict(torch.load("model.pth"))

    print("Loaded previous model weights")


# Apply current learning rate
for group in optimizer.param_groups:
    group["lr"] = learning_rate


# Generate puzzles
print(f"Generating puzzles with {blanks} blanks...")

training_boards = [
    create_puzzle(blanks)
    for _ in range(training_puzzle_count)
]

test_boards = [
    create_puzzle(blanks)
    for _ in range(test_puzzle_count)
]


def get_predictions(boards):

    # Convert boards into a tensor
    inputs = torch.tensor(boards).reshape(-1, 81)

    # Find the first empty cell in each board
    positions = (inputs == 0).long().argmax(dim=1)

    # Forward pass
    outputs = model(inputs)

    # Extract predictions for selected cells
    scores = outputs[
        torch.arange(len(boards)), positions
    ]

    return scores, positions


def evaluate():

    model.eval()

    first_correct = 0
    completed = 0

    with torch.no_grad():

        # Evaluate in batches
        for start in range(0, len(test_boards), batch_size):

            boards = [
                [row.copy() for row in board]
                for board in test_boards[start:start + batch_size]
            ]

            # Attempt every missing cell
            for move in range(blanks):

                if not boards:
                    break

                scores, positions = get_predictions(boards)

                numbers = scores.argmax(dim=1) + 1

                remaining = []

                for board, position, number in zip(
                    boards,
                    positions.tolist(),
                    numbers.tolist()
                ):

                    reward, done = step(
                        board,
                        position // 9,
                        position % 9,
                        number
                    )

                    if reward > 0:

                        if move == 0:
                            first_correct += 1

                        if done:
                            completed += 1
                        else:
                            remaining.append(board)

                boards = remaining

    model.train()

    first_accuracy = first_correct / len(test_boards)
    completion_accuracy = completed / len(test_boards)

    return first_accuracy, completion_accuracy


def save_checkpoint(iteration):

    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "iteration": iteration,
        "blanks": blanks
    }, "checkpoint.pth")


# Training loop
print("Starting training...")

for iteration in range(
    start_iteration + 1,
    start_iteration + iterations + 1
):

    # Select and copy training puzzles
    boards = [
        [row.copy() for row in board]
        for board in random.sample(training_boards, batch_size)
    ]

    total_entropy = 0
    total_moves = 0

    optimizer.zero_grad()

    # Attempt every missing cell
    for move in range(blanks):

        if not boards:
            break

        scores, positions = get_predictions(boards)

        distribution = torch.distributions.Categorical(
            logits=scores
        )

        actions = distribution.sample()

        rewards = []
        remaining = []

        # Evaluate each move
        for board, position, action in zip(
            boards,
            positions.tolist(),
            actions.tolist()
        ):

            reward, done = step(
                board,
                position // 9,
                position % 9,
                action + 1
            )

            rewards.append(reward)

            # Continue solving if the move was successful
            if reward > 0 and not done:
                remaining.append(board)

        rewards = torch.tensor(
            rewards, dtype=torch.float32
        )

        # Normalize rewards
        rewards = (rewards > 0).float()

        advantage = rewards - 0.5

        # Calculate policy loss
        policy_loss = -(
            distribution.log_prob(actions) * advantage
        ).sum()

        # Encourage exploration
        entropy = distribution.entropy().sum()

        loss = policy_loss - entropy_coefficient * entropy

        # Accumulate gradients
        loss.backward()

        total_entropy += entropy.item()
        total_moves += len(boards)

        boards = remaining

    # Average gradients across attempted moves
    for parameter in model.parameters():
        if parameter.grad is not None:
            parameter.grad.div_(total_moves)

    # Update weights
    optimizer.step()

    # Evaluate and save
    if (iteration % evaluation_interval == 0
            or iteration == start_iteration + iterations):

        first_accuracy, accuracy = evaluate()

        average_entropy = total_entropy / total_moves

        print(
            f"Iteration {iteration}: "
            f"First move: {first_accuracy:.1%} | "
            f"Completed: {accuracy:.1%} | "
            f"Entropy: {average_entropy:.3f}"
        )

        save_checkpoint(iteration)

        if accuracy >= target_accuracy:
            break


# Save final weights
torch.save(model.state_dict(), "model.pth")

print("Training complete")
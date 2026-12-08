import random
import torch
import os

from model import SudokuAI
from environment import create_puzzle, step

torch.set_num_threads(4)

# Training settings
batch_size = 128
iterations = 10000
evaluation_interval = 100
entropy_coefficient = 0.1
learning_rate = 0.001

# Create model and optimizer
model = SudokuAI()
optimizer = torch.optim.Adam(
    model.parameters(), lr=learning_rate
)

start_iteration = 0

# Load previous checkpoint if available
if os.path.exists("checkpoint.pth"):
    checkpoint = torch.load("checkpoint.pth")

    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])

    start_iteration = checkpoint["iteration"]

    print(f"Resuming from iteration {start_iteration}")

elif os.path.exists("model.pth"):
    model.load_state_dict(torch.load("model.pth"))

    print("Loaded previous model weights")


# Generate puzzles
print("Generating puzzles...")

training_boards = [create_puzzle(1) for _ in range(10000)]
test_boards = [create_puzzle(1) for _ in range(500)]

print("Starting training...")


def get_predictions(boards):

    # Convert boards into a tensor
    inputs = torch.tensor(boards).reshape(-1, 81)

    # Find empty cells
    blanks = (inputs == 0).long().argmax(dim=1)

    # Forward pass
    outputs = model(inputs)

    # Extract predictions for empty cells
    scores = outputs[torch.arange(len(boards)), blanks]

    return scores, blanks


def evaluate():

    model.eval()

    with torch.no_grad():

        scores, blanks = get_predictions(test_boards)
        numbers = scores.argmax(dim=1) + 1

        correct = 0

        for board, position, number in zip(
            test_boards, blanks.tolist(), numbers.tolist()
        ):
            copy = [row.copy() for row in board]

            reward, done = step(
                copy, position // 9, position % 9, number
            )

            if done:
                correct += 1

    model.train()

    return correct / len(test_boards)


# Training loop
for iteration in range(
    start_iteration, start_iteration + iterations
):

    boards = random.sample(training_boards, batch_size)

    scores, blanks = get_predictions(boards)

    # Sample predictions
    distribution = torch.distributions.Categorical(logits=scores)
    actions = distribution.sample()

    rewards = []

    # Evaluate each prediction
    for board, position, action in zip(
        boards, blanks.tolist(), actions.tolist()
    ):
        copy = [row.copy() for row in board]

        reward, done = step(
            copy, position // 9, position % 9, action + 1
        )

        rewards.append(reward)

    rewards = torch.tensor(rewards, dtype=torch.float32)

    # Calculate policy loss
    advantage = (rewards - rewards.mean()) / 52

    policy_loss = -(
        distribution.log_prob(actions) * advantage
    ).mean()

    # Encourage exploration
    entropy = distribution.entropy().mean()

    # Combined loss
    loss = policy_loss - entropy_coefficient * entropy

    # Backpropagation and weight adjustment
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    # Evaluate and save checkpoint
    if (iteration + 1) % evaluation_interval == 0:

        accuracy = evaluate()

        print(
            f"Iteration {iteration + 1}: "
            f"{accuracy:.1%} | "
            f"Entropy: {entropy.item():.3f}"
        )

        torch.save({
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "iteration": iteration + 1
        }, "checkpoint.pth")

        if accuracy >= 0.95:
            break


# Save final weights
torch.save(model.state_dict(), "model.pth")

print("Training complete")
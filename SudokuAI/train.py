import random
import os
import torch
from torch import nn

from model import SudokuAI
from environment import generate_board


# Training settings
blanks = 8
batch_size = 32
training_puzzle_count = 10000
test_puzzle_count = 500
evaluation_batch_size = 32
evaluation_interval = 100
refresh_interval = 1000
learning_rate = 0.0003
target_accuracy = 0.98
cpu_threads = 8

# Hardware settings
device = torch.device("xpu")

torch.set_num_threads(cpu_threads)

# Create model and move it to the GPU
model = SudokuAI().to(device)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=learning_rate,
    foreach=False
)

loss_function = nn.CrossEntropyLoss()

iteration = 0


# Load previous training
if os.path.exists("checkpoint.pth"):

    checkpoint = torch.load(
        "checkpoint.pth", map_location="cpu"
    )

    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])

    iteration = checkpoint["iteration"]

    print(f"Resuming from iteration {iteration}")

elif os.path.exists("model.pth"):

    model.load_state_dict(
        torch.load("model.pth", map_location="cpu")
    )

    print("Loaded previous weights")


# Apply current learning rate
for group in optimizer.param_groups:
    group["lr"] = learning_rate


# Generate completed Sudoku boards on the CPU
def generate_data(count):

    solutions = []

    for _ in range(count):

        solution = [
            number
            for row in generate_board()
            for number in row
        ]

        solutions.append(solution)

    return torch.tensor(solutions, dtype=torch.long)


# Randomly remove numbers from completed boards
def create_puzzles(solutions):

    boards = solutions.clone()

    positions = torch.rand(
        len(boards), 81
    ).topk(blanks, dim=1).indices

    boards.scatter_(1, positions, 0)

    return boards, positions


# Generate datasets
# Keep datasets in CPU memory to reduce GPU memory usage
print("Generating puzzles...")

training_solutions = generate_data(training_puzzle_count)

test_solutions = generate_data(test_puzzle_count)

test_boards, _ = create_puzzles(test_solutions)


# Evaluate the model
def evaluate():

    model.eval()

    total_correct = 0
    total_cells = 0
    total_completed = 0
    total_loss = 0

    expected = torch.arange(1, 10)

    with torch.no_grad():

        # Evaluate in smaller batches to reduce GPU memory usage
        for start in range(
            0, test_puzzle_count, evaluation_batch_size
        ):

            end = start + evaluation_batch_size

            boards = test_boards[start:end]
            solutions = test_solutions[start:end]

            # Run model on GPU and return outputs to CPU
            outputs = model(boards.to(device)).cpu()

            predictions = outputs.argmax(dim=2) + 1

            mask = boards == 0
            correct = predictions == solutions

            # Calculate test loss
            loss = loss_function(
                outputs[mask],
                solutions[mask] - 1
            )

            total_loss += loss.item() * mask.sum().item()

            # Count correct individual cells
            total_correct += correct[mask].sum().item()
            total_cells += mask.sum().item()

            # Fill empty cells with predictions
            completed_boards = torch.where(
                mask, predictions, boards
            ).reshape(-1, 9, 9)

            # Validate rows
            rows_valid = (
                completed_boards.sort(dim=2).values
                == expected
            ).all(dim=2).all(dim=1)

            # Validate columns
            columns_valid = (
                completed_boards.transpose(1, 2)
                .sort(dim=2).values == expected
            ).all(dim=2).all(dim=1)

            # Validate 3x3 boxes
            boxes = completed_boards.reshape(
                -1, 3, 3, 3, 3
            )

            boxes = boxes.permute(0, 1, 3, 2, 4)
            boxes = boxes.reshape(-1, 9, 9)

            boxes_valid = (
                boxes.sort(dim=2).values == expected
            ).all(dim=2).all(dim=1)

            # Count valid completed Sudoku boards
            total_completed += (
                rows_valid & columns_valid & boxes_valid
            ).sum().item()

    model.train()

    cell_accuracy = total_correct / total_cells
    completion_accuracy = total_completed / test_puzzle_count
    test_loss = total_loss / total_cells

    return cell_accuracy, completion_accuracy, test_loss


# Save model and training progress
def save_checkpoint():

    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "iteration": iteration
    }, "checkpoint.pth")

    torch.save(
        model.state_dict(),
        "model.pth"
    )


# Evaluate before training
cell_accuracy, accuracy, test_loss = evaluate()

print(
    f"Starting accuracy: {cell_accuracy:.1%} | "
    f"Completed: {accuracy:.1%} | "
    f"Test loss: {test_loss:.4f}"
)


# Training loop
try:

    while accuracy < target_accuracy:

        iteration += 1

        # Refresh training boards to reduce overfitting
        if iteration % refresh_interval == 0:

            print("Refreshing training puzzles...")

            training_solutions = generate_data(
                training_puzzle_count
            )

        # Randomly select completed boards
        indices = random.sample(
            range(training_puzzle_count), batch_size
        )

        solutions = training_solutions[indices]

        # Randomize blank positions
        boards, positions = create_puzzles(solutions)

        # Extract correct answers for empty cells
        answers = solutions.gather(1, positions) - 1

        # Move only the current batch to the GPU
        boards = boards.to(device)
        positions = positions.to(device)
        answers = answers.to(device)

        # Clear previous gradients
        optimizer.zero_grad()

        # Forward propagation
        outputs = model(boards)

        # Extract logits for empty cells only
        blank_outputs = outputs.gather(
            1,
            positions.unsqueeze(-1).expand(-1, -1, 9)
        )

        # Calculate cross-entropy loss
        loss = loss_function(
            blank_outputs.reshape(-1, 9),
            answers.reshape(-1)
        )

        # Backpropagation
        loss.backward()

        # Update model parameters
        optimizer.step()

        # Evaluate and save
        if iteration % evaluation_interval == 0:

            cell_accuracy, accuracy, test_loss = evaluate()

            print(
                f"Iteration {iteration} | "
                f"Train loss: {loss.item():.4f} | "
                f"Test loss: {test_loss:.4f} | "
                f"Cell accuracy: {cell_accuracy:.1%} | "
                f"Completed: {accuracy:.1%}"
            )

            save_checkpoint()

    print("Target reached!")

except KeyboardInterrupt:

    print("Training stopped")


save_checkpoint()
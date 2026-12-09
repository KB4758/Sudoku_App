import random
import os
import torch
from torch import nn

from model import SudokuAI
from environment import generate_board


# Training settings
blanks = 9
batch_size = 128
training_puzzle_count = 10000
test_puzzle_count = 500
evaluation_interval = 100
learning_rate = 0.001
target_accuracy = 0.999

torch.set_num_threads(8)


# Create model
model = SudokuAI()
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
loss_function = nn.CrossEntropyLoss()

if os.path.exists("model.pth"):
    model.load_state_dict(torch.load("model.pth", map_location="cpu"))
    print("Loaded previous weights")


# Generate puzzles and answers
def generate_data(count):
    puzzles = []
    solutions = []

    for _ in range(count):
        solution = [
            number
            for row in generate_board()
            for number in row
        ]

        puzzle = solution.copy()

        for position in random.sample(range(81), blanks):
            puzzle[position] = 0

        puzzles.append(puzzle)
        solutions.append(solution)

    return torch.tensor(puzzles), torch.tensor(solutions)


print("Generating puzzles...")

training_boards, training_solutions = generate_data(training_puzzle_count)
test_boards, test_solutions = generate_data(test_puzzle_count)


# Evaluate the model
def evaluate():
    model.eval()

    with torch.no_grad():
        predictions = model(test_boards).argmax(dim=2) + 1

        mask = test_boards == 0

        correct = predictions == test_solutions

        cell_accuracy = correct[mask].float().mean().item()

        completion_accuracy = (
            (correct | ~mask).all(dim=1).float().mean().item()
        )

    model.train()

    return cell_accuracy, completion_accuracy


# Training loop
iteration = 0
cell_accuracy, accuracy = evaluate()

print(f"Starting accuracy: {cell_accuracy:.1%} | "
      f"Completed: {accuracy:.1%}")

try:
    while True:
        iteration += 1

        indices = random.sample(range(training_puzzle_count), batch_size)

        boards = training_boards[indices]
        solutions = training_solutions[indices]

        mask = boards == 0

        # Forward pass
        outputs = model(boards)

        # Calculate loss for empty cells only
        loss = loss_function(
            outputs[mask],
            solutions[mask] - 1
        )

        # Update weights
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Evaluate and save
        if iteration % evaluation_interval == 0:
            cell_accuracy, accuracy = evaluate()

            print(
                f"Iteration {iteration} | "
                f"Loss: {loss.item():.4f} | "
                f"Cell accuracy: {cell_accuracy:.1%} | "
                f"Completed: {accuracy:.1%}"
            )

            torch.save({
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "iteration": iteration
            }, "checkpoint.pth")

            if accuracy >= target_accuracy:
                print("Target reached!")
                break

except KeyboardInterrupt:
    print("Training stopped")

torch.save({
    "model": model.state_dict(),
    "optimizer": optimizer.state_dict(),
    "iteration": iteration
}, "checkpoint.pth")
import random
import os
import time

from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from environment import generate_puzzle


def train(pool):

    import torch
    from torch import nn
    from model import SudokuAI

    # Training settings
    blanks = 35
    difficulty = blanks / 81
    batch_size = 256
    refresh_interval = 500
    training_puzzle_count = 51200

    test_puzzle_count = 500
    evaluation_interval = 100
    learning_rate = 0.0001
    target_accuracy = 0.98

    # Hardware settings
    device = torch.device("xpu")
    torch.set_num_threads(8)

    # Create model and optimizer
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

    # Generate puzzles using multiple CPU processes
    def generate_data(count):

        start_time = time.perf_counter()

        results = list(pool.map(
            generate_puzzle,
            repeat(difficulty, count),
            chunksize=32
        ))

        boards, solutions = zip(*results)

        elapsed = time.perf_counter() - start_time

        print(
            f"Generated {count} puzzles in {elapsed:.2f}s | "
            f"{count / elapsed:.0f} puzzles/sec"
        )

        return (
            torch.tensor(boards, dtype=torch.long),
            torch.tensor(solutions, dtype=torch.long)
        )

    # Generate datasets
    print("Generating puzzles...")

    training_boards, training_solutions = generate_data(
        training_puzzle_count
    )

    test_boards, test_solutions = generate_data(
        test_puzzle_count
    )

    # Evaluate the model
    def evaluate():

        model.eval()

        total_correct = 0
        total_cells = 0
        total_completed = 0
        total_loss = 0

        with torch.no_grad():

            for start in range(
                0, test_puzzle_count, batch_size
            ):

                end = start + batch_size

                boards = test_boards[start:end]
                solutions = test_solutions[start:end]

                outputs = model(boards.to(device)).cpu()

                predictions = outputs.argmax(dim=2) + 1

                mask = boards == 0
                correct = predictions == solutions

                loss = loss_function(
                    outputs[mask],
                    solutions[mask] - 1
                )

                cells = mask.sum().item()

                total_loss += loss.item() * cells
                total_correct += correct[mask].sum().item()
                total_cells += cells

                total_completed += (
                    correct | ~mask
                ).all(dim=1).sum().item()

        model.train()

        cell_accuracy = total_correct / total_cells
        completion_accuracy = total_completed / test_puzzle_count
        test_loss = total_loss / total_cells

        return cell_accuracy, completion_accuracy, test_loss

    # Save training progress
    def save_checkpoint():

        torch.save({
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "iteration": iteration
        }, "checkpoint.pth")

        torch.save(model.state_dict(), "model.pth")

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

            # Refresh training puzzles
            if iteration % refresh_interval == 0:

                print("Refreshing training puzzles...")

                training_boards, training_solutions = generate_data(
                    training_puzzle_count
                )

            # Randomly select training puzzles
            indices = random.sample(
                range(training_puzzle_count), batch_size
            )

            boards = training_boards[indices]
            solutions = training_solutions[indices]

            # Find blank positions
            positions = (boards == 0).nonzero()[:, 1]
            positions = positions.reshape(batch_size, -1)

            # Extract correct answers
            answers = solutions.gather(1, positions) - 1

            # Move current batch to GPU
            boards = boards.to(device)
            positions = positions.to(device)
            answers = answers.to(device)

            # Clear previous gradients
            optimizer.zero_grad()

            # Forward propagation
            outputs = model(boards)

            # Extract predictions for empty cells
            blank_outputs = outputs.gather(
                1,
                positions.unsqueeze(-1).expand(-1, -1, 9)
            )

            # Calculate training loss
            loss = loss_function(
                blank_outputs.reshape(-1, 9),
                answers.reshape(-1)
            )

            # Backpropagation and weight updates
            loss.backward()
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


# Start CPU worker processes
if __name__ == "__main__":

    cpu_workers = 8

    with ProcessPoolExecutor(max_workers=cpu_workers) as pool:
        train(pool)
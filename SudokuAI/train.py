import copy
import os
import random
import shutil
import tempfile
from pathlib import Path

import torch

from model import SudokuAI
from environment import create_puzzle, step


# Training settings
blanks = 2
max_blanks = 81
batch_size = 128
training_puzzle_count = 10000
test_puzzle_count = 500
evaluation_interval = 100
learning_rate = 0.0003
entropy_coefficient = 0.05
exploration_rate = 0.10
sampling_temperature = 2.0
previous_difficulty_fraction = 0.20
target_accuracy = 0.90
required_passes = 2
plateau_iterations = 1000
minimum_improvement = 0.01
max_plateau_recoveries = 3
cpu_threads = 8

# Each recovery tries a different learning rate, random exploration and temperature.
recovery_settings = [
    (0.00015, 0.20, 2.5),
    (0.00010, 0.20, 3.0),
    (0.00005, 0.05, 1.5),
]

checkpoint_path = "checkpoint.pth"
model_path = "model.pth"


torch.set_num_threads(cpu_threads)
model = SudokuAI()
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)


def get_predictions(boards):
    inputs = torch.tensor(boards).reshape(-1, 81)
    positions = (inputs == 0).long().argmax(dim=1)
    outputs = model(inputs)
    scores = outputs[torch.arange(len(boards)), positions]
    return scores, positions


def evaluate(test_boards, difficulty):
    model.eval()
    first_correct = 0
    completed = 0

    with torch.no_grad():
        for start in range(0, len(test_boards), batch_size):
            boards = [
                [row.copy() for row in board]
                for board in test_boards[start:start + batch_size]
            ]

            for move in range(difficulty):
                if not boards:
                    break

                scores, positions = get_predictions(boards)
                numbers = scores.argmax(dim=1) + 1
                remaining = []

                for board, position, number in zip(
                    boards, positions.tolist(), numbers.tolist()
                ):
                    reward, done = step(board, position // 9, position % 9, number)

                    if reward > 0:
                        if move == 0:
                            first_correct += 1
                        if done:
                            completed += 1
                        else:
                            remaining.append(board)

                boards = remaining

    model.train()
    return first_correct / len(test_boards), completed / len(test_boards)


def generate_training_boards(difficulty):
    previous_count = (
        round(training_puzzle_count * previous_difficulty_fraction)
        if difficulty > 1 else 0
    )
    current_count = training_puzzle_count - previous_count

    print(
        f"Generating {current_count} puzzles with {difficulty} blanks "
        f"and {previous_count} review puzzles", flush=True
    )

    current = [create_puzzle(difficulty) for _ in range(current_count)]
    previous = [create_puzzle(difficulty - 1) for _ in range(previous_count)]
    return current, previous


def train_iteration(training_boards, difficulty):
    current, previous = training_boards
    previous_batch = (
        round(batch_size * previous_difficulty_fraction) if previous else 0
    )
    selected = random.sample(current, batch_size - previous_batch)
    if previous_batch:
        selected += random.sample(previous, previous_batch)
    random.shuffle(selected)

    boards = [[row.copy() for row in board] for board in selected]
    total_entropy = 0
    total_moves = 0
    optimizer.zero_grad()

    # Easier boards leave the batch as soon as they are completed.
    for move in range(difficulty):
        if not boards:
            break

        scores, positions = get_predictions(boards)

        # Temperature softens overconfident predictions during training only.
        policy = torch.distributions.Categorical(logits=scores / current_temperature)

        # Mix the learned policy with uniform random choices. The loss uses
        # the actual sampling distribution, so it remains a policy-gradient loss.
        probabilities = (
            (1 - current_exploration) * policy.probs
            + current_exploration / scores.size(-1)
        )
        distribution = torch.distributions.Categorical(probs=probabilities)
        actions = distribution.sample()
        rewards = []
        remaining = []

        for board, position, action in zip(
            boards, positions.tolist(), actions.tolist()
        ):
            reward, done = step(board, position // 9, position % 9, action + 1)
            rewards.append(reward)
            if reward > 0 and not done:
                remaining.append(board)

        rewards = torch.tensor(rewards, dtype=torch.float32)
        rewards = (rewards > 0).float()
        advantage = rewards - 0.5

        policy_loss = -(distribution.log_prob(actions) * advantage).sum()
        entropy = policy.entropy().sum()
        loss = policy_loss - entropy_coefficient * entropy
        loss.backward()

        # Report raw model entropy, not the extra randomness we injected.
        with torch.no_grad():
            total_entropy += torch.distributions.Categorical(
                logits=scores.detach()
            ).entropy().sum().item()
        total_moves += len(boards)
        boards = remaining

    for parameter in model.parameters():
        if parameter.grad is not None:
            parameter.grad.div_(total_moves)

    optimizer.step()
    return total_entropy / total_moves


# Curriculum state
iteration = 0
best_accuracy = -1.0
best_model = None
progress_accuracy = -1.0
last_improvement = 0
consecutive_passes = 0
plateau_count = 0
current_lr = learning_rate
current_exploration = exploration_rate
current_temperature = sampling_temperature
validation_boards = None


# Preserve older training files before switching to the new training method.
def backup_previous_files():
    paths = [Path(checkpoint_path), Path(model_path)]
    paths += [path for path in Path(".").glob("best_*_blanks.pth")
              if path.name.removeprefix("best_").removesuffix("_blanks.pth").isdigit()]
    paths = [path for path in paths if path.is_file()]
    if paths:
        backup_dir = tempfile.mkdtemp(prefix="training_backup_", dir=".")
        for path in paths:
            shutil.copy2(path, backup_dir)
        print(f"Backed up previous weights to {backup_dir}", flush=True)


# Resume training or import the best weights from an older checkpoint.
if os.path.exists(checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    iteration = checkpoint.get("iteration", 0)
    blanks = checkpoint.get("blanks", blanks)

    if all(key in checkpoint for key in (
        "current_exploration", "current_temperature", "validation_boards"
    )):
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        best_accuracy = checkpoint["best_accuracy"]
        best_model = checkpoint["best_model"]
        progress_accuracy = checkpoint["progress_accuracy"]
        last_improvement = checkpoint["last_improvement"]
        consecutive_passes = checkpoint["consecutive_passes"]
        plateau_count = checkpoint["plateau_count"]
        current_lr = checkpoint["current_lr"]
        current_exploration = checkpoint["current_exploration"]
        current_temperature = checkpoint["current_temperature"]
        validation_boards = checkpoint["validation_boards"]
        print(f"Resuming at iteration {iteration} with {blanks} blanks", flush=True)
    else:
        backup_previous_files()
        previous_best = checkpoint.get("best_model")
        best_path = f"best_{blanks}_blanks.pth"
        if previous_best is not None:
            model.load_state_dict(previous_best)
        elif os.path.exists(best_path):
            model.load_state_dict(torch.load(best_path, map_location="cpu"))
        else:
            model.load_state_dict(checkpoint["model"])
        last_improvement = iteration
        print(f"Imported previous best weights at iteration {iteration}, {blanks} blanks", flush=True)

elif os.path.exists(f"best_{blanks}_blanks.pth"):
    backup_previous_files()
    model.load_state_dict(torch.load(f"best_{blanks}_blanks.pth", map_location="cpu"))
    print("Loaded previous best weights", flush=True)

elif os.path.exists(model_path):
    backup_previous_files()
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    print("Loaded previous model weights", flush=True)

for group in optimizer.param_groups:
    group["lr"] = current_lr


# Save atomically so interruption does not overwrite an existing good file.
def atomic_save(data, path):
    torch.save(data, path + ".tmp")
    os.replace(path + ".tmp", path)


def save_checkpoint():
    atomic_save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "iteration": iteration,
        "blanks": blanks,
        "best_accuracy": best_accuracy,
        "best_model": best_model,
        "progress_accuracy": progress_accuracy,
        "last_improvement": last_improvement,
        "consecutive_passes": consecutive_passes,
        "plateau_count": plateau_count,
        "current_lr": current_lr,
        "current_exploration": current_exploration,
        "current_temperature": current_temperature,
        "validation_boards": validation_boards,
    }, checkpoint_path)

    weights = best_model if best_model is not None else model.state_dict()
    atomic_save(weights, model_path)


def record_best(accuracy):
    global best_accuracy, best_model
    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model = copy.deepcopy(model.state_dict())
        atomic_save(best_model, f"best_{blanks}_blanks.pth")


def fresh_validation():
    return [create_puzzle(blanks) for _ in range(test_puzzle_count)]


# Curriculum loop: runs until Ctrl+C, maximum difficulty, or failed recoveries.
try:
    training_boards = None
    print("Starting curriculum", flush=True)

    while True:
        if validation_boards is None:
            validation_boards = fresh_validation()
            first_accuracy, accuracy = evaluate(validation_boards, blanks)
            record_best(accuracy)
            progress_accuracy = accuracy
            last_improvement = iteration
            consecutive_passes = int(accuracy >= target_accuracy)
            print(f"Initial evaluation | Blanks: {blanks} | Completed: {accuracy:.1%}", flush=True)
            save_checkpoint()

        if training_boards is None:
            training_boards = generate_training_boards(blanks)

        average_entropy = train_iteration(training_boards, blanks)
        iteration += 1
        if iteration % evaluation_interval != 0:
            continue

        first_accuracy, accuracy = evaluate(validation_boards, blanks)
        print(
            f"Iteration {iteration} | Blanks: {blanks} | "
            f"First move: {first_accuracy:.1%} | Completed: {accuracy:.1%} | "
            f"Entropy: {average_entropy:.3f} | LR: {current_lr:.6f} | "
            f"Random exploration: {current_exploration:.0%} | "
            f"Temperature: {current_temperature:.1f}", flush=True
        )

        record_best(accuracy)
        if accuracy >= progress_accuracy + minimum_improvement:
            progress_accuracy = accuracy
            last_improvement = iteration

        consecutive_passes = consecutive_passes + 1 if accuracy >= target_accuracy else 0

        # Confirm the current weights on fresh puzzles before promotion.
        if consecutive_passes >= required_passes:
            _, confirmation = evaluate(fresh_validation(), blanks)
            print(f"Fresh confirmation: {confirmation:.1%}", flush=True)
            if confirmation >= target_accuracy:
                # The current weights passed both the fixed and fresh evaluations.
                if blanks >= max_blanks:
                    save_checkpoint()
                    print("Reached maximum difficulty target.", flush=True)
                    break

                blanks += 1
                current_lr = learning_rate
                current_exploration = exploration_rate
                current_temperature = sampling_temperature
                optimizer = torch.optim.Adam(model.parameters(), lr=current_lr)
                training_boards = None
                validation_boards = None
                best_accuracy = -1.0
                best_model = None
                progress_accuracy = -1.0
                last_improvement = iteration
                consecutive_passes = 0
                plateau_count = 0
                print(f"Advancing to {blanks} blanks!", flush=True)
                save_checkpoint()
                continue
            consecutive_passes = 0

        if (consecutive_passes == 0 and
                iteration - last_improvement >= plateau_iterations):
            if plateau_count >= max_plateau_recoveries:
                model.load_state_dict(best_model)
                optimizer = torch.optim.Adam(model.parameters(), lr=current_lr)
                save_checkpoint()
                print(
                    f"Stopped: {max_plateau_recoveries} recovery attempts exhausted "
                    f"at {blanks} blanks. Best: {best_accuracy:.1%}. "
                    "Review the training log before continuing.", flush=True
                )
                break

            model.load_state_dict(best_model)
            current_lr, current_exploration, current_temperature = recovery_settings[
                plateau_count % len(recovery_settings)
            ]
            plateau_count += 1
            optimizer = torch.optim.Adam(model.parameters(), lr=current_lr)
            training_boards = None
            progress_accuracy = best_accuracy
            last_improvement = iteration
            print(
                f"Recovery {plateau_count}/{max_plateau_recoveries} | "
                f"Restored best {best_accuracy:.1%} | LR: {current_lr:.6f} | "
                f"Random exploration: {current_exploration:.0%} | "
                f"Temperature: {current_temperature:.1f}", flush=True
            )

        save_checkpoint()

except KeyboardInterrupt:
    print("Training interrupted. Resume from the last saved checkpoint.", flush=True)

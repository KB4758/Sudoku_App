import random
import os

from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from uuid import uuid4
from zlib import crc32
from environment import generate_puzzle


class ReplayBuffer:
    """Original training puzzles, each with a consecutive clean-solve count."""

    def __init__(self, capacity, retire_after):
        self.capacity = capacity
        self.retire_after = retire_after
        self.entries = {}

    def sample(self, training_data, batch_size, replay_limit):
        count = min(replay_limit, len(self.entries), batch_size)
        replay = random.sample(list(self.entries), count)
        # Keep the random slots separate from the replay slots. Training data
        # contains unique boards, so no puzzle is used twice in a batch.
        needed = batch_size - count
        candidates = random.sample(training_data, batch_size)
        regular = [pair for pair in candidates if pair[0] not in self.entries]
        if len(regular) < needed:
            available = [pair for pair in training_data if pair[0] not in self.entries]
            regular = random.sample(available, needed)

        batch = regular[:needed]
        batch.extend((board, self.entries[board][0]) for board in replay)
        return batch, count

    def update(self, batch, replay_count, failed_rows):
        # Process replays before adding new mistakes so eviction cannot
        # remove a puzzle while we are still checking its streak.
        split = len(batch) - replay_count
        for i in range(split, len(batch)):
            board, solution = batch[i]
            streak = 0 if i in failed_rows else self.entries[board][1] + 1
            if streak >= self.retire_after:
                del self.entries[board]
            else:
                self.entries[board] = (solution, streak)

        for i in failed_rows:
            if i < split:
                board, solution = batch[i]
                if len(self.entries) >= self.capacity:
                    del self.entries[next(iter(self.entries))]  # Oldest puzzle
                self.entries[board] = (solution, 0)


def reserved_for_evaluation(board):
    # A puzzle always stays on the same side of the split. No growing list
    # of previously generated training boards is needed, even across restarts.
    return crc32(bytes(board)) % 8 == 0


def train(pool):
    import torch
    from torch import nn
    from model import SudokuAI

    # Puzzle and training settings
    starting_blanks = 47
    max_blanks = 64  # 17 clues is the minimum for a unique 9x9 Sudoku
    batch_size = 256
    refresh_interval = 200
    training_puzzle_count = 51200

    # Up to 64 replay puzzles and 192 regular puzzles per full batch.
    replay_limit = batch_size // 4
    replay_capacity = 4096
    retire_after = 3

    # Keep validation boards fixed at each difficulty
    validation_puzzle_count = 5000
    evaluation_interval = 20
    target_accuracy = 0.99

    # Cycle through the rates until both evaluation sets reach the target.
    learning_rates = [0.000005, 0.000002, 0.000001]
    patience = 100  # 100 checks x 20 iterations = 2,000 without a new best

    device = torch.device("xpu")
    torch.set_num_threads(8)
    model = SudokuAI().to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=learning_rates[0], foreach=False
    )
    loss_function = nn.CrossEntropyLoss(reduction="none")
    batch_rows = torch.arange(batch_size, device=device)

    iteration = 0
    blanks = starting_blanks
    highest_passed = 0
    learning_rate = learning_rates[0]

    replay = ReplayBuffer(replay_capacity, retire_after)
    validation_keys = set()
    # Save unused generated boards for the other split, at most one set each.
    spare_training = {}
    spare_test = {}
    resumed_progress = False
    validation_cpu = None
    best_id = None
    trial_index = 0
    stale_evaluations = 0
    resume_scores = None
    progress_path = "training_state.pth"
    legacy_exclusions = []

    if os.path.exists("checkpoint.pth"):
        checkpoint = torch.load("checkpoint.pth", map_location="cpu")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        iteration = checkpoint["iteration"]
        # Older checkpoints lack next_blanks; resume at the saved difficulty.
        # A successful fresh test records the NEXT difficulty before proceeding.
        blanks = max(starting_blanks, checkpoint.get(
            "next_blanks", checkpoint.get("blanks", starting_blanks)
        ))
        highest_passed = checkpoint.get("highest_passed", 0)
        if checkpoint.get("blanks") == blanks:
            replay.entries = checkpoint.get("replay", {}).copy()
            # Older checkpoints predate the fixed split. Never evaluate
            # puzzles found in their replay buffer.
            legacy_exclusions = checkpoint.get("legacy_exclusions", [
                b for b in replay.entries if reserved_for_evaluation(b)
            ])
            best_id = checkpoint.get("best_id")
            if best_id and checkpoint.get("validation_count") == validation_puzzle_count:
                validation_cpu = checkpoint["validation"]
                resume_scores = (checkpoint["validation_accuracy"], checkpoint["validation_loss"])
                trial_index = checkpoint["trial_index"]
                if os.path.exists(progress_path):
                    state = torch.load(progress_path, map_location="cpu")
                    # A different best checkpoint takes precedence over stale progress.
                    if state.get("best_id") == best_id and state.get("blanks") == blanks:
                        model.load_state_dict(state["model"])
                        optimizer.load_state_dict(state["optimizer"])
                        resumed_progress = True
                        iteration = state["iteration"]
                        replay.entries = state["replay"]
                        trial_index = state["trial_index"]
                        stale_evaluations = state["stale_evaluations"]
                    del state
        del checkpoint
        print(f"Resuming from iteration {iteration} | Blanks: {blanks}")
    elif os.path.exists("model.pth"):
        model.load_state_dict(torch.load("model.pth", map_location="cpu"))
        print("Loaded previous weights")

    def apply_trial():
        for group in optimizer.param_groups:
            group["lr"] = learning_rate

    def generate_data(count, evaluation=False):
        difficulty = blanks / 81
        spare = spare_test if evaluation else spare_training
        pairs = list(spare.values())
        seen = set(spare)
        spare.clear()
        empty_batches = 0
        while len(pairs) < count:
            before = len(pairs)
            missing = count - before
            # Roughly one in eight boards is reserved for validation or testing.
            requested = missing * 8 if evaluation else missing
            results = pool.map(
                generate_puzzle, repeat(difficulty, requested), chunksize=32
            )
            for board, solution in results:
                key = bytes(board)
                if key in seen or key in validation_keys:
                    continue
                if board.count(0) != blanks:
                    raise ValueError("Generated puzzle has the wrong blank count")
                reserved = reserved_for_evaluation(key)
                if reserved != evaluation:
                    if reserved and len(spare_test) < validation_puzzle_count:
                        spare_test[key] = (tuple(board), tuple(solution))
                    elif not reserved and len(spare_training) < training_puzzle_count:
                        spare_training[key] = (tuple(board), tuple(solution))
                    continue
                seen.add(key)
                pairs.append((tuple(board), tuple(solution)))
                if len(pairs) % 10000 == 0 or len(pairs) == count:
                    print(f"Generated {len(pairs)}/{count}")
                if len(pairs) == count:
                    break
            empty_batches = empty_batches + 1 if before == len(pairs) else 0
            if empty_batches >= 20:
                raise RuntimeError("Puzzle generator could not supply distinct boards")

        if not evaluation:
            return pairs
        boards, solutions = zip(*pairs)
        return (
            torch.tensor(boards, dtype=torch.long),
            torch.tensor(solutions, dtype=torch.long)
        )

    def solve_step(boards, rows):
        outputs = model(boards)
        confidence = outputs.detach().softmax(dim=-1).amax(dim=-1)
        confidence = confidence.masked_fill(boards != 0, -1)
        positions = confidence.argmax(dim=1)
        logits = outputs[rows, positions]
        predictions = logits.detach().argmax(dim=1) + 1
        return positions, logits, predictions

    # Independent greedy sequential evaluation; no answer feedback.
    def evaluate(input_boards, input_solutions):
        model.eval()
        total_correct = 0
        total_cells = len(input_boards) * blanks
        total_completed = 0
        total_loss = 0.0
        with torch.no_grad():
            for start in range(0, len(input_boards), batch_size):
                boards = input_boards[start:start + batch_size].clone()
                solutions = input_solutions[start:start + batch_size]
                original_mask = boards == 0
                rows = batch_rows[:boards.size(0)]
                batch_loss = torch.zeros((), device=device)
                # Every generated board has exactly the same blank count.
                for _ in range(blanks):
                    positions, logits, predictions = solve_step(boards, rows)
                    answers = solutions[rows, positions] - 1
                    batch_loss += loss_function(logits, answers).sum()
                    boards[rows, positions] = predictions
                correct = boards == solutions
                # Keep counters on the GPU until the whole evaluation is done.
                total_correct += (correct & original_mask).sum()
                total_completed += correct.all(dim=1).sum()
                total_loss += batch_loss
        model.train()
        return (
            total_correct.item() / total_cells,
            total_completed.item() / len(input_boards),
            total_loss.item() / total_cells
        )

    # Atomic replacement prevents a partially written checkpoint on interruption.
    def atomic_save(data, path):
        temp_path = path + ".tmp"
        torch.save(data, temp_path)
        os.replace(temp_path, path)

    def save_progress():
        # Keep the latest completed evaluation separate from the best weights.
        atomic_save({
            "best_id": best_id,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "iteration": iteration,
            "blanks": blanks,
            "replay": replay.entries,
            "trial_index": trial_index,
            "stale_evaluations": stale_evaluations,
        }, progress_path)

    def save_best(accuracy, loss, holdout_accuracy=None):
        nonlocal best_id
        best_id = uuid4().hex
        passed = holdout_accuracy is not None and holdout_accuracy >= target_accuracy
        data = {
            "best_id": best_id,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "iteration": iteration,
            "blanks": blanks,
            "next_blanks": blanks + 1 if passed else blanks,
            "highest_passed": highest_passed,
            "validation_accuracy": accuracy,
            "validation_loss": loss,
        }
        if passed:
            data["holdout_accuracy"] = holdout_accuracy
            os.makedirs("checkpoints", exist_ok=True)
            atomic_save(data, f"checkpoints/blanks_{blanks}.pth")
        else:
            data["validation"] = validation_cpu
            data["validation_count"] = validation_puzzle_count
            data["trial_index"] = trial_index
            data["replay"] = replay.entries
            data["legacy_exclusions"] = legacy_exclusions

        atomic_save(data, "checkpoint.pth")
        if not passed:
            atomic_save(model.state_dict(), "model.pth")

    def restore_best():
        checkpoint = torch.load("checkpoint.pth", map_location="cpu")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        apply_trial()

    def fresh_test(accuracy, validation_loss):
        nonlocal highest_passed
        print(f"Generating fresh test puzzles | Blanks: {blanks}")
        boards, solutions = generate_data(validation_puzzle_count, evaluation=True)
        cell, completed, loss = evaluate(boards.to(device), solutions.to(device))
        print(
            f"Fresh test | Blanks: {blanks} | Completed: {completed:.2%} | "
            f"Cell accuracy: {cell:.2%} | Loss: {loss:.4f} | "
            f"{'PASS' if completed >= target_accuracy else 'FAIL'}"
        )
        if completed < target_accuracy:
            return False

        highest_passed = blanks
        save_best(accuracy, validation_loss, holdout_accuracy=completed)
        print(f"Passed {blanks} blanks | Checkpoint saved")
        return True

    def train_stage():
        nonlocal iteration, learning_rate, trial_index, stale_evaluations
        nonlocal validation_cpu, resume_scores

        learning_rate = learning_rates[trial_index]
        apply_trial()
        max_attempts = blanks * 3
        training_data = None
        validation_keys.clear()
        validation_keys.update(bytes(b) for b in legacy_exclusions)
        last_refresh = iteration

        if validation_cpu is None:
            print(f"Blanks: {blanks} | Generating validation puzzles")
            validation_cpu = generate_data(validation_puzzle_count, evaluation=True)
        validation_keys.update(bytes(b) for b in validation_cpu[0].tolist())
        validation_boards, validation_solutions = (t.to(device) for t in validation_cpu)

        if resume_scores is None:
            cell_accuracy, best_accuracy, best_loss = evaluate(validation_boards, validation_solutions)
            print(
                f"Blanks: {blanks} | Cell accuracy: {cell_accuracy:.2%} | "
                f"Completed: {best_accuracy:.2%} | Validation loss: {best_loss:.4f}"
            )
            save_best(best_accuracy, best_loss)
        else:
            best_accuracy, best_loss = resume_scores
            print(f"Blanks: {blanks} | Best: {best_accuracy:.2%} | "
                  f"LR: {learning_rate:.6f} | Patience: {stale_evaluations}/{patience}")

        # A new best awaiting a test can be resumed after interruption.
        # A completed failed test requires more training before the next test.
        if not resumed_progress and best_accuracy >= target_accuracy:
            if fresh_test(best_accuracy, best_loss):
                return
            save_progress()

        model.train()
        while True:
            # Generate training data only if training is actually required.
            if training_data is None or iteration - last_refresh >= refresh_interval:
                # Release the old dataset before allocating its replacement.
                training_data = None
                print("Generating training puzzles")
                training_data = generate_data(training_puzzle_count)
                last_refresh = iteration

            iteration += 1
            report = iteration % evaluation_interval == 0

            batch, replay_count = replay.sample(training_data, batch_size, replay_limit)
            originals, answers_cpu = zip(*batch)
            boards = torch.tensor(originals, dtype=torch.long).to(device)
            solutions = torch.tensor(answers_cpu, dtype=torch.long).to(device)
            if report:
                total_train_loss = torch.zeros((), device=device)
                total_correct_predictions = torch.zeros((), dtype=torch.long, device=device)
                total_predictions = 0

            attempts = 0
            failed_rows = set()

            for step in range(max_attempts):
                # No puzzle can finish before blanks forward passes.
                # Skip the GPU synchronization needed by nonzero until then.
                if step < blanks:
                    active_rows = batch_rows
                    active_boards = boards
                else:
                    active_rows = (boards == 0).any(dim=1).nonzero(as_tuple=True)[0]
                    # Exactly one cell is attempted per pass. Any board still
                    # incomplete here needed a retry, even if it later finishes.
                    if step == blanks:
                        failed_rows = set(active_rows.tolist())
                    if active_rows.numel() == 0:
                        break
                    active_boards = boards[active_rows]

                attempts += 1
                optimizer.zero_grad(set_to_none=True)
                positions, logits, predictions = solve_step(
                    active_boards, batch_rows[:active_rows.numel()]
                )
                answers = solutions[active_rows, positions]
                correct = predictions == answers
                losses = loss_function(logits, answers - 1)

                loss = losses.mean()

                loss.backward()
                optimizer.step()

                # Only accept correct predictions; incorrect cells remain blank.
                boards[active_rows, positions] = torch.where(correct, predictions, 0)

                # Statistics are only needed on reporting iterations.
                if report:
                    total_train_loss += losses.detach().sum()
                    total_correct_predictions += correct.sum()
                    total_predictions += active_rows.numel()

            replay.update(batch, replay_count, failed_rows)

            if not report:
                continue

            train_loss = total_train_loss.item() / total_predictions
            train_accuracy = total_correct_predictions.item() / total_predictions
            cell_accuracy, accuracy, test_loss = evaluate(validation_boards, validation_solutions)
            # One extra solved puzzle resets patience. A loss-only improvement
            # can still save better weights but does not extend the time limit.
            improved = accuracy > best_accuracy
            new_best = improved or (accuracy == best_accuracy and test_loss < best_loss)
            stale_evaluations = 0 if improved else stale_evaluations + 1
            if new_best:
                best_accuracy, best_loss = accuracy, test_loss
                save_best(best_accuracy, best_loss)

            print(
                f"Iteration {iteration} | Blanks: {blanks} | Train loss: {train_loss:.4f} | "
                f"Validation loss: {test_loss:.4f} | Cell accuracy: {cell_accuracy:.2%} | "
                f"Completed: {accuracy:.2%} | Best: {best_accuracy:.2%} | "
                f"Train accuracy: {train_accuracy:.2%} | Passes: {attempts} | "
                f"LR: {learning_rate:.6f} | Replay: {replay_count} | "
                f"Buffer: {len(replay.entries)} | Patience: {stale_evaluations}/{patience}"
            )
            if new_best and best_accuracy >= target_accuracy:
                if fresh_test(best_accuracy, best_loss):
                    return

            if stale_evaluations >= patience:
                trial_index = (trial_index + 1) % len(learning_rates)
                learning_rate = learning_rates[trial_index]
                restore_best()
                stale_evaluations = 0
                training_data = None
                print(f"Plateau | Restored: {best_accuracy:.2%} | LR: {learning_rate:.6f}")

            save_progress()

    # Only a passed validation and fresh test can finish a stage.
    while blanks <= max_blanks:
        train_stage()
        replay.entries.clear()
        spare_training.clear()
        spare_test.clear()
        resumed_progress = False
        legacy_exclusions.clear()
        resume_scores = validation_cpu = None
        trial_index = stale_evaluations = 0
        blanks += 1
    print(f"Maximum difficulty reached: {max_blanks} blanks.")

    if highest_passed:
        print(f"Highest difficulty passed on a fresh test: {highest_passed} blanks")


# Ignore Ctrl+C in puzzle workers; the main process handles it.
def initialize_worker():
    import signal
    signal.signal(signal.SIGINT, signal.SIG_IGN)


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=8, initializer=initialize_worker) as pool:
        try:
            train(pool)
        except KeyboardInterrupt:
            print("Training stopped | Checkpoint retained")
            if hasattr(pool, "terminate_workers"):
                pool.terminate_workers()

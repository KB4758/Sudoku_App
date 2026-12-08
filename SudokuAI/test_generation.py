from environment import create_puzzle, is_solvable, is_valid_move
from collections import Counter

missing_numbers = Counter()
empty_positions = Counter()
unique_boards = set()

for i in range(1000):

    board = create_puzzle(1)

    blanks = []

    for row in range(9):
        for col in range(9):
            if board[row][col] == 0:
                blanks.append((row, col))

    assert len(blanks) == 1, "Incorrect number of blanks"
    assert is_solvable(board), "Unsolvable puzzle"

    row, col = blanks[0]

    empty_positions[row * 9 + col] += 1

    # Find the correct missing number
    valid_numbers = []

    for number in range(1, 10):
        if is_valid_move(board, row, col, number):
            valid_numbers.append(number)

    assert len(valid_numbers) == 1, "Invalid puzzle"

    missing_numbers[valid_numbers[0]] += 1

    unique_boards.add(tuple(tuple(row) for row in board))

print("Missing number distribution:")
for number in range(1, 10):
    print(number, missing_numbers[number])

print("Unique boards:", len(unique_boards))
print("Different empty positions:", len(empty_positions))
print("All tests passed")
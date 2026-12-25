
import random
from sudoku import Sudoku


FULL_MASK = 0x1FF

# Precalculate the row, column and box of each cell
CELL_GROUPS = [
    (i // 9, i % 9, (i // 27) * 3 + (i % 9) // 3)
    for i in range(81)
]


# Check whether a board has exactly one solution
def has_unique_solution(board):

    rows = [0] * 9
    cols = [0] * 9
    boxes = [0] * 9
    empty = []

    # Record which numbers are already used
    for i, value in enumerate(board):

        r, c, b = CELL_GROUPS[i]

        if value == 0:
            empty.append((r, c, b))
            continue

        bit = 1 << (value - 1)

        if (rows[r] | cols[c] | boxes[b]) & bit:
            return False

        rows[r] |= bit
        cols[c] |= bit
        boxes[b] |= bit

    # Search for possible solutions
    def search(depth):

        if depth == len(empty):
            return 1

        best = depth
        best_mask = 0
        best_count = 10

        # Select the cell with the fewest possible answers
        for j in range(depth, len(empty)):

            r, c, b = empty[j]

            mask = FULL_MASK & ~(
                rows[r] | cols[c] | boxes[b]
            )

            count = mask.bit_count()

            if count == 0:
                return 0

            if count < best_count:

                best = j
                best_mask = mask
                best_count = count

                if count == 1:
                    break

        empty[depth], empty[best] = empty[best], empty[depth]

        r, c, b = empty[depth]
        total = 0

        # Try each possible number
        while best_mask:

            bit = best_mask & -best_mask
            best_mask ^= bit

            rows[r] |= bit
            cols[c] |= bit
            boxes[b] |= bit

            total += search(depth + 1)

            rows[r] ^= bit
            cols[c] ^= bit
            boxes[b] ^= bit

            # Stop immediately if multiple solutions exist
            if total >= 2:
                break

        empty[depth], empty[best] = empty[best], empty[depth]

        return total

    return search(0) == 1


# Generate a puzzle with exactly one solution
def generate_puzzle(difficulty):

    blanks = round(difficulty * 81)

    for _ in range(1000):

        # Generate a fully solved Sudoku
        solution = Sudoku(
            3, seed=random.randrange(10**14)
        ).solve()

        answer = [
            number
            for row in solution.board
            for number in row
        ]

        board = answer.copy()

        positions = list(range(81))
        random.shuffle(positions)

        removed = 0

        # Remove cells individually
        for position in positions:

            board[position] = 0

            if has_unique_solution(board):

                removed += 1

            else:

                # Restore the cell if uniqueness was lost
                board[position] = answer[position]

            if removed == blanks:
                return board, answer

    raise RuntimeError(
        "Could not generate a unique puzzle"
    )

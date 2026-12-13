import random
from sudoku import Sudoku


# Generate a Sudoku puzzle with exactly one solution
def generate_puzzle(difficulty):

    for _ in range(1000):

        puzzle = Sudoku(
            3, seed=random.randrange(1000000000)
        ).difficulty(difficulty)

        # Reject puzzles with multiple solutions
        if puzzle.get_difficulty() < 0:
            continue

        solution = puzzle.solve()

        # Flatten puzzle and replace empty cells with zeros
        board = [
            number or 0
            for row in puzzle.board
            for number in row
        ]

        answer = [
            number
            for row in solution.board
            for number in row
        ]

        return board, answer

    raise RuntimeError("Could not generate a unique puzzle")
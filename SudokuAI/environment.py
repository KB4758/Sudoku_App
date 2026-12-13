import random
from sudoku import Sudoku


# Generate a completed Sudoku board
def generate_board():

    puzzle = Sudoku(
        3, seed=random.randrange(1000000000)
    )

    return puzzle.solve().board


# Generate a Sudoku puzzle with a given number of blanks
def create_puzzle(blanks):

    board = generate_board()

    positions = random.sample(range(81), blanks)

    for position in positions:

        row = position // 9
        col = position % 9

        board[row][col] = 0

    return board


# Check whether placing a number is valid
def is_valid_move(board, row, col, number):

    if not 1 <= number <= 9:
        return False

    if board[row][col] != 0:
        return False

    # Check row and column
    for i in range(9):

        if board[row][i] == number:
            return False

        if board[i][col] == number:
            return False

    # Check 3x3 box
    start_row = (row // 3) * 3
    start_col = (col // 3) * 3

    for r in range(start_row, start_row + 3):

        for c in range(start_col, start_col + 3):

            if board[r][c] == number:
                return False

    return True


# Check whether a completed Sudoku is valid
def is_complete(board):

    expected = set(range(1, 10))

    # Check rows
    for row in board:

        if set(row) != expected:
            return False

    # Check columns
    for col in range(9):

        if set(board[row][col] for row in range(9)) != expected:
            return False

    # Check 3x3 boxes
    for r in range(0, 9, 3):

        for c in range(0, 9, 3):

            box = {
                board[i][j]
                for i in range(r, r + 3)
                for j in range(c, c + 3)
            }

            if box != expected:
                return False

    return True


# Check whether a puzzle has a solution
def is_solvable(board):

    puzzle = [
        [number if number != 0 else None for number in row]
        for row in board
    ]

    solution = Sudoku(3, 3, board=puzzle).solve()

    return is_complete(solution.board)


# Apply a move (retained for reinforcement learning)
def step(board, row, col, number):

    if not is_valid_move(board, row, col, number):
        return -2, False

    board[row][col] = number

    if not is_solvable(board):

        board[row][col] = 0

        return -1, False

    if is_complete(board):
        return 50, True

    return 2, False


# Print Sudoku board
def print_board(board):

    for row in board:
        print(row)
import random
from sudoku import Sudoku


def generate_board():
    puzzle = Sudoku(3, seed=random.randrange(1000000000))
    return puzzle.solve().board


def create_puzzle(blanks):
    board = generate_board()

    positions = random.sample(range(81), blanks)

    for position in positions:
        row = position // 9
        col = position % 9
        board[row][col] = 0

    return board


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


def is_solvable(board):
    solution = Sudoku(3, 3, board=board).solve()

    for row in solution.board:
        if None in row or 0 in row:
            return False

    return solution.validate()


def is_complete(board):
    for row in board:
        if 0 in row:
            return False

    return Sudoku(3, 3, board=board).validate()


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


def print_board(board):
    for row in board:
        print(row)
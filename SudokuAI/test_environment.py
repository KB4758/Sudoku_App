from environment import *

board = generate_board()

first = board[0][0]
second = board[0][1]

board[0][0] = 0
board[0][1] = 0

print_board(board)

print(is_solvable(board))
print(is_complete(board))

print(step(board, 0, 0, board[0][2]))
print(step(board, 0, 0, first))
print(step(board, 0, 1, second))

print(is_complete(board))
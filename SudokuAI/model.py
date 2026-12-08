import torch
from torch import nn


class SudokuAI(nn.Module):

    def __init__(self):
        super().__init__()

        self.embedding = nn.Embedding(10, 32)
        self.position = nn.Embedding(81, 32)

        layer = nn.TransformerEncoderLayer(
            d_model=32,
            nhead=4,
            dim_feedforward=128,
            batch_first=True
        )

        self.transformer = nn.TransformerEncoder(
            layer, num_layers=2
        )

        self.output = nn.Linear(32, 9)

    def forward(self, board):
        positions = torch.arange(81, device=board.device)

        x = self.embedding(board) + self.position(positions)
        x = self.transformer(x)

        return self.output(x)
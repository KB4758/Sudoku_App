import torch
from torch import nn


class SudokuAI(nn.Module):

    def __init__(self):
        super().__init__()

        # Number and positional embeddings
        self.embedding = nn.Embedding(10, 64)
        self.position = nn.Embedding(81, 64)

        # Transformer layer
        layer = nn.TransformerEncoderLayer(
            d_model=64,
            nhead=4,
            dim_feedforward=256,
            dropout=0.1,
            batch_first=True
        )

        # Four Transformer layers
        self.transformer = nn.TransformerEncoder(
            layer, num_layers=4
        )

        # Convert each embedding into 9 possible answers
        self.output = nn.Linear(64, 9)

    def forward(self, board):

        positions = torch.arange(
            81, device=board.device
        )

        # Combine number and positional embeddings
        x = self.embedding(board) + self.position(positions)

        # Process relationships between cells
        x = self.transformer(x)

        # Return logits
        return self.output(x)
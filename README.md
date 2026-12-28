# Sudoku AI

A personal project combining machine learning and Android development to create a Sudoku app with an independently trained neural network capable of solving puzzles without hardcoded Sudoku rules.

## Neural Network

Built from scratch using Python and PyTorch, the network uses a Transformer architecture to learn relationships between cells through supervised training.

The network evaluates the entire board, predicts the probabilities of each possible digit, and selects one cell to fill based on its confidence and the difference between its two most likely predictions. This process repeats until the puzzle is complete.

### Training Features

- GPU-accelerated training with batches of 256 puzzles
- Automatic difficulty progression and learning rate adjustments
- Replay buffer for revisiting previous mistakes
- Digit randomization to improve generalization
- Automatic checkpoint saving and recovery
- Interactive prediction viewer for analyzing individual decisions

### Model Architecture

| Parameter | Value |
| --- | --- |
| Transformer layers | 6 |
| Embedding dimensions | 128 |
| Attention heads | 8 |
| Optimizer | Adam |
| Loss function | Cross-Entropy |
| Validation puzzles | 5,000 |

**Best recorded performance:** 98.2% whole-puzzle completion accuracy on Sudoku puzzles with 50 missing cells using the previous four-layer architecture.

## Android Application

Developed using Java and XML in Android Studio, the application allows users to create, validate, and solve custom Sudoku puzzles through a minimal, dark-themed interface.

### Features

- Custom puzzle creation
- Backtracking solver for validation and uniqueness checking
- Pencil notes and number highlighting
- Multi-color cell annotations
- Remaining digit counters
- Undo, erase, and timer functionality
- Offline gameplay

## Future Development

The neural network and Android application currently operate independently. Once training is complete, I plan to export the network to ONNX and integrate it directly into the application using ONNX Runtime.

This will enable:

- AI-generated hints
- Step-by-step neural network predictions
- Automatic puzzle solving
- Completely offline neural network inference

## Technologies

Python · PyTorch · Java · XML · Android Studio · HTML · CSS · JavaScript · ONNX Runtime (planned)

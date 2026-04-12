"""
nn_utils.py
-----------
Utility functions for converting board states to neural network tensors.

This module provides functions to convert the game's board representation
(plain dict: {(col, row): 'B'/'W'}) into tensor format suitable for
neural network input.
"""

import numpy as np
import torch


def board_to_numpy(board, dtype=np.float32):
    """
    Convert board dict to a NumPy array.

    The board is represented as a (2, 8, 8) array:
      - Channel 0: White pieces ('W') — 1.0 where White, 0.0 elsewhere
      - Channel 1: Black pieces ('B') — 1.0 where Black, 0.0 elsewhere

    Parameters
    ----------
    board : dict
        {(col, row): 'B' or 'W', ...} where col, row ∈ [1, 8]
    dtype : type
        NumPy dtype for the output array (default: float32)

    Returns
    -------
    np.ndarray of shape (2, 8, 8)
    """
    tensor = np.zeros((2, 8, 8), dtype=dtype)

    for (col, row), piece in board.items():
        # Convert 1-indexed (col, row) to 0-indexed array [row-1, col-1]
        row_idx = row - 1
        col_idx = col - 1

        if piece == 'W':
            tensor[0, row_idx, col_idx] = 1.0
        elif piece == 'B':
            tensor[1, row_idx, col_idx] = 1.0

    return tensor


def board_to_tensor(board, device='cpu'):
    """
    Convert board dict to a PyTorch tensor.

    Parameters
    ----------
    board : dict
        {(col, row): 'B' or 'W', ...}
    device : str
        PyTorch device ('cpu' or 'cuda')

    Returns
    -------
    torch.Tensor of shape (1, 2, 8, 8) — batched single sample
    """
    numpy_tensor = board_to_numpy(board)
    # Add batch dimension: (2, 8, 8) → (1, 2, 8, 8)
    torch_tensor = torch.from_numpy(numpy_tensor).unsqueeze(0).float()
    return torch_tensor.to(device)


def batch_boards_to_tensor(boards, device='cpu'):
    """
    Convert a list of board dicts to a batched PyTorch tensor.

    Parameters
    ----------
    boards : list of dict
        Each dict is {(col, row): 'B' or 'W', ...}
    device : str
        PyTorch device

    Returns
    -------
    torch.Tensor of shape (batch_size, 2, 8, 8)
    """
    batch = []
    for board in boards:
        numpy_tensor = board_to_numpy(board)
        batch.append(numpy_tensor)

    stacked = np.stack(batch, axis=0)  # (batch_size, 2, 8, 8)
    torch_tensor = torch.from_numpy(stacked).float()
    return torch_tensor.to(device)

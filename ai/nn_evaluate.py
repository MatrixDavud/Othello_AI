"""
nn_evaluate.py
--------------
Evaluation function using the trained neural network.

Provides a drop-in replacement for the heuristic evaluate() function.
The neural network is loaded once at module import time for efficiency.
"""

import os
import torch
from ai.nn_model import OthelloNet
from ai.nn_utils import board_to_tensor

# =========================================================================
# Global model instance (loaded once at import)
# =========================================================================

_model = None
_device = None
MODEL_PATH = 'ai/othello_model.pth'


def _get_device():
    """Determine and cache the device."""
    global _device
    if _device is None:
        _device = 'cuda' if torch.cuda.is_available() else 'cpu'
    return _device


def load_model(model_path=None, device=None):
    """
    Load the trained neural network model.

    This function is called automatically on first use of evaluate_with_nn().
    Can also be called manually if you want to load a different model or
    specify the device explicitly.

    Parameters
    ----------
    model_path : str, optional
        Path to model weights file. If None, uses MODULE_PATH.
        If the file doesn't exist, returns None (model not trained yet).
    device : str, optional
        PyTorch device ('cpu' or 'cuda'). If None, auto-detects.

    Returns
    -------
    model : OthelloNet or None
        Loaded model on the specified device, or None if file not found.
    """
    global _model, _device

    if device is not None:
        _device = device
    else:
        _device = _get_device()

    if model_path is None:
        model_path = MODEL_PATH

    # Check if file exists
    if not os.path.exists(model_path):
        print(f"Warning: Model file not found at {model_path}")
        print("Train the model first using: python -m ai.nn_train")
        return None

    # Create model architecture
    model = OthelloNet(use_batch_norm=True)

    # Load weights
    try:
        state_dict = torch.load(model_path, map_location=_device)
        model.load_state_dict(state_dict)
        model.to(_device)
        model.eval()  # Set to evaluation mode
        print(f"Model loaded from {model_path}")
        return model
    except Exception as e:
        print(f"Error loading model: {e}")
        return None


def _ensure_model_loaded():
    """Load model if not already loaded."""
    global _model
    if _model is None:
        _model = load_model()
    return _model


def evaluate_with_nn(board, scale=1.0):
    """
    Evaluate a board position using the trained neural network.

    This is a drop-in replacement for ai.minimax.evaluate().
    The output is on the same scale as heuristic evaluation (or can be scaled).

    Parameters
    ----------
    board : dict
        Board state {(col, row): 'B' or 'W', ...}
    scale : float
        Scaling factor for the output (default: 1.0).
        Use scale=100 to match the heuristic evaluator's typical output range.

    Returns
    -------
    float
        Evaluation score (positive = good for AI/'W', negative = good for human/'B')
    """
    model = _ensure_model_loaded()

    if model is None:
        raise RuntimeError(
            "Neural network model not loaded. Train it first using: python -m ai.nn_train"
        )

    # Convert board to tensor
    device = _get_device()
    board_tensor = board_to_tensor(board, device=device)

    # Forward pass
    with torch.no_grad():
        output = model(board_tensor)
        # output shape: (1, 1) → squeeze to scalar
        score = output.item() * scale

    return score


def evaluate_batch(boards, scale=1.0):
    """
    Evaluate multiple board positions in a batch (more efficient).

    Parameters
    ----------
    boards : list of dict
        List of board states
    scale : float
        Scaling factor for outputs

    Returns
    -------
    list of float
        Evaluation scores for each board
    """
    from ai.nn_utils import batch_boards_to_tensor

    model = _ensure_model_loaded()

    if model is None:
        raise RuntimeError(
            "Neural network model not loaded. Train it first using: python -m ai.nn_train"
        )

    device = _get_device()
    boards_tensor = batch_boards_to_tensor(boards, device=device)

    with torch.no_grad():
        outputs = model(boards_tensor)
        scores = (outputs.squeeze(-1) * scale).cpu().numpy().tolist()

    return scores


if __name__ == '__main__':
    # Simple test: load model and evaluate a board
    print("Testing NN evaluation...")
    from game.game_wrapper import get_initial_board

    board, _ = get_initial_board()
    try:
        score = evaluate_with_nn(board, scale=100.0)
        print(f"NN evaluation of starting position: {score:.2f}")
    except RuntimeError as e:
        print(f"Error: {e}")

"""
nn_train.py
-----------
Training pipeline for the neural network evaluation function.

This module:
  1. Generates training data using Minimax + heuristic evaluation
  2. Trains the neural network to mimic the heuristic evaluator
  3. Saves checkpoints frequently to prevent loss from interruptions
  4. Supports resuming training from checkpoints

The training data comes from self-play using the existing Minimax AI,
with board positions labeled by their heuristic evaluation scores.

Features for reliability:
  - Checkpoints saved every N epochs
  - Checkpoint metadata (epoch, losses) saved
  - Resume capability from last checkpoint
"""

import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from datetime import datetime

from game.game_wrapper import (
    get_initial_board, get_valid_moves, apply_move,
    is_game_over, opponent
)
from ai.minimax import get_best_move, evaluate, get_best_move_for_player
from ai.nn_model import create_model
from ai.nn_utils import batch_boards_to_tensor


# =========================================================================
# Data Generation
# =========================================================================

def generate_training_data(num_games=10, depth=3, max_positions_per_game=100):
    """
    Generate training data by simulating games using Minimax AI.

    Each game is played between two agents (both using Minimax with the
    heuristic evaluator). For each position reached, we store:
      (board_state, heuristic_evaluation_score)

    Parameters
    ----------
    num_games : int
        Number of games to simulate (default: 10)
    depth : int
        Minimax search depth for data generation (default: 3)
        Lower depth = faster but less strategic positions
    max_positions_per_game : int
        Maximum positions to collect per game (default: 100)
        Increased from 30 to capture more board diversity

    Returns
    -------
    boards : list of dict
        Board states as {(col, row): 'B' or 'W', ...}
    scores : list of float
        Heuristic evaluation scores for each board
    """
    boards = []
    scores = []

    for game_idx in range(num_games):
        print(f"  Generating game {game_idx + 1}/{num_games}...", end=" ")

        board, current_player = get_initial_board()
        positions_in_game = 0
        consecutive_passes = 0

        while not is_game_over(board) and positions_in_game < max_positions_per_game:
            # Record this position and its heuristic eval
            boards.append(board.copy())
            score = evaluate(board)
            scores.append(score)
            positions_in_game += 1

            # Get valid moves for current player
            valid_moves = get_valid_moves(board, current_player)

            if not valid_moves:
                # Current player must pass
                consecutive_passes += 1
                current_player = opponent(current_player)
                
                # Check if opponent can move
                if not get_valid_moves(board, current_player):
                    # Both players stuck - game over
                    break
            else:
                consecutive_passes = 0
                # Use minimax to get best move for current player
                # ← FIX: This works for ANY player, not just AI
                best_move = get_best_move_for_player(board, current_player, depth=depth)

                if best_move is None:
                    # Shouldn't happen if valid_moves is non-empty, but safety check
                    consecutive_passes += 1
                    current_player = opponent(current_player)
                else:
                    # Apply move and switch player
                    board = apply_move(board, best_move, current_player)
                    current_player = opponent(current_player)

        print(f"({positions_in_game} positions)")

    print(f"Total training positions: {len(boards)}")
    return boards, scores


# =========================================================================
# Training Loop
# =========================================================================

def train_model(
    boards,
    scores,
    epochs=50,
    batch_size=32,
    learning_rate=0.001,
    device='cpu',
    validation_split=0.1,
    checkpoint_dir='ai/checkpoints',
    checkpoint_interval=5,
    resume=False
):
    """
    Train the OthelloNet model on the generated data with checkpoint support.

    Saves checkpoints every N epochs to handle interruptions (wifi loss, etc.).

    Parameters:
    -----------------------
    boards : list of dict
        Board states
    scores : list of float
        Corresponding evaluation scores
    epochs : int
        Number of training epochs (default: 50)
    batch_size : int
        Batch size for training (default: 32)
    learning_rate : float
        Adam optimizer learning rate (default: 0.001)
    device : str
        PyTorch device ('cpu' or 'cuda', default: 'cpu')
    validation_split : float
        Fraction of data to use for validation (default: 0.1)
    checkpoint_dir : str
        Directory to save checkpoints (default: 'ai/checkpoints')
    checkpoint_interval : int
        Save checkpoint every N epochs (default: 5)
    resume : bool
        Resume from last checkpoint if available (default: False)

    Returns
    -------
    model : OthelloNet
        Trained model
    train_losses : list
        Training loss at each epoch
    val_losses : list
        Validation loss at each epoch
    """
    # Create checkpoint directory
    os.makedirs(checkpoint_dir, exist_ok=True)

    # Convert boards and scores to tensors
    print("Converting boards to tensors...")
    boards_tensor = batch_boards_to_tensor(boards, device=device)
    scores_tensor = torch.tensor(scores, dtype=torch.float32, device=device)
    
    # ===== NORMALIZE SCORES TO [-1, 1] =====
    # The neural network outputs are in [-1, 1] (via Tanh activation)
    # So targets must also be in [-1, 1] for proper MSE loss computation
    scores_min = scores_tensor.min()
    scores_max = scores_tensor.max()
    
    # Avoid division by zero if all scores are the same
    if scores_max == scores_min:
        scores_tensor_normalized = torch.zeros_like(scores_tensor)
    else:
        # Normalize: (x - min) / (max - min) * 2 - 1  →  maps to [-1, 1]
        scores_tensor_normalized = 2 * (scores_tensor - scores_min) / (scores_max - scores_min) - 1
    
    scores_tensor = scores_tensor_normalized.unsqueeze(1)
    
    print(f"  Score range before normalization: [{scores_min.item():.4f}, {scores_max.item():.4f}]")
    print(f"  Score range after normalization: [-1.0000, 1.0000]")

    # Create dataset and dataloaders
    dataset = TensorDataset(boards_tensor, scores_tensor)

    # Split into train and validation
    total_size = len(dataset)
    val_size = int(total_size * validation_split)
    train_size = total_size - val_size

    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size]
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    # Create model
    print("Creating model...")
    model = create_model(use_batch_norm=True, device=device)

    # Loss and optimizer
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # Training loop
    train_losses = []
    val_losses = []
    start_epoch = 0

    # Try to resume from checkpoint
    if resume:
        checkpoint_path = _find_latest_checkpoint(checkpoint_dir)
        if checkpoint_path:
            start_epoch, train_losses, val_losses, model, optimizer = \
                _load_checkpoint(checkpoint_path, model, optimizer, device)
            print(f"Resumed from checkpoint at epoch {start_epoch}")
        else:
            print("No checkpoint found. Starting from scratch.")

    print(f"Training from epoch {start_epoch} to {epochs}")
    print(f"Checkpoints will be saved every {checkpoint_interval} epochs to {checkpoint_dir}\n")

    for epoch in range(start_epoch, epochs):
        # ===== Training phase =====
        model.train()
        train_loss = 0.0
        train_batches = 0

        for batch_boards, batch_scores in train_loader:
            # Forward pass
            outputs = model(batch_boards)
            loss = criterion(outputs, batch_scores)

            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            train_batches += 1

        avg_train_loss = train_loss / train_batches
        train_losses.append(avg_train_loss)

        # ===== Validation phase =====
        model.eval()
        val_loss = 0.0
        val_batches = 0

        with torch.no_grad():
            for batch_boards, batch_scores in val_loader:
                outputs = model(batch_boards)
                loss = criterion(outputs, batch_scores)
                val_loss += loss.item()
                val_batches += 1

        avg_val_loss = val_loss / val_batches if val_batches > 0 else 0
        val_losses.append(avg_val_loss)

        # Print progress
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(
                f"Epoch {epoch + 1:3d}/{epochs} | "
                f"Train Loss: {avg_train_loss:.6f} | "
                f"Val Loss: {avg_val_loss:.6f}"
            )

        # Save checkpoint at intervals
        if (epoch + 1) % checkpoint_interval == 0:
            checkpoint_path = os.path.join(
                checkpoint_dir,
                f'checkpoint_epoch_{epoch + 1:03d}.pt'
            )
            _save_checkpoint(
                checkpoint_path, epoch + 1, train_losses, val_losses,
                model, optimizer, checkpoint_dir
            )
            print(f"  ✓ Checkpoint saved to {checkpoint_path}")

    print(f"\nTraining complete!")
    return model, train_losses, val_losses


def save_model(model, filepath='ai/othello_model.pth'):
    """
    Save trained model to disk.

    Parameters
    ----------
    model : OthelloNet
        Trained model
    filepath : str
        Path to save the model (default: 'ai/othello_model.pth')
    """
    os.makedirs(os.path.dirname(filepath) or '.', exist_ok=True)
    torch.save(model.state_dict(), filepath)
    print(f"✓ Model saved to {filepath}")


# =========================================================================
# Checkpoint Management (for handling interruptions)
# =========================================================================

def _save_checkpoint(checkpoint_path, epoch, train_losses, val_losses, model, optimizer, checkpoint_dir):
    """
    Save a checkpoint with model, optimizer, and training history.

    Parameters
    ----------
    checkpoint_path : str
        Path to save checkpoint
    epoch : int
        Current epoch number
    train_losses : list
        Training losses so far
    val_losses : list
        Validation losses so far
    model : OthelloNet
        Model to save
    optimizer : torch.optim.Optimizer
        Optimizer to save
    checkpoint_dir : str
        Directory containing checkpoints (for metadata)
    """
    checkpoint = {
        'epoch': epoch,
        'train_losses': train_losses,
        'val_losses': val_losses,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'timestamp': datetime.now().isoformat(),
    }

    os.makedirs(checkpoint_dir, exist_ok=True)
    torch.save(checkpoint, checkpoint_path)

    # Also save metadata as JSON for easy inspection
    metadata_path = os.path.join(checkpoint_dir, 'checkpoint_metadata.json')
    metadata = {
        'latest_checkpoint': checkpoint_path,
        'latest_epoch': epoch,
        'latest_train_loss': train_losses[-1] if train_losses else None,
        'latest_val_loss': val_losses[-1] if val_losses else None,
        'timestamp': datetime.now().isoformat(),
    }
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)


def _find_latest_checkpoint(checkpoint_dir):
    """
    Find the latest checkpoint file in the directory.

    Parameters
    ----------
    checkpoint_dir : str
        Directory containing checkpoints

    Returns
    -------
    str or None
        Path to latest checkpoint, or None if no checkpoints exist
    """
    if not os.path.exists(checkpoint_dir):
        return None

    checkpoint_files = [
        f for f in os.listdir(checkpoint_dir)
        if f.startswith('checkpoint_epoch_') and f.endswith('.pt')
    ]

    if not checkpoint_files:
        return None

    # Sort by epoch number (descending) and return the latest
    checkpoint_files.sort(reverse=True)
    return os.path.join(checkpoint_dir, checkpoint_files[0])


def _load_checkpoint(checkpoint_path, model, optimizer, device):
    """
    Load a checkpoint to resume training.

    Parameters
    ----------
    checkpoint_path : str
        Path to checkpoint file
    model : OthelloNet
        Model to load state into
    optimizer : torch.optim.Optimizer
        Optimizer to load state into
    device : str
        Device to load checkpoint to

    Returns
    -------
    tuple
        (epoch, train_losses, val_losses, model, optimizer)
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)

    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    epoch = checkpoint['epoch']
    train_losses = checkpoint['train_losses']
    val_losses = checkpoint['val_losses']

    print(f"Loaded checkpoint from {checkpoint_path}")
    print(f"  Epoch: {epoch}")
    print(f"  Train loss: {train_losses[-1]:.6f}")
    print(f"  Val loss: {val_losses[-1]:.6f}")

    return epoch, train_losses, val_losses, model, optimizer


# =========================================================================
# Main training function
# =========================================================================

def main(resume=False, num_games=10, depth=3, epochs=50):
    """
    Full training pipeline: generate data, train model, save.

    Parameters
    ----------
    resume : bool
        Resume from the last checkpoint if available
    num_games : int
        Number of games to generate for training data
    depth : int
        Minimax search depth for data generation
    epochs : int
        Number of training epochs
    """
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print("=" * 70)
    print(f"Training Neural Network (Device: {device})")
    print("=" * 70)
    print()

    # If resuming, try to load from checkpoint
    if resume:
        checkpoint_path = _find_latest_checkpoint('ai/checkpoints')
        if checkpoint_path:
            print(f"Will resume training from: {checkpoint_path}")
            print()

    # Generate training data only if not resuming
    # (or if needed, you could store data with checkpoints)
    print("=== Generating Training Data ===")
    boards, scores = generate_training_data(
        num_games=num_games,
        depth=depth,
        max_positions_per_game=30
    )
    print()

    # Train model
    print("=== Training Neural Network ===")
    model, train_losses, val_losses = train_model(
        boards,
        scores,
        epochs=epochs,
        batch_size=32,
        learning_rate=0.001,
        device=device,
        validation_split=0.1,
        checkpoint_dir='ai/checkpoints',
        checkpoint_interval=5,
        resume=resume
    )
    print()

    # Save final model
    print("=== Saving Final Model ===")
    save_model(model, filepath='ai/othello_model.pth')
    print()

    print("=" * 70)
    print("Training pipeline complete!")
    print("=" * 70)


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(
        description='Train neural network for Reversi evaluation'
    )
    parser.add_argument(
        '--resume',
        action='store_true',
        help='Resume training from the last checkpoint'
    )
    parser.add_argument(
        '--num-games',
        type=int,
        default=10,
        help='Number of games to generate for training data (default: 10)'
    )
    parser.add_argument(
        '--depth',
        type=int,
        default=3,
        help='Minimax search depth for data generation (default: 3)'
    )
    parser.add_argument(
        '--epochs',
        type=int,
        default=50,
        help='Number of training epochs (default: 50)'
    )

    args = parser.parse_args()
    main(
        resume=args.resume,
        num_games=args.num_games,
        depth=args.depth,
        epochs=args.epochs
    )

"""
quick_start_nn.py
-----------------
Quick-start script for the neural network system.

Run this to:
  1. Train a neural network model (if not already trained)
  2. Test it on sample boards
  3. Optionally play a game

Usage:
  python quick_start_nn.py [--no-train] [--play-game]
"""

import os
import sys
import argparse
import torch
from game.game_wrapper import get_initial_board, get_valid_moves, apply_move, is_game_over, get_winner, opponent
from ai.minimax import evaluate as heuristic_evaluate
from ai.nn_train import generate_training_data, train_model, save_model
from ai.nn_evaluate import evaluate_with_nn, load_model
from ai.nn_minimax import get_best_move_nn
from ai.minimax import get_best_move as heuristic_get_best_move


def print_board(board):
    """Pretty-print a board."""
    print("  1 2 3 4 5 6 7 8")
    for row in range(1, 9):
        line = f"{row} "
        for col in range(1, 9):
            cell = board.get((col, row), '.')
            line += cell + ' '
        print(line)
    b = sum(v == 'B' for v in board.values())
    w = sum(v == 'W' for v in board.values())
    print(f"  Black: {b}  White: {w}\n")


def train_if_needed():
    """Train model if it doesn't exist."""
    if os.path.exists('ai/othello_model.pth'):
        print("✓ Model already exists at ai/othello_model.pth")
        return True

    print("\n" + "=" * 70)
    print("TRAINING NEURAL NETWORK")
    print("=" * 70)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}\n")

    try:
        # Generate data
        print("Generating training data...")
        boards, scores = generate_training_data(num_games=10, depth=3)
        print()

        # Train
        print("Training model...")
        model, _, _ = train_model(
            boards, scores,
            epochs=50,
            batch_size=32,
            learning_rate=0.001,
            device=device,
            validation_split=0.1
        )
        print()

        # Save
        save_model(model, filepath='ai/othello_model.pth')
        print("\n✓ Model trained and saved successfully!")
        return True

    except Exception as e:
        print(f"\n✗ Training failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_evaluation():
    """Test NN evaluation on sample boards."""
    print("\n" + "=" * 70)
    print("TESTING NN EVALUATION")
    print("=" * 70 + "\n")

    try:
        # Load model
        load_model()

        # Test on initial board
        board, _ = get_initial_board()
        print("Initial board:")
        print_board(board)

        heuristic_score = heuristic_evaluate(board)
        nn_score = evaluate_with_nn(board, scale=100.0)

        print(f"Heuristic evaluation: {heuristic_score:>8.2f}")
        print(f"NN evaluation:        {nn_score:>8.2f}")
        print()

        # Make a few moves
        moves_to_make = [(3, 4), (5, 6), (5, 4)]
        current_player = 'B'

        for move in moves_to_make:
            if move not in get_valid_moves(board, current_player):
                current_player = opponent(current_player)
            if move in get_valid_moves(board, current_player):
                board = apply_move(board, move, current_player)
                current_player = opponent(current_player)

        print("After a few moves:")
        print_board(board)

        heuristic_score = heuristic_evaluate(board)
        nn_score = evaluate_with_nn(board, scale=100.0)

        print(f"Heuristic evaluation: {heuristic_score:>8.2f}")
        print(f"NN evaluation:        {nn_score:>8.2f}")
        print()

        print("✓ Evaluation tests passed!")
        return True

    except Exception as e:
        print(f"✗ Evaluation test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def play_sample_game():
    """Play a short sample game using NN AI."""
    print("\n" + "=" * 70)
    print("PLAYING SAMPLE GAME (NN AI vs Heuristic AI)")
    print("=" * 70)
    print("White: NN AI")
    print("Black: Heuristic AI\n")

    try:
        board, current_player = get_initial_board()
        move_count = 0
        max_moves = 15  # Short game for demo

        while not is_game_over(board) and move_count < max_moves:
            valid_moves = get_valid_moves(board, current_player)

            if not valid_moves:
                current_player = opponent(current_player)
                continue

            # Get move
            if current_player == 'W':
                move = get_best_move_nn(board, depth=2, scale=100.0)
            else:
                move = heuristic_get_best_move(board, depth=2)

            if move is None:
                current_player = opponent(current_player)
                continue

            board = apply_move(board, move, current_player)
            move_count += 1
            print(f"Move {move_count}: {current_player} plays {move}")

            current_player = opponent(current_player)

        print()
        print("Final board:")
        print_board(board)

        winner = get_winner(board)
        if winner:
            winner_name = "White (NN)" if winner == 'W' else "Black (Heuristic)"
            print(f"Winner: {winner_name}")
        else:
            print("Draw!")

        return True

    except Exception as e:
        print(f"✗ Game failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    parser = argparse.ArgumentParser(
        description='Quick-start script for Reversi NN evaluation system'
    )
    parser.add_argument(
        '--no-train',
        action='store_true',
        help='Skip training, use existing model'
    )
    parser.add_argument(
        '--play-game',
        action='store_true',
        help='Play a sample game after testing'
    )
    parser.add_argument(
        '--test-only',
        action='store_true',
        help='Only test, do not train'
    )

    args = parser.parse_args()

    print("\n" + "╔" + "=" * 68 + "╗")
    print("║" + " " * 68 + "║")
    print("║" + "  REVERSI NN EVALUATION SYSTEM - QUICK START".center(68) + "║")
    print("║" + " " * 68 + "║")
    print("╚" + "=" * 68 + "╝")

    # Step 1: Train if needed
    if not args.test_only:
        if args.no_train:
            print("\nSkipping training (--no-train flag set)")
        else:
            if not train_if_needed():
                print("\nAborted: Training failed")
                sys.exit(1)

    # Step 2: Test evaluation
    if not test_evaluation():
        print("\nAborted: Evaluation test failed")
        sys.exit(1)

    # Step 3: Play game if requested
    if args.play_game:
        if not play_sample_game():
            print("\nAborted: Game failed")
            sys.exit(1)

    print("\n" + "=" * 70)
    print("✓ QUICK START COMPLETED SUCCESSFULLY!")
    print("=" * 70)
    print("\nNext steps:")
    print("  1. Read README_NEURAL_NETWORK_SYSTEM.md for detailed documentation")
    print("  2. Explore ai/nn_evaluate.py to use evaluate_with_nn() in your code")
    print("  3. Run 'python test_nn_system.py' for comprehensive testing")
    print("  4. Modify ai/nn_model.py to experiment with architecture changes")
    print()


if __name__ == '__main__':
    main()

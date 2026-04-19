"""
test_nn_system.py
-----------------
Comprehensive test and demonstration of the neural network evaluation system.

This script:
  1. Trains the neural network model
  2. Tests evaluation on sample boards
  3. Compares NN evaluation with heuristic evaluation
  4. Optionally plays a game using the NN-based AI
"""

import torch
from game.game_wrapper import (
    get_initial_board, get_valid_moves, apply_move,
    is_game_over, get_winner, opponent
)
from ai.minimax import evaluate as heuristic_evaluate, get_best_move as heuristic_get_best_move
from ai.nn_train import generate_training_data, train_model, save_model
from ai.nn_evaluate import evaluate_with_nn
from ai.nn_minimax import get_best_move_nn


def print_board(board):
    """Pretty-print a board state."""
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


def test_training():
    """Test 1: Train the neural network."""
    print("=" * 70)
    print("TEST 1: Training Neural Network")
    print("=" * 70)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}\n")

    # Generate data
    print("Generating training data...")
    boards, scores = generate_training_data(
        num_games=10,
        depth=3,
        max_positions_per_game=30
    )
    print(f"Generated {len(boards)} training positions\n")

    # Train model
    print("Training model...")
    model, train_losses, val_losses = train_model(
        boards,
        scores,
        epochs=50,
        batch_size=32,
        learning_rate=0.001,
        device=device,
        validation_split=0.1
    )
    print()

    # Save model
    save_model(model, filepath='ai/othello_model.pth')

    return model


def test_evaluation():
    """Test 2: Evaluate boards with both systems."""
    print("\n" + "=" * 70)
    print("TEST 2: Board Evaluation Comparison")
    print("=" * 70 + "\n")

    # Generate a few test boards
    boards = []
    board, _ = get_initial_board()

    # Make some moves to get varied positions
    moves = [
        (3, 4),  # Black's optimal opening move
        (5, 6),  # White response
        (5, 4),  # Black
        (6, 4),  # White
    ]

    current_player = 'B'
    for move in moves:
        if move in get_valid_moves(board, current_player):
            board = apply_move(board, move, current_player)
            boards.append(board.copy())
            current_player = opponent(current_player)

    # Evaluate each board with both systems
    print(f"{'Board #':<8} {'Heuristic':<15} {'NN Evaluation':<15} {'Difference':<10}")
    print("-" * 50)

    for i, test_board in enumerate(boards, 1):
        heuristic_score = heuristic_evaluate(test_board)
        try:
            nn_score = evaluate_with_nn(test_board, scale=100.0)
            diff = abs(heuristic_score - nn_score)
            print(f"{i:<8} {heuristic_score:>14.2f} {nn_score:>14.2f} {diff:>9.2f}")
        except RuntimeError as e:
            print(f"{i:<8} {heuristic_score:>14.2f} {'ERROR':<14} {'---':<10}")
            print(f"         {str(e)}")
            break

    print()


def test_minimax_comparison():
    """Test 3: Compare move selection by both AIs."""
    print("\n" + "=" * 70)
    print("TEST 3: Move Selection Comparison (Heuristic vs NN)")
    print("=" * 70 + "\n")

    board, _ = get_initial_board()

    # Make one opening move (Black)
    moves = get_valid_moves(board, 'B')
    if moves:
        board = apply_move(board, moves[0], 'B')

    print("Board position:")
    print_board(board)

    # Get heuristic AI's move
    print("Finding heuristic AI's move...", end=" ", flush=True)
    try:
        heuristic_move = heuristic_get_best_move(board, depth=3)
        print(f"✓ {heuristic_move}")
    except Exception as e:
        print(f"ERROR: {e}")
        heuristic_move = None

    # Get NN AI's move
    print("Finding NN AI's move...", end=" ", flush=True)
    try:
        nn_move = get_best_move_nn(board, depth=3)
        print(f"✓ {nn_move}")
    except RuntimeError as e:
        print(f"ERROR: {e}")
        nn_move = None

    # Compare
    print()
    if heuristic_move and nn_move:
        if heuristic_move == nn_move:
            print("✓ Both AIs chose the same move!")
        else:
            print(f"! AIs chose different moves:")
            print(f"  Heuristic: {heuristic_move}")
            print(f"  NN:        {nn_move}")
    else:
        print("Could not complete comparison (one or both AIs errored)")

    print()


def play_game(use_nn_for_white=True, depth=2):
    """Test 4: Play a full game (AI vs AI or AI vs Heuristic)."""
    print("\n" + "=" * 70)
    print("TEST 4: Play a Full Game")
    print("=" * 70 + "\n")

    white_name = "NN AI" if use_nn_for_white else "Heuristic AI"
    print(f"White: {white_name} (depth={depth})")
    print(f"Black: Heuristic AI (depth={depth})\n")

    board, current_player = get_initial_board()
    move_count = 0
    max_moves = 60

    while not is_game_over(board) and move_count < max_moves:
        valid_moves = get_valid_moves(board, current_player)

        if not valid_moves:
            print(f"{current_player} has no moves, passing...")
            current_player = opponent(current_player)
            continue

        # Get AI move
        print(f"Move #{move_count + 1}: {current_player} thinking...", end=" ", flush=True)

        try:
            if current_player == 'W' and use_nn_for_white:
                move = get_best_move_nn(board, depth=depth)
            else:
                move = heuristic_get_best_move(board, depth=depth)

            if move is None:
                print("PASS")
                current_player = opponent(current_player)
                continue

            board = apply_move(board, move, current_player)
            print(f"→ {move}")
            move_count += 1

        except Exception as e:
            print(f"ERROR: {e}")
            break

    print()
    print("Final board:")
    print_board(board)

    winner = get_winner(board)
    if winner:
        print(f"Winner: {winner} {'(White - NN)' if use_nn_for_white and winner == 'W' else ''}")
    else:
        print("Game ended in a draw!")

    print()


def main():
    """Run all tests."""
    print("\n" + "╔" + "=" * 68 + "╗")
    print("║" + " " * 68 + "║")
    print("║" + "  REVERSI NN EVALUATION SYSTEM - COMPREHENSIVE TEST".center(68) + "║")
    print("║" + " " * 68 + "║")
    print("╚" + "=" * 68 + "╝\n")

    try:
        # Test 1: Training
        model = test_training()

        # Test 2: Evaluation
        test_evaluation()

        # Test 3: Move comparison
        test_minimax_comparison()

        # Test 4: Play a game
        play_game(use_nn_for_white=True, depth=2)

        print("=" * 70)
        print("ALL TESTS COMPLETED!")
        print("=" * 70)

    except Exception as e:
        print(f"\n❌ Error during testing: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()

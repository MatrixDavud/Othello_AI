"""
main.py
-------
Demonstration of the Minimax AI for Reversi.

Shows:
  1. The starting board
  2. The AI's chosen first move (as White — but White doesn't move first,
     so we simulate one Black move first to give the AI a proper position)
  3. A short automated game to depth 4 to verify everything works end-to-end.

Run with:
    python main.py
"""

from game.game_wrapper import (
    get_initial_board, get_valid_moves, apply_move,
    is_game_over, get_winner
)
from ai.minimax import get_best_move, evaluate, AI_PLAYER, HUMAN_PLAYER


# ---------------------------------------------------------------------------
# Utility: pretty-print a board dict
# ---------------------------------------------------------------------------

def print_board(board):
    print("  1 2 3 4 5 6 7 8")
    for row in range(1, 9):
        line = f"{row} "
        for col in range(1, 9):
            cell = board.get((col, row), '.')
            line += cell + ' '
        print(line)
    b = sum(v == 'B' for v in board.values())
    w = sum(v == 'W' for v in board.values())
    print(f"  Black: {b}  White: {w}")
    print()


# ---------------------------------------------------------------------------
# Demo 1: Show starting position and ask AI for its first move
# ---------------------------------------------------------------------------

def demo_first_move():
    print("=" * 50)
    print("DEMO 1 — Starting position & AI's first move")
    print("=" * 50)

    board, first_player = get_initial_board()
    print("Starting board (Black moves first):")
    print_board(board)

    # Black plays one move so White (AI) has a position to respond to
    black_moves = get_valid_moves(board, HUMAN_PLAYER)
    print(f"Black's legal moves: {black_moves}")

    # Black picks its first legal move (index 0 — just for demonstration)
    black_choice = black_moves[0]
    print(f"Black plays: {black_choice}")
    board = apply_move(board, black_choice, HUMAN_PLAYER)
    print_board(board)

    # Now ask the AI (White) for the best move
    print(f"AI (White) is thinking at depth 5 …")
    ai_move = get_best_move(board, depth=5)
    print(f"AI chose move: {ai_move}")

    board = apply_move(board, ai_move, AI_PLAYER)
    print("Board after AI move:")
    print_board(board)

    score = evaluate(board)
    print(f"Board evaluation (positive = good for AI/White): {score:.2f}")
    print()


# ---------------------------------------------------------------------------
# Demo 2: Play a short automated game (both sides use minimax at depth 4)
# ---------------------------------------------------------------------------

def demo_auto_game(depth=4, max_turns=60):
    print("=" * 50)
    print(f"DEMO 2 — Automated game (depth={depth})")
    print("=" * 50)

    board, current_player = get_initial_board()
    turn = 0

    while not is_game_over(board) and turn < max_turns:
        moves = get_valid_moves(board, current_player)

        if not moves:
            print(f"Turn {turn + 1}: {current_player} has no moves — passes.")
            # Switch player without applying a move
            current_player = 'W' if current_player == 'B' else 'B'
            continue

        # Both players use get_best_move for this demo
        # (In reality only White/AI uses it; human clicks in the GUI)
        move = get_best_move(board, depth=depth) if current_player == AI_PLAYER \
               else get_valid_moves(board, current_player)[0]  # Human: first legal move

        board = apply_move(board, move, current_player)
        turn += 1

        b = sum(v == 'B' for v in board.values())
        w = sum(v == 'W' for v in board.values())
        print(f"Turn {turn:2d}: {current_player} plays {move}  "
              f"→ Black {b:2d}  White {w:2d}")

        # Switch player
        current_player = 'W' if current_player == 'B' else 'B'

    print()
    print("Final board:")
    print_board(board)

    winner = get_winner(board)
    if winner == AI_PLAYER:
        print("Result: AI (White) wins!")
    elif winner == HUMAN_PLAYER:
        print("Result: Human (Black) wins!")
    else:
        print("Result: Draw!")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    demo_first_move()
    demo_auto_game(depth=3)   # depth 3 keeps demo fast; use 5 for full strength
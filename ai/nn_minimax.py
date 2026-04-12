"""
nn_minimax.py
-------------
Minimax with Alpha-Beta pruning using neural network evaluation.

This module provides the same minimax algorithm as ai/minimax.py,
but uses the neural network evaluator instead of the heuristic one.

This is an optional feature for comparing the two evaluation methods.

NOTE: This code is adapted from ai/minimax.py. We copy the logic here
to avoid modifying the original file, as per the project constraints.
"""

import math
from game.game_wrapper import (
    get_valid_moves, apply_move, is_game_over, opponent
)
from ai.nn_evaluate import evaluate_with_nn

# =========================================================================
# Player constants (same as minimax.py)
# =========================================================================
AI_PLAYER = 'W'
HUMAN_PLAYER = 'B'


# =========================================================================
# Minimax with Alpha-Beta Pruning using Neural Network Evaluator
# =========================================================================

def minimax_nn(board, depth, alpha, beta, maximizing_player, scale=100.0):
    """
    Minimax search with Alpha-Beta pruning using neural network evaluation.

    Parameters
    ----------
    board             : dict  {(col, row): 'B'/'W'} — current board state
    depth             : int   — how many more plies to search (0 = evaluate now)
    alpha             : float — best score the maximiser can guarantee so far
    beta              : float — best score the minimiser can guarantee so far
    maximizing_player : bool  — True when it is the AI's (White) turn
    scale             : float — scaling factor for NN output (default: 100.0)

    Returns
    -------
    float — the minimax score of this position (from AI/'W' perspective)
    """
    # Base cases
    if depth == 0 or is_game_over(board):
        return evaluate_with_nn(board, scale=scale)

    current_player = AI_PLAYER if maximizing_player else HUMAN_PLAYER
    moves = get_valid_moves(board, current_player)

    # If this player has no moves, they must pass
    if not moves:
        return minimax_nn(board, depth, alpha, beta, not maximizing_player, scale=scale)

    if maximizing_player:
        # AI wants to MAXIMISE the score
        best_score = -math.inf

        for move in moves:
            child_board = apply_move(board, move, current_player)
            score = minimax_nn(child_board, depth - 1, alpha, beta, False, scale=scale)

            best_score = max(best_score, score)
            alpha = max(alpha, best_score)

            if alpha >= beta:
                break  # Prune

        return best_score

    else:
        # Opponent wants to MINIMISE the score
        best_score = math.inf

        for move in moves:
            child_board = apply_move(board, move, current_player)
            score = minimax_nn(child_board, depth - 1, alpha, beta, True, scale=scale)

            best_score = min(best_score, score)
            beta = min(beta, best_score)

            if alpha >= beta:
                break  # Prune

        return best_score


def get_best_move_nn(board, depth=5, scale=100.0):
    """
    Find and return the best move for the AI player using NN evaluation.

    Parameters
    ----------
    board : dict
        Current board state
    depth : int
        Search depth (default: 5)
    scale : float
        Scaling factor for NN output (default: 100.0)

    Returns
    -------
    best_move : (int, int) or None
        Best move coordinates, or None if no legal moves
    """
    moves = get_valid_moves(board, AI_PLAYER)

    if not moves:
        return None

    best_move = None
    best_score = -math.inf
    alpha = -math.inf
    beta = math.inf

    for move in moves:
        child_board = apply_move(board, move, AI_PLAYER)
        score = minimax_nn(child_board, depth - 1, alpha, beta, False, scale=scale)

        if score > best_score:
            best_score = score
            best_move = move

        alpha = max(alpha, best_score)

    return best_move


if __name__ == '__main__':
    # Simple test
    print("Testing NN-based Minimax...")
    from game.game_wrapper import get_initial_board

    board, _ = get_initial_board()
    try:
        move = get_best_move_nn(board, depth=3)
        print(f"NN-based AI's best first move: {move}")
    except RuntimeError as e:
        print(f"Error: {e}")

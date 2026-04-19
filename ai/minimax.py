"""
minimax.py
----------
Minimax algorithm with Alpha-Beta pruning for Reversi — implemented from scratch.

Key concepts
~~~~~~~~~~~~
Minimax:
  Models the game as a tree. The AI (maximizing player) assumes it will always
  pick the move with the highest score, while the opponent (minimizing player)
  will always pick the move with the lowest score. By recursing to a fixed depth
  and evaluating leaf nodes with a heuristic, we approximate the best move.

Alpha-Beta Pruning:
  An optimisation that eliminates branches that cannot possibly affect the final
  decision. Two bounds are maintained:
    alpha — the best score the maximiser is already guaranteed (starts at -∞)
    beta  — the best score the minimiser is already guaranteed (starts at +∞)
  When alpha >= beta we "prune" the remaining children — they cannot change the
  outcome so there is no point searching them. This can dramatically reduce the
  number of nodes evaluated without changing the result.
"""

import math
from game.game_wrapper import get_valid_moves, apply_move, is_game_over, opponent

# ---------------------------------------------------------------------------
# Player constants
# AI plays as White ('W') — it is the maximising player.
# Human plays as Black ('B') — it is the minimising player.
# ---------------------------------------------------------------------------
AI_PLAYER    = 'W'
HUMAN_PLAYER = 'B'

# Corner positions on an 8×8 board.
# These never change once captured, making them highly strategic.
CORNERS = {(1, 1), (1, 8), (8, 1), (8, 8)}

def move_volatility(board, move, player):
    """
    Rough heuristic: how tactically sharp a move is.
    Higher = more forcing / unstable.
    """
    if move in CORNERS:
        return 100  # always tactical

    before_moves = len(get_valid_moves(board, opponent(player)))
    new_board = apply_move(board, move, player)
    after_moves = len(get_valid_moves(new_board, opponent(player)))

    # mobility swing + disc gain proxy
    disc_gain = abs(
        sum(1 for v in new_board.values() if v == player) -
        sum(1 for v in board.values() if v == player)
    )

    mobility_delta = abs(after_moves - before_moves)

    return disc_gain + 2 * mobility_delta


def is_tactical(board, move, player, threshold=3):
    return move_volatility(board, move, player) >= threshold

# Squares adjacent to corners are dangerous to play before owning the corner,
# because they can hand the corner to the opponent.
DANGER_SQUARES = {
    (1, 2), (2, 1), (2, 2),   # near (1,1)
    (1, 7), (2, 7), (2, 8),   # near (1,8)
    (7, 1), (8, 2), (7, 2),   # near (8,1)
    (7, 7), (7, 8), (8, 7),   # near (8,8)
}


# ===========================================================================
# Heuristic Evaluation Function
# ===========================================================================

def evaluate(board):
    """
    Static evaluation of `board` from the AI's (White/'W') perspective.
    A higher score means a better position for the AI.

    Three components are combined with carefully chosen weights:

    1. CORNER CONTROL  (weight: 25 per corner, ±200 for all 4)
       ---------------------------------------------------------------
       Corners are the most valuable squares on a Reversi board.
       A corner disc can never be flipped, so owning a corner provides
       a permanent positional advantage and enables building a wall of
       stable discs along the edge.  This is given the highest weight.

    2. MOBILITY  (weight: 5 per extra legal move)
       ---------------------------------------------------------------
       Having more legal moves than the opponent means greater flexibility
       and forces the opponent into bad positions. Being left with very few
       moves is a sign of a weak position even if you currently have many
       discs (because the opponent controls where the game goes).

    3. DISC DIFFERENCE  (weight: 1 per extra disc)
       ---------------------------------------------------------------
       The raw difference in disc counts. This matters most at the END of
       the game (the final disc count determines the winner), but during
       mid-game it is a poor guide because discs flip frequently. We assign
       it a low weight so it acts as a tiebreaker rather than the main driver.

    Returns
    -------
    float — positive = good for AI ('W'), negative = good for human ('B').
    """

    # ---- 1. Corner control ----
    ai_corners    = sum(1 for c in CORNERS if board.get(c) == AI_PLAYER)
    human_corners = sum(1 for c in CORNERS if board.get(c) == HUMAN_PLAYER)
    corner_score  = 25 * (ai_corners - human_corners)

    # Small penalty for occupying danger squares adjacent to unowned corners
    # (these squares give the opponent an easy route to the corner)
    ai_danger    = sum(1 for s in DANGER_SQUARES
                       if board.get(s) == AI_PLAYER
                       and not any(board.get(c) == AI_PLAYER
                                   for c in CORNERS if _adjacent_corner(s, c)))
    human_danger = sum(1 for s in DANGER_SQUARES
                       if board.get(s) == HUMAN_PLAYER
                       and not any(board.get(c) == HUMAN_PLAYER
                                   for c in CORNERS if _adjacent_corner(s, c)))
    danger_penalty = 3 * (ai_danger - human_danger)  # negative for AI if it occupies danger

    # ---- 2. Mobility ----
    ai_moves    = len(get_valid_moves(board, AI_PLAYER))
    human_moves = len(get_valid_moves(board, HUMAN_PLAYER))
    total_moves = ai_moves + human_moves
    if total_moves > 0:
        mobility_score = 5 * (ai_moves - human_moves)
    else:
        mobility_score = 0

    # ---- 3. Disc difference ----
    ai_discs    = sum(1 for v in board.values() if v == AI_PLAYER)
    human_discs = sum(1 for v in board.values() if v == HUMAN_PLAYER)
    disc_score  = 1 * (ai_discs - human_discs)

    return corner_score - danger_penalty + mobility_score + disc_score




def _adjacent_corner(danger_sq, corner):
    """Helper: return True if danger_sq is one of the 3 squares adjacent to corner."""
    cx, cy = corner
    dx, dy = danger_sq
    return abs(cx - dx) <= 1 and abs(cy - dy) <= 1


# ===========================================================================
# Minimax with Alpha-Beta Pruning
# ===========================================================================

def minimax(board, depth, alpha, beta, maximizing_player):
    """
    Minimax search with Alpha-Beta pruning.

    Parameters
    ----------
    board             : dict  {(col, row): 'B'/'W'} — current board state
    depth             : int   — how many more plies to search (0 = evaluate now)
    alpha             : float — best score the maximiser can guarantee so far
    beta              : float — best score the minimiser can guarantee so far
    maximizing_player : bool  — True when it is the AI's (White) turn

    Returns
    -------
    float — the minimax score of this position (from AI/'W' perspective)
    """

    # --- Base cases ---
    # Stop when the game is over
    if is_game_over(board):
        return evaluate(board)

    # Stop when we've reached the maximum search depth, and evaluate the position using quiescence search to mitigate horizon effect.
    if depth == 0:
        return quiescence(board, alpha, beta, maximizing_player)

    current_player = AI_PLAYER if maximizing_player else HUMAN_PLAYER
    moves = get_valid_moves(board, current_player)

    # If this player has no moves, they must pass — switch turns but keep depth.
    if not moves:
        # Recurse with the other player, same depth (this is a forced pass,
        # not a real ply, so we don't decrement depth).
        return minimax(board, depth, alpha, beta, not maximizing_player)

    if maximizing_player:
        # AI wants to MAXIMISE the score
        best_score = -math.inf

        for move in moves:
            child_board = apply_move(board, move, current_player)
            # Recurse: opponent's turn → minimizing
            score = minimax(child_board, depth - 1, alpha, beta, False)

            best_score = max(best_score, score)

            # Update alpha — the best the maximiser is guaranteed
            alpha = max(alpha, best_score)

            # Alpha-Beta cut-off: the minimiser above us will never choose
            # this branch because we've already found a score >= beta.
            if alpha >= beta:
                break   # ✂ Prune remaining siblings

        return best_score

    else:
        # Opponent wants to MINIMISE the score
        best_score = math.inf

        for move in moves:
            child_board = apply_move(board, move, current_player)
            # Recurse: AI's turn → maximizing
            score = minimax(child_board, depth - 1, alpha, beta, True)

            best_score = min(best_score, score)

            # Update beta — the best the minimiser is guaranteed
            beta = min(beta, best_score)

            # Alpha-Beta cut-off: the maximiser above us will never choose
            # this branch because we've already found a score <= alpha.
            if alpha >= beta:
                break   # ✂ Prune remaining siblings

        return best_score

def quiescence(board, alpha, beta, maximizing_player, depth=0, max_depth=3):
    """
    Extends search only on tactical (noisy) moves.
    Prevents horizon effect in volatile Othello positions.
    """

    stand_pat = evaluate(board)
    
    if depth >= max_depth:
        return stand_pat


    if maximizing_player:
        if stand_pat >= beta:
            return beta
        alpha = max(alpha, stand_pat)
    else:
        if stand_pat <= alpha:
            return alpha
        beta = min(beta, stand_pat)

    current_player = AI_PLAYER if maximizing_player else HUMAN_PLAYER
    moves = get_valid_moves(board, current_player)

    tactical_moves = [
        m for m in moves
        if is_tactical(board, m, current_player)
    ]

    # If no tactical moves → quiet position
    if not tactical_moves:
        return stand_pat

    if maximizing_player:
        value = -math.inf
        for move in tactical_moves:
            child = apply_move(board, move, current_player)
            value = max(value, quiescence(child, alpha, beta, False, depth+1, max_depth))
            alpha = max(alpha, value)

            if alpha >= beta:
                break

        return value

    else:
        value = math.inf
        for move in tactical_moves:
            child = apply_move(board, move, current_player)
            value = min(value, quiescence(child, alpha, beta, True, depth+1, max_depth))
            beta = min(beta, value)

            if alpha >= beta:
                break

        return value

# ===========================================================================
# Public interface: get the best move for the AI
# ===========================================================================

def get_best_move(board, depth=5):
    """
    Find and return the best move for the AI player ('W') using Minimax
    with Alpha-Beta pruning.

    Iterates over all legal AI moves, calls minimax on each resulting
    board, and picks the move with the highest score.

    Parameters
    ----------
    board : dict  — current board state
    depth : int   — search depth (default 5; higher = stronger but slower)

    Returns
    -------
    best_move : (int, int) or None if AI has no legal moves
    """
    moves = get_valid_moves(board, AI_PLAYER)

    if not moves:
        return None  # AI has no legal move; caller should pass turn

    best_move  = None
    best_score = -math.inf
    alpha      = -math.inf   # Will be updated as we find better moves
    beta       =  math.inf   # Upper bound passed into search

    for move in moves:
        child_board = apply_move(board, move, AI_PLAYER)
        # After AI plays, it's the human's (minimising) turn
        score = minimax(child_board, depth - 1, alpha, beta, False)

        if score > best_score:
            best_score = score
            best_move  = move

        # Update alpha for the root level (enables sibling pruning)
        alpha = max(alpha, best_score)

    return best_move


# ===========================================================================
# Player-Agnostic Minimax (for training data generation)
# ===========================================================================

def get_best_move_for_player(board, player, depth=3):
    """
    Get best move using minimax for ANY player (not just AI).
    
    This is needed for training data generation where we simulate
    both Black and White players using the same strategy.
    
    Parameters
    ----------
    board : dict
        Current board state {(col, row): 'B'/'W'}
    player : str
        'W' (White) or 'B' (Black) — which player to find move for
    depth : int
        Minimax search depth (default: 3)
    
    Returns
    -------
    move : (int, int) or None
        Best move for the player, or None if no legal moves
    """
    moves = get_valid_moves(board, player)
    if not moves:
        return None
    
    best_move = None
    best_score = -math.inf
    alpha = -math.inf
    beta = math.inf
    
    for move in moves:
        child_board = apply_move(board, move, player)
        # After this player moves, it's opponent's turn (minimizing)
        opponent_player = opponent(player)
        score = minimax_for_player(child_board, depth - 1, alpha, beta, 
                                   False, player)
        
        if score > best_score:
            best_score = score
            best_move = move
        
        alpha = max(alpha, best_score)
    
    return best_move


def minimax_for_player(board, depth, alpha, beta, maximizing, perspective_player):
    """
    Minimax for any player (not just AI player White).
    Evaluates position from perspective_player's viewpoint.
    
    Parameters
    ----------
    board : dict
        Current board state
    depth : int
        Remaining search depth
    alpha : float
        Alpha for pruning
    beta : float
        Beta for pruning
    maximizing : bool
        True if it's perspective_player's turn, False if opponent's turn
    perspective_player : str
        'B' or 'W' — whose perspective to evaluate from
    
    Returns
    -------
    float
        Evaluation score from perspective_player's viewpoint
    """
    # Base case: we've searched deep enough or game is over
    if depth == 0 or is_game_over(board):
        score = evaluate(board)
        # Invert score if evaluating from Black's perspective
        # (evaluate() is written from White's perspective)
        if perspective_player == 'B':
            score = -score
        return score
    
    if maximizing:
        # **perspective_player's turn** — they want to maximize
        valid_moves = get_valid_moves(board, perspective_player)
        
        if not valid_moves:
            # Must pass — opponent's turn next
            opponent_player = opponent(perspective_player)
            return minimax_for_player(board, depth, alpha, beta, False, 
                                     perspective_player)
        
        max_eval = -math.inf
        for move in valid_moves:
            child_board = apply_move(board, move, perspective_player)
            # Opponent plays next (minimizing)
            eval_score = minimax_for_player(child_board, depth - 1, alpha, beta,
                                          False, perspective_player)
            max_eval = max(max_eval, eval_score)
            alpha = max(alpha, eval_score)
            if beta <= alpha:
                break  # Beta cutoff
        return max_eval
    else:
        # **Opponent's turn** — they want to minimize perspective_player's score
        opponent_player = opponent(perspective_player)
        valid_moves = get_valid_moves(board, opponent_player)
        
        if not valid_moves:
            # Opponent must pass — back to perspective player
            return minimax_for_player(board, depth, alpha, beta, True,
                                     perspective_player)
        
        min_eval = math.inf
        for move in valid_moves:
            child_board = apply_move(board, move, opponent_player)
            # Back to perspective_player (maximizing)
            eval_score = minimax_for_player(child_board, depth - 1, alpha, beta,
                                          True, perspective_player)
            min_eval = min(min_eval, eval_score)
            beta = min(beta, eval_score)
            if beta <= alpha:
                break  # Alpha cutoff
        return min_eval
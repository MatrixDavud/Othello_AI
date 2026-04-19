"""Minimax with Alpha-Beta pruning for Reversi.

Minimax: Models game as tree. AI (max player) picks highest score move,
opponent (min player) picks lowest score move.

Alpha-Beta Pruning: Eliminates branches that can't affect the final decision.
When alpha >= beta, prune remaining children - they won't change the outcome.
"""

import math
from game.game_wrapper import get_valid_moves, apply_move, is_game_over, opponent

# AI plays as White ('W'), human plays as Black ('B')
AI_PLAYER = 'W'
HUMAN_PLAYER = 'B'

# Corner positions - never change once captured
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
    """Static evaluation of board from AI (White) perspective.
    
    Combines: corner control (weight 25), mobility (weight 5), disc difference (weight 1).
    Positive = good for AI, Negative = good for human.
    """
    
    # Corner control
    ai_corners = sum(1 for c in CORNERS if board.get(c) == AI_PLAYER)
    human_corners = sum(1 for c in CORNERS if board.get(c) == HUMAN_PLAYER)
    corner_score = 25 * (ai_corners - human_corners)
    
    # Danger square penalty
    ai_danger = sum(1 for s in DANGER_SQUARES
                    if board.get(s) == AI_PLAYER
                    and not any(board.get(c) == AI_PLAYER
                                for c in CORNERS if _adjacent_corner(s, c)))
    human_danger = sum(1 for s in DANGER_SQUARES
                       if board.get(s) == HUMAN_PLAYER
                       and not any(board.get(c) == HUMAN_PLAYER
                                   for c in CORNERS if _adjacent_corner(s, c)))
    danger_penalty = 3 * (ai_danger - human_danger)
    
    # Mobility
    ai_moves = len(get_valid_moves(board, AI_PLAYER))
    human_moves = len(get_valid_moves(board, HUMAN_PLAYER))
    mobility_score = 5 * (ai_moves - human_moves)
    
    # Disc difference
    ai_discs = sum(1 for v in board.values() if v == AI_PLAYER)
    human_discs = sum(1 for v in board.values() if v == HUMAN_PLAYER)
    disc_score = 1 * (ai_discs - human_discs)
    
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
    """Minimax search with Alpha-Beta pruning.
    
    Parameters: board (dict), depth (int), alpha (float), beta (float), maximizing_player (bool)
    Returns: minimax score from AI's perspective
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

    # If no moves, pass turn
    if not moves:
        return minimax(board, depth, alpha, beta, not maximizing_player)
    
    if maximizing_player:
        # Maximize score
        best_score = -math.inf
        
        for move in moves:
            child_board = apply_move(board, move, current_player)
            score = minimax(child_board, depth - 1, alpha, beta, False)
            
            best_score = max(best_score, score)
            alpha = max(alpha, best_score)
            
            if alpha >= beta:
                break
        
        return best_score
    
    else:
        # Minimize score
        best_score = math.inf
        
        for move in moves:
            child_board = apply_move(board, move, current_player)
            score = minimax(child_board, depth - 1, alpha, beta, True)
            
            best_score = min(best_score, score)
            beta = min(beta, best_score)
            
            if alpha >= beta:
                break
        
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
    """Find best move for AI player ('W') using Minimax with Alpha-Beta pruning.
    
    Parameters: board (dict), depth (int)
    Returns: (col, row) tuple or None if no legal moves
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
        score = minimax(child_board, depth - 1, alpha, beta, False)
        
        if score > best_score:
            best_score = score
            best_move = move
        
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
        'W' or 'B' - which player to find move for
    depth : int
        Minimax search depth (default: 3)
    
    Returns
    -------
    move : (or 'B' -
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
    """Minimax for any player, evaluates from perspective_player's viewpoint.
    
    Parameters: board (dict), depth (int), alpha, beta, maximizing (bool), perspective_player (str)
    Returns: evaluation score from perspective_player's perspective
    """
    
    # Base cases
    if depth == 0 or is_game_over(board):
        score = evaluate(board)
        if perspective_player == HUMAN_PLAYER:
            score = -score
        return score
    
    if maximizing:
        # perspective_player's turn - maximize
        valid_moves = get_valid_moves(board, perspective_player)
        
        if not valid_moves:
            # Pass turn
            return minimax_for_player(board, depth, alpha, beta, False, 
                                     perspective_player)
        
        max_eval = -math.inf
        for move in valid_moves:
            child_board = apply_move(board, move, perspective_player)
            eval_score = minimax_for_player(child_board, depth - 1, alpha, beta,
                                          False, perspective_player)
            max_eval = max(max_eval, eval_score)
            alpha = max(alpha, eval_score)
            if beta <= alpha:
                break
        
        return max_eval
    
    else:
        # Opponent's turn - minimize
        opponent_player = opponent(perspective_player)
        valid_moves = get_valid_moves(board, opponent_player)
        
        if not valid_moves:
            # Opponent passes
            return minimax_for_player(board, depth, alpha, beta, True, 
                                     perspective_player)
        
        min_eval = math.inf
        for move in valid_moves:
            child_board = apply_move(board, move, opponent_player)
            eval_score = minimax_for_player(child_board, depth - 1, alpha, beta,
                                          True, perspective_player)
            min_eval = min(min_eval, eval_score)
            beta = min(beta, eval_score)
            if beta <= alpha:
                break
        
        return min_eval
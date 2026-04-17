"""
game_wrapper.py
---------------
A thin, functional wrapper around reversi_logic.Reversi.

Purpose: provide a simple, stable interface that the rest of the project
(minimax, GUI, main) can depend on, without caring about the internal
GameState namedtuple or Reversi class details.

All functions operate on plain board dicts  {(col, row): 'B'/'W'}
so that the AI layer never needs to import namedtuples or class internals.

Players are always passed as the string 'B' (Black) or 'W' (White).
"""

import copy
from game.reversi_logic import Reversi

# ---------------------------------------------------------------------------
# Module-level Reversi instance for an 8x8 game.
# All wrapper functions delegate to this shared instance.
# ---------------------------------------------------------------------------
_game = Reversi(height=8, width=8)


def get_initial_board():
    """
    Return a fresh copy of the starting board dict.
    Also returns which player moves first ('B').
    """
    return _game.initial.board.copy(), _game.initial.to_move


def get_valid_moves(board, player):
    """
    Return a list of legal (col, row) moves for `player` on `board`.

    Parameters
    ----------
    board  : dict  {(col, row): 'B' or 'W'}
    player : str   'B' or 'W'

    Returns
    -------
    list of (int, int) tuples, possibly empty if no move is available.
    """
    return _game.get_valid_moves(board, player)


def apply_move(board, move, player):
    """
    Apply `move` for `player` on a copy of `board` and return the new board.
    The original board is NOT modified (pure function).

    Parameters
    ----------
    board  : dict  {(col, row): 'B' or 'W'}
    move   : (int, int)  a legal position, e.g. (3, 4)
    player : str   'B' or 'W'

    Returns
    -------
    new_board : dict  — updated board with the move applied and pieces flipped.
    """
    if(move == None):
        return board.copy()  # No move, return unchanged board

    new_board = board.copy()

    # Place the disc
    new_board[move] = player

    # Flip all captured enemy discs
    for captured in _game.enemy_captured_by_move(new_board, move, player):
        new_board[captured] = player

    return new_board


def is_game_over(board):
    """
    The game is over when NEITHER player has any legal move.
    (If only one player has no moves, that player must pass — the game
    continues until both are stuck.)

    Returns
    -------
    bool
    """
    return (len(get_valid_moves(board, 'B')) == 0 and
            len(get_valid_moves(board, 'W')) == 0)


def get_winner(board):
    """
    Determine the winner of a finished game.

    Returns
    -------
    'B'  if Black has more discs
    'W'  if White has more discs
    None if it is a draw
    """
    b = sum(v == 'B' for v in board.values())
    w = sum(v == 'W' for v in board.values())
    if b > w:
        return 'B'
    elif w > b:
        return 'W'
    return None


def opponent(player):
    """Return the opposing player string."""
    return 'W' if player == 'B' else 'B'
"""
reversi_logic.py
----------------
Pure game mechanics for Reversi (Othello).
Contains ONLY board representation and game rules.
No AI, no evaluation functions, no heuristics.

Board is stored as a dict: {(col, row): 'B' or 'W'}
Players are represented as 'B' (Black) and 'W' (White).
Coordinates are 1-indexed: (1,1) is top-left, (8,8) is bottom-right.
"""

from collections import namedtuple

# A GameState bundles together all information about the current position.
# - to_move : 'B' or 'W' — whose turn it is
# - utility : numeric score (used by the GUI for win/loss detection)
# - board   : dict mapping (col, row) -> 'B' or 'W'
# - moves   : list of legal (col, row) tuples for the player to_move
GameState = namedtuple('GameState', 'to_move, utility, board, moves')


class Reversi:
    """
    Encapsulates all Reversi game rules for an 8x8 board.
    Responsible for:
      - Initialising the starting position
      - Determining legal moves
      - Applying a move (including flipping captured pieces)
      - Detecting game-over conditions
    """

    def __init__(self, height=8, width=8):
        self.height = height
        self.width = width

        # Standard starting position: 4 pieces in the centre
        init_white_pos = [(4, 4), (5, 5)]
        init_black_pos = [(4, 5), (5, 4)]
        board = {**dict.fromkeys(init_white_pos, 'W'),
                 **dict.fromkeys(init_black_pos, 'B')}

        # Black always moves first
        self.initial = GameState(
            to_move='B',
            utility=0,
            board=board,
            moves=self.get_valid_moves(board, 'B')
        )

    # ------------------------------------------------------------------
    # Core flip logic
    # ------------------------------------------------------------------

    @staticmethod
    def capture_enemy_in_dir(board, move, player, delta_x_y):
        """
        Walk in one axis-aligned or diagonal direction from `move`.
        Returns the list of enemy pieces that would be flipped if `player`
        plays at `move`, looking in both the positive and negative direction
        along the given axis (delta_x, delta_y).

        A piece is only flipped when there is a friendly piece at the far end
        of a continuous run of enemy pieces.
        """
        enemy = 'W' if player == 'B' else 'B'
        (dx, dy) = delta_x_y
        x, y = move

        # Forward direction
        x, y = x + dx, y + dy
        captured_fwd = []
        while board.get((x, y)) == enemy:
            captured_fwd.append((x, y))
            x, y = x + dx, y + dy
        if board.get((x, y)) != player:
            captured_fwd = []   # No friendly piece to anchor the flip

        # Backward direction
        x, y = move
        x, y = x - dx, y - dy
        captured_bwd = []
        while board.get((x, y)) == enemy:
            captured_bwd.append((x, y))
            x, y = x - dx, y - dy
        if board.get((x, y)) != player:
            captured_bwd = []

        return captured_fwd + captured_bwd

    def enemy_captured_by_move(self, board, move, player):
        """
        Returns the full list of enemy pieces that would be captured
        (flipped) if `player` places a disc at `move`.
        Checks all 4 axes: horizontal, vertical, and both diagonals.
        """
        return (self.capture_enemy_in_dir(board, move, player, (0, 1))   # vertical
              + self.capture_enemy_in_dir(board, move, player, (1, 0))   # horizontal
              + self.capture_enemy_in_dir(board, move, player, (1, -1))  # diagonal ↗
              + self.capture_enemy_in_dir(board, move, player, (1, 1)))  # diagonal ↘

    # ------------------------------------------------------------------
    # Legal moves
    # ------------------------------------------------------------------

    def get_valid_moves(self, board, player):
        """
        Returns a list of all legal (col, row) positions where `player`
        can place a disc, given the current `board`.
        A move is legal if the square is empty AND it captures at least
        one enemy piece.
        """
        return [
            (x, y)
            for x in range(1, self.width + 1)
            for y in range(1, self.height + 1)
            if (x, y) not in board and self.enemy_captured_by_move(board, (x, y), player)
        ]

    # ------------------------------------------------------------------
    # State transitions
    # ------------------------------------------------------------------

    def result(self, state, move):
        """
        Apply `move` for the current player and return the resulting GameState.
        Flips all captured enemy pieces and generates the next player's legal moves.
        If `move` is not in state.moves, the state is returned unchanged.
        """
        if move not in state.moves:
            return state  # Guard: ignore illegal moves

        opponent = 'W' if state.to_move == 'B' else 'B'
        board = state.board.copy()

        # Place the new disc
        board[move] = state.to_move

        # Flip all captured enemy discs
        for captured in self.enemy_captured_by_move(board, move, state.to_move):
            board[captured] = state.to_move

        # Compute the opponent's legal moves for the new position
        next_moves = self.get_valid_moves(board, opponent)

        # Utility: +100 if current player has won (opponent has no moves),
        #          -100 if current player loses, 0 otherwise.
        # This is used only by the GUI for win/loss pop-ups.
        if len(next_moves) == 0:
            b_count = sum(v == 'B' for v in board.values())
            w_count = sum(v == 'W' for v in board.values())
            if b_count > w_count:
                utility = +100
            elif w_count > b_count:
                utility = -100
            else:
                utility = 0
        else:
            utility = 0

        return GameState(to_move=opponent, utility=utility,
                         board=board, moves=next_moves)

    # ------------------------------------------------------------------
    # Terminal / utility helpers
    # ------------------------------------------------------------------

    def actions(self, state):
        """Return legal moves for the current player (used by GUI)."""
        return state.moves

    def terminal_test(self, state):
        """The game ends when the current player has no legal moves."""
        return len(state.moves) == 0

    def utility(self, state, player):
        """Return the utility of a terminal state from `player`'s perspective."""
        return state.utility if player == 'B' else -state.utility

    def to_move(self, state):
        return state.to_move

    # ------------------------------------------------------------------
    # Display helper (text board dump)
    # ------------------------------------------------------------------

    def display(self, state):
        board = state.board
        for y in range(0, self.height + 1):
            for x in range(0, self.width + 1):
                if x == 0 and y == 0:
                    print(' ', end=' ')
                elif y == 0:
                    print(x, end=' ')
                elif x == 0:
                    print(y, end=' ')
                else:
                    if (x, y) in state.moves:
                        print(board.get((x, y), '_'), end=' ')
                    else:
                        print(board.get((x, y), '.'), end=' ')
            print()
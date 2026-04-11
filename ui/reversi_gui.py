"""
reversi_gui.py
--------------
Tkinter GUI for Reversi.
Human plays as Black ('B'), AI plays as White ('W').

Includes a live info panel that shows:
  - Current heuristic evaluation score
  - Corner control for each player
  - Mobility (available moves) for each player
  - Disc counts
  - Whose turn it is
"""

from tkinter import *
from tkinter import messagebox
import game.reversi_logic as logic
from ai.minimax import get_best_move, AI_PLAYER, evaluate
from game.game_wrapper import get_valid_moves


class Board:
    def __init__(self, master, reversi):
        self.master = master
        self.game   = reversi
        self.state  = reversi.initial

        # ── Main container: board (left) and info panel (right) ──
        container = Frame(master)
        container.pack(padx=10, pady=10)

        # ── Left: game grid ──
        board_frame = Frame(container)
        board_frame.grid(row=0, column=0, padx=(0, 20))

        self.buttons = {}
        for row in range(0, self.game.height + 1):
            for col in range(0, self.game.width + 1):
                if col > 0 and row > 0:
                    if (col, row) in self.state.board:
                        color = 'black' if self.state.board[(col, row)] == 'B' else 'white'
                        piece = Button(board_frame, bg=color, state=DISABLED)
                    elif (col, row) in self.state.moves:
                        piece = Button(board_frame, bg="lawn green", state=NORMAL)
                    else:
                        piece = Button(board_frame, bg="green", state=DISABLED)

                    self.buttons[(col, row)] = piece
                    piece.bind("<Button-1>",
                               lambda event, m=(col, row): self.click(m))
                elif col == 0 and row > 0:
                    piece = Label(board_frame, text=str(row), width=2)
                elif row == 0 and col > 0:
                    piece = Label(board_frame, text=chr(col + 96), width=2)
                else:
                    piece = Label(board_frame, text=' ', width=2)

                piece.grid(row=row, column=col, ipadx=14, ipady=14)

        # ── Right: live info panel ──
        info_frame = Frame(container, relief=RIDGE, borderwidth=2, padx=12, pady=12)
        info_frame.grid(row=0, column=1, sticky=N)

        Label(info_frame, text="AI INFO PANEL",
              font=("Courier", 11, "bold"), fg="navy").pack(anchor=W, pady=(0, 8))

        # Turn indicator
        self.turn_var = StringVar(value="Your turn (Black)")
        Label(info_frame, text="Turn:", font=("Courier", 10, "bold")).pack(anchor=W)
        Label(info_frame, textvariable=self.turn_var,
              font=("Courier", 10), fg="dark green").pack(anchor=W, pady=(0, 10))

        # Disc counts
        Label(info_frame, text="Disc Count:",
              font=("Courier", 10, "bold")).pack(anchor=W)
        self.disc_var = StringVar()
        Label(info_frame, textvariable=self.disc_var,
              font=("Courier", 10)).pack(anchor=W, pady=(0, 10))

        # Heuristic score
        Label(info_frame, text="Heuristic Score:",
              font=("Courier", 10, "bold")).pack(anchor=W)
        Label(info_frame, text="(+ favours AI/White)",
              font=("Courier", 8), fg="grey").pack(anchor=W)
        self.score_var = StringVar()
        self.score_label = Label(info_frame, textvariable=self.score_var,
                                  font=("Courier", 16, "bold"), fg="navy")
        self.score_label.pack(anchor=W, pady=(0, 10))

        # Corner control
        Label(info_frame, text="Corners Held:",
              font=("Courier", 10, "bold")).pack(anchor=W)
        self.corners_var = StringVar()
        Label(info_frame, textvariable=self.corners_var,
              font=("Courier", 10)).pack(anchor=W, pady=(0, 10))

        # Mobility
        Label(info_frame, text="Legal Moves:",
              font=("Courier", 10, "bold")).pack(anchor=W)
        self.mobility_var = StringVar()
        Label(info_frame, textvariable=self.mobility_var,
              font=("Courier", 10)).pack(anchor=W, pady=(0, 10))

        # Static info at the bottom
        Label(info_frame, text="-" * 22,
              font=("Courier", 8), fg="grey").pack(anchor=W, pady=4)
        Label(info_frame, text="AI Search Depth: 5",
              font=("Courier", 9), fg="grey").pack(anchor=W)
        Label(info_frame, text="Algorithm: Minimax",
              font=("Courier", 9), fg="grey").pack(anchor=W)
        Label(info_frame, text="Pruning:  Alpha-Beta",
              font=("Courier", 9), fg="grey").pack(anchor=W)

        # Populate initial values
        self.update_info_panel()

    # ------------------------------------------------------------------

    def click(self, move):
        """Handle a human move click."""
        if str(self.buttons[move]['state']) == 'disabled':
            return

        # Human moves
        self.state = self.game.result(self.state, move)
        self.update_board()
        self.update_info_panel()

        if self.game.terminal_test(self.state):
            self._show_result()
            return

        # AI moves
        ai_move = get_best_move(self.state.board, depth=5)
        if ai_move is None:
            return

        self.state = self.game.result(self.state, ai_move)
        self.update_board()
        self.update_info_panel()

        # Highlight AI's last move in light blue
        self.buttons[ai_move].configure(bg="light cyan")
        self.master.update()

        if self.game.terminal_test(self.state):
            self._show_result()

    # ------------------------------------------------------------------

    def update_board(self):
        """Redraw all squares to reflect self.state."""
        for row in range(1, self.game.height + 1):
            for col in range(1, self.game.width + 1):
                pos = (col, row)
                if pos in self.state.board:
                    color = 'black' if self.state.board[pos] == 'B' else 'white'
                    self.buttons[pos].configure(bg=color, state=DISABLED)
                elif pos in self.state.moves:
                    if self.state.to_move == 'B':
                        self.buttons[pos].configure(bg="lawn green", state=NORMAL)
                    else:
                        self.buttons[pos].configure(bg="green", state=DISABLED)
                else:
                    self.buttons[pos].configure(bg="green", state=DISABLED)
        self.master.update()

    def update_info_panel(self):
        """Recalculate and refresh all info panel labels after every move."""
        board = self.state.board

        # Disc counts
        b_count = sum(v == 'B' for v in board.values())
        w_count = sum(v == 'W' for v in board.values())
        self.disc_var.set(f"Black: {b_count:<5} White: {w_count}")

        # Heuristic score from evaluate()
        score = evaluate(board)
        self.score_var.set(f"{score:+.2f}")
        # Red = AI is winning, green = human is winning, navy = roughly even
        if score > 5:
            self.score_label.configure(fg="red")
        elif score < -5:
            self.score_label.configure(fg="dark green")
        else:
            self.score_label.configure(fg="navy")

        # Corner control
        corners = {(1, 1), (1, 8), (8, 1), (8, 8)}
        b_corners = sum(1 for c in corners if board.get(c) == 'B')
        w_corners = sum(1 for c in corners if board.get(c) == 'W')
        self.corners_var.set(f"Black: {b_corners:<5} White: {w_corners}")

        # Mobility (number of legal moves each player has)
        b_moves = len(get_valid_moves(board, 'B'))
        w_moves = len(get_valid_moves(board, 'W'))
        self.mobility_var.set(f"Black: {b_moves:<5} White: {w_moves}")

        # Turn indicator
        if self.state.to_move == 'B':
            self.turn_var.set("Your turn  (Black)")
        else:
            self.turn_var.set("AI thinking (White)")

    def _show_result(self):
        """Pop-up declaring the winner."""
        b_count = sum(v == 'B' for v in self.state.board.values())
        w_count = sum(v == 'W' for v in self.state.board.values())
        if b_count > w_count:
            msg = f"You Win!  (Black {b_count} - White {w_count})"
        elif w_count > b_count:
            msg = f"AI Wins!  (White {w_count} - Black {b_count})"
        else:
            msg = f"It's a Draw!  ({b_count} - {w_count})"
        messagebox.showinfo("Game Over", msg)


# ------------------------------------------------------------------
# Entry point
# ------------------------------------------------------------------

if __name__ == "__main__":
    root = Tk()
    root.title("Reversi — Minimax + Alpha-Beta AI")

    def on_closing():
        if messagebox.askokcancel("Quit", "Do you want to quit?"):
            root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_closing)

    game  = logic.Reversi()
    board = Board(root, game)
    root.mainloop()
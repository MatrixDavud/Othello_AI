#!/usr/bin/env python3
"""
debug_game_generation.py
------------------------
Debug why games are ending too early.
"""

import sys
sys.path.insert(0, '.')

from game.game_wrapper import (
    get_initial_board, get_valid_moves, apply_move,
    is_game_over, opponent
)
from ai.minimax import get_best_move_for_player, evaluate

def debug_single_game(depth=3):
    """Play one game and show detailed logs."""
    board, current_player = get_initial_board()
    move_count = 0
    position_count = 0
    
    print("=" * 70)
    print("DEBUGGING SINGLE GAME (WITH FIX)")
    print("=" * 70)
    print(f"Initial player: {current_player}")
    print()
    
    while not is_game_over(board) and move_count < 100:  # Safety limit
        move_count += 1
        position_count += 1
        
        # Show board state
        valid_moves = get_valid_moves(board, current_player)
        print(f"Move {move_count} - Player {current_player}")
        print(f"  Valid moves: {valid_moves}")
        print(f"  Number of valid moves: {len(valid_moves)}")
        
        if not valid_moves:
            print(f"  ✗ No valid moves! Passing...")
            current_player = opponent(current_player)
            
            # Check opponent
            opponent_moves = get_valid_moves(board, current_player)
            print(f"  Opponent valid moves: {len(opponent_moves)}")
            
            if not opponent_moves:
                print(f"  ✗ Opponent also has no moves. GAME OVER.")
                break
            else:
                print(f"  ✓ Opponent can move. Continuing...")
        else:
            # Get best move using new player-agnostic function
            best_move = get_best_move_for_player(board, current_player, depth=depth)
            print(f"  Best move selected: {best_move}")
            
            if best_move is None:
                print(f"  ERROR: get_best_move_for_player returned None but valid moves exist!")
                print(f"  This is still a BUG!")
                break
            
            # Apply move
            board = apply_move(board, best_move, current_player)
            print(f"  ✓ Move applied")
            
            # Switch player
            current_player = opponent(current_player)
        
        print()
    
    print("=" * 70)
    print(f"GAME ENDED")
    print(f"  Total moves: {move_count}")
    print(f"  Total positions recorded: {position_count}")
    print(f"  Expected: ~29 moves (58 / 2 players)")
    print(f"  Ratio: {position_count / 29 * 100:.1f}% of expected")
    print("=" * 70)

if __name__ == '__main__':
    debug_single_game(depth=3)

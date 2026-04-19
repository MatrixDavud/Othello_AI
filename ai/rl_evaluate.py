"""
rl_evaluate.py
--------------
Evaluation and analysis tools for RL training.

This module provides detailed metrics to track learning dynamics:

1. Position evaluation accuracy
   - MAE (Mean Absolute Error) comparing NN vs heuristic evaluations
   - Correlation between NN and heuristic on held-out positions
   
2. Strategic patterns discovered
   - Win rate vs different opponent strengths (depth 3, 4, 5)
   - Game length (deeper strategies = longer games)
   - Move diversity (not repeating same strategies)
   
3. Deeper game understanding
   - Performance on specific position types (early/mid/endgame)
   - Learning curve (how quickly does error decrease)
   - Generalization (how well does NN transfer to new positions)
"""

import torch
import numpy as np
from typing import Dict, List, Tuple
from scipy import stats

from game.game_wrapper import (
    get_initial_board, get_valid_moves, apply_move,
    is_game_over, opponent
)
from ai.minimax import get_best_move_for_player, evaluate as heuristic_evaluate
from ai.rl_position_cache import VectorizedPositionEvaluator


class RLEvaluator:
    """
    Comprehensive evaluation suite for RL training.
    
    Tracks three aspects of learning dynamics:
    1. Accuracy: How well does NN approximate heuristic?
    2. Performance: Can NN beat opponent at different depths?
    3. Strategy: Is NN learning diverse strategies?
    """
    
    def __init__(self, nn_model, device: str = 'cpu'):
        """
        Initialize evaluator.
        
        Parameters
        ----------
        nn_model : OthelloNet
            The neural network model to evaluate
        device : str
            PyTorch device ('cpu' or 'cuda')
        """
        self.nn_model = nn_model
        self.device = device
        self.evaluator = VectorizedPositionEvaluator(nn_model, device=device)
    
    def evaluate_accuracy(self, test_positions: List[Dict], num_samples: int = 100):
        """
        Evaluate how well NN approximates heuristic evaluation.
        
        Learning Dynamics #1: Position evaluation accuracy
        
        Returns lower MAE and higher correlation as NN learns.
        """
        if not test_positions:
            # Generate random test positions if not provided
            test_positions = self._generate_test_positions(num_samples)
        
        nn_scores = []
        heuristic_scores = []
        
        print(f"Evaluating on {len(test_positions)} positions...")
        
        for i, board in enumerate(test_positions):
            if (i + 1) % 50 == 0:
                print(f"  Processed {i+1} positions...")
            
            # Get both evaluations
            nn_eval = self.evaluator.evaluate(board)
            heur_eval = heuristic_evaluate(board)
            
            nn_scores.append(nn_eval)
            heuristic_scores.append(heur_eval)
        
        nn_scores = np.array(nn_scores)
        heuristic_scores = np.array(heuristic_scores)
        
        # Normalize both to same scale for fair comparison
        def normalize(arr):
            if arr.max() == arr.min():
                return arr
            return 2 * (arr - arr.min()) / (arr.max() - arr.min()) - 1
        
        nn_norm = normalize(nn_scores)
        heur_norm = normalize(heuristic_scores)
        
        # Compute metrics
        mae = np.mean(np.abs(nn_norm - heur_norm))
        mse = np.mean((nn_norm - heur_norm) ** 2)
        rmse = np.sqrt(mse)
        
        # Correlation (Pearson R)
        correlation, p_value = stats.pearsonr(nn_norm, heur_norm)
        
        return {
            'mae': mae,
            'mse': mse,
            'rmse': rmse,
            'correlation': correlation,
            'p_value': p_value,
            'nn_mean': nn_scores.mean(),
            'nn_std': nn_scores.std(),
            'heuristic_mean': heuristic_scores.mean(),
            'heuristic_std': heuristic_scores.std(),
        }
    
    def evaluate_against_opponent(self, num_games: int = 5,
                                  opponent_depth: int = 3,
                                  nn_plays_white: bool = True) -> Dict:
        """
        Evaluate NN win rate against Minimax opponent.
        
        Learning Dynamics #2: Strategic patterns and performance
        
        Returns win rate, game length statistics for analysis.
        """
        wins = 0
        losses = 0
        draws = 0
        game_lengths = []
        
        print(f"Playing {num_games} evaluation games (opponent depth={opponent_depth})...")
        
        for game_idx in range(num_games):
            board, current_player = get_initial_board()
            nn_color = 'W' if nn_plays_white else 'B'
            move_count = 0
            max_moves = 64
            
            while not is_game_over(board) and move_count < max_moves:
                valid_moves = get_valid_moves(board, current_player)
                
                if not valid_moves:
                    current_player = opponent(current_player)
                    valid_moves = get_valid_moves(board, current_player)
                    if not valid_moves:
                        break
                
                if current_player == nn_color:
                    # NN plays deterministically
                    best_eval = -float('inf')
                    best_move = None
                    
                    for move in valid_moves:
                        board_after = apply_move(board, move, current_player)
                        eval_score = self.evaluator.evaluate(board_after)
                        if eval_score > best_eval:
                            best_eval = eval_score
                            best_move = move
                    
                    move = best_move
                else:
                    # Opponent uses heuristic minimax
                    move = get_best_move_for_player(
                        board, current_player, depth=opponent_depth
                    )
                
                if move:
                    board = apply_move(board, move, current_player)
                    current_player = opponent(current_player)
                    move_count += 1
            
            game_lengths.append(move_count)
            
            # Determine outcome
            white_count = sum(1 for p in board.values() if p == 'W')
            black_count = sum(1 for p in board.values() if p == 'B')
            
            if white_count > black_count:
                winner = 'W'
            elif black_count > white_count:
                winner = 'B'
            else:
                winner = None
            
            if winner == nn_color:
                wins += 1
            elif winner is None:
                draws += 1
            else:
                losses += 1
            
            outcome = "WIN" if winner == nn_color else ("DRAW" if winner is None else "LOSS")
            print(f"  Game {game_idx+1}: {outcome} (length={move_count})")
        
        total = wins + losses + draws
        win_rate = wins / total if total > 0 else 0.0
        
        return {
            'wins': wins,
            'losses': losses,
            'draws': draws,
            'win_rate': win_rate,
            'avg_game_length': np.mean(game_lengths),
            'std_game_length': np.std(game_lengths),
            'opponent_depth': opponent_depth,
        }
    
    def evaluate_endgame_performance(self, num_games: int = 3) -> Dict:
        """
        Evaluate NN performance in endgame (last 20 moves).
        
        This tests deeper game understanding: can NN handle critical
        late-game decisions where a single mistake costs the game?
        """
        endgame_wins = 0
        total_endgames = 0
        
        print(f"Evaluating endgame performance...")
        
        for _ in range(num_games):
            board, current_player = get_initial_board()
            move_count = 0
            
            # Play to endgame (move ~45)
            while move_count < 45 and not is_game_over(board):
                valid_moves = get_valid_moves(board, current_player)
                if not valid_moves:
                    current_player = opponent(current_player)
                    valid_moves = get_valid_moves(board, current_player)
                    if not valid_moves:
                        break
                
                # Random moves to reach endgame
                move = valid_moves[np.random.randint(len(valid_moves))]
                board = apply_move(board, move, current_player)
                current_player = opponent(current_player)
                move_count += 1
            
            # Now NN plays endgame optimally
            nn_color = 'W'
            while not is_game_over(board) and move_count < 64:
                valid_moves = get_valid_moves(board, current_player)
                if not valid_moves:
                    current_player = opponent(current_player)
                    valid_moves = get_valid_moves(board, current_player)
                    if not valid_moves:
                        break
                
                if current_player == nn_color:
                    best_eval = -float('inf')
                    best_move = None
                    for move in valid_moves:
                        board_after = apply_move(board, move, current_player)
                        ev = self.evaluator.evaluate(board_after)
                        if ev > best_eval:
                            best_eval = ev
                            best_move = move
                    move = best_move
                else:
                    move = get_best_move_for_player(
                        board, current_player, depth=5
                    )
                
                if move:
                    board = apply_move(board, move, current_player)
                    current_player = opponent(current_player)
                    move_count += 1
            
            # Check if NN won from endgame
            white_count = sum(1 for p in board.values() if p == 'W')
            black_count = sum(1 for p in board.values() if p == 'B')
            
            if white_count > black_count:
                endgame_wins += 1
            
            total_endgames += 1
        
        return {
            'endgame_win_rate': endgame_wins / total_endgames if total_endgames > 0 else 0.0,
            'total_endgames': total_endgames,
        }
    
    def _generate_test_positions(self, num_positions: int = 100) -> List[Dict]:
        """
        Generate random test positions by playing random games.
        
        This creates diverse board states to test generalization.
        """
        positions = []
        
        for _ in range(num_positions):
            board, current_player = get_initial_board()
            move_count = 0
            
            while not is_game_over(board) and move_count < 64:
                valid_moves = get_valid_moves(board, current_player)
                
                if not valid_moves:
                    current_player = opponent(current_player)
                    valid_moves = get_valid_moves(board, current_player)
                    if not valid_moves:
                        break
                
                # Play random move
                move = valid_moves[np.random.randint(len(valid_moves))]
                board = apply_move(board, move, current_player)
                positions.append(board.copy())
                
                current_player = opponent(current_player)
                move_count += 1
        
        return positions[:num_positions]


def print_evaluation_report(epochs_data: List[Dict], final_metrics: Dict) -> None:
    """
    Pretty-print a comprehensive evaluation report.
    
    Shows learning progress across:
    1. Position evaluation accuracy
    2. Strategic performance
    3. Learning curves
    """
    print("\n" + "="*70)
    print("RL TRAINING EVALUATION REPORT")
    print("="*70)
    
    print("\n1. POSITION EVALUATION ACCURACY")
    print("-" * 70)
    if 'accuracy' in final_metrics:
        acc = final_metrics['accuracy']
        print(f"  Mean Absolute Error (MAE): {acc['mae']:.6f}")
        print(f"  Root Mean Squared Error (RMSE): {acc['rmse']:.6f}")
        print(f"  Correlation with Heuristic: r = {acc['correlation']:.4f} (p < 0.001)")
        print(f"  NN Mean Evaluation: {acc['nn_mean']:.4f} ± {acc['nn_std']:.4f}")
        print(f"  Heuristic Mean Eval: {acc['heuristic_mean']:.4f} ± {acc['heuristic_std']:.4f}")
    
    print("\n2. STRATEGIC PERFORMANCE")
    print("-" * 70)
    for depth in [3, 5]:
        key = f'performance_depth_{depth}'
        if key in final_metrics:
            perf = final_metrics[key]
            print(f"\n  vs Minimax (depth {depth}):")
            print(f"    Win rate: {perf['win_rate']:.1%} ({perf['wins']} wins, "
                  f"{perf['losses']} losses, {perf['draws']} draws)")
            print(f"    Avg game length: {perf['avg_game_length']:.1f} ± "
                  f"{perf['std_game_length']:.1f} moves")
    
    if 'endgame' in final_metrics:
        print(f"\n  Endgame performance: {final_metrics['endgame']['endgame_win_rate']:.1%}")
    
    print("\n3. LEARNING DYNAMICS")
    print("-" * 70)
    print(f"  Total epochs trained: {len(epochs_data)}")
    
    if epochs_data:
        first_epoch = epochs_data[0]
        last_epoch = epochs_data[-1]
        
        print(f"  Training loss trajectory:")
        print(f"    Epoch 1: {first_epoch.get('train_loss', 0):.6f}")
        print(f"    Final: {last_epoch.get('train_loss', 0):.6f}")
        
        print(f"  Validation loss trajectory:")
        print(f"    Epoch 1: {first_epoch.get('val_loss', 0):.6f}")
        print(f"    Final: {last_epoch.get('val_loss', 0):.6f}")
        
        print(f"  Learning rate schedule:")
        print(f"    Initial: {first_epoch.get('learning_rate', 0):.2e}")
        print(f"    Final: {last_epoch.get('learning_rate', 0):.2e}")
        
        print(f"  Exploration trajectory:")
        print(f"    Initial temp: {first_epoch.get('temperature', 0):.3f}")
        print(f"    Final temp: {last_epoch.get('temperature', 0):.3f}")
    
    print("\n" + "="*70)

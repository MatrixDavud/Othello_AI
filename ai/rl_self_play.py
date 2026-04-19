"""Self-play game generation for reinforcement learning.

RL agent learns by playing against stronger opponent (heuristic Minimax depth-5).
Uses exploration temperature to discover novel strategies and position caching
for efficiency.
"""

import torch
import numpy as np
from typing import List, Tuple, Dict
from dataclasses import dataclass

from game.game_wrapper import (
    get_initial_board, get_valid_moves, apply_move,
    is_game_over, opponent
)
from ai.minimax import get_best_move_for_player, evaluate as heuristic_evaluate
from ai.nn_utils import board_to_tensor
from ai.rl_config import RLConfig
from ai.rl_position_cache import VectorizedPositionEvaluator


@dataclass
class GameRecord:
    """Single record of a board position during self-play."""
    
    board: Dict
    player: str
    nn_evaluation: float
    move_made: Tuple[int, int]
    is_winning_move: bool = False
    
    def __repr__(self) -> str:
        return (f"GameRecord(player={self.player}, "
                f"eval={self.nn_evaluation:.3f}, winning={self.is_winning_move})")


@dataclass
class GameResult:
    """Result of a complete self-play game."""
    
    records: List[GameRecord]
    winner: str  # 'W' or 'B'
    nn_player: str  # Which color the NN played
    num_moves: int
    temperature: float
    
    def __repr__(self) -> str:
        winner_or_draw = self.winner if self.winner else "Draw"
        nn_result = "WIN" if (self.winner == self.nn_player) else "LOSS"
        return (f"GameResult(moves={self.num_moves}, "
                f"winner={winner_or_draw}, nn={nn_result}, temp={self.temperature:.3f})")


class SelfPlayGenerator:
    """
    Generate self-play games where the NN plays against Minimax opponent.
    
    Game Dynamics:
      • NN (with exploration temperature) plays one color
      • Minimax (depth 5) plays the other color
      • Each position visited is recorded with the NN's evaluation
      • Game ends when board is full or no moves available
    
    Exploration:
      • Deterministic mode (τ → 0): Always pick best move
      • Exploration mode (τ > 0): Sample moves according to evaluation scores
      
      Temperature scaling:
        p(move_i) ∝ exp(evaluation_i / τ)
        
      Where evaluation_i is the NN's score for move i.
      - Low τ: Peak sharply on best move (exploitation)
      - High τ: Spread uniformly across moves (exploration)
    """
    
    def __init__(
        self,
        nn_model,
        config: RLConfig,
        nn_plays_white: bool = True
    ):
        """
        Initialize self-play generator.
        
        Parameters
        ----------
        nn_model : OthelloNet
            Neural network evaluation function
        config : RLConfig
            RL configuration with temperature, opponent depth, etc.
        nn_plays_white : bool
            If True, NN plays White. If False, NN plays Black.
        """
        self.nn_model = nn_model
        self.config = config
        self.nn_plays_white = nn_plays_white
        self.nn_color = 'W' if nn_plays_white else 'B'
        self.opponent_color = opponent(self.nn_color)
        
        # Initialize position evaluator with caching
        self.evaluator = VectorizedPositionEvaluator(
            model=nn_model,
            cache_size=config.position_cache_size,
            device=config.device
        )
    
    def play_game(self, temperature: float = None) -> GameResult:
        """
        Play a single game: NN vs Minimax.
        
        Parameters
        ----------
        temperature : float, optional
            Exploration temperature for this game. If None, use config default.
        
        Returns
        -------
        GameResult
            Complete game record with positions and metadata.
        """
        if temperature is None:
            temperature = self.config.exploration_temperature
        
        board, current_player = get_initial_board()
        records = []
        move_count = 0
        
        # First few moves might not have legal moves for one player
        max_moves = 64  # Maximum possible moves in an 8×8 Othello game
        
        while not is_game_over(board) and move_count < max_moves:
            valid_moves = get_valid_moves(board, current_player)
            
            if not valid_moves:
                # Current player passes; try opponent
                current_player = opponent(current_player)
                valid_moves = get_valid_moves(board, current_player)
                
                if not valid_moves:
                    # Both players stuck - game over
                    break
            
            # Determine move: NN or Minimax
            if current_player == self.nn_color:
                move, nn_evaluation = self._nn_move(
                    board, current_player, valid_moves, temperature
                )
                record = GameRecord(
                    board=board.copy(),
                    player=current_player,
                    nn_evaluation=nn_evaluation,
                    move_made=move,
                    is_winning_move=False  # Will be set after game ends
                )
                records.append(record)
            else:
                # Opponent (Minimax) moves
                move = get_best_move_for_player(
                    board, current_player, depth=self.config.opponent_depth
                )
            
            if move is not None:
                board = apply_move(board, move, current_player)
                current_player = opponent(current_player)
                move_count += 1
        
        # Determine winner
        white_count = sum(1 for p in board.values() if p == 'W')
        black_count = sum(1 for p in board.values() if p == 'B')
        
        if white_count > black_count:
            winner = 'W'
        elif black_count > white_count:
            winner = 'B'
        else:
            winner = None  # Draw
        
        # Mark whether each NN move was a winning move
        nn_won = (winner == self.nn_color)
        for record in records:
            record.is_winning_move = nn_won
        
        return GameResult(
            records=records,
            winner=winner,
            nn_player=self.nn_color,
            num_moves=move_count,
            temperature=temperature
        )
    
    def _nn_move(
        self,
        board: Dict,
        player: str,
        valid_moves: List[Tuple[int, int]],
        temperature: float
    ) -> Tuple[Tuple[int, int], float]:
        """
        Select a move for the NN using exploration temperature.
        
        Process:
        1. Evaluate each valid move using the NN
        2. Scale evaluations by temperature
        3. Sample a move according to the probability distribution
        
        Parameters
        ----------
        board : dict
            Current board state
        player : str
            Player to move ('W' or 'B')
        valid_moves : list of tuple
            Valid moves available to the player
        temperature : float
            Exploration temperature (τ > 0)
        
        Returns
        -------
        tuple
            (selected_move, nn_evaluation_of_resulting_position)
        """
        if not valid_moves:
            return None, 0.0
        
        # Evaluate each move's resulting position
        evaluations = []
        for move in valid_moves:
            board_after = apply_move(board, move, player)
            score = self.evaluator.evaluate(board_after)
            evaluations.append(score)
        
        evaluations = np.array(evaluations, dtype=np.float32)
        
        # Temperature-scaled softmax for move selection
        if temperature > 0:
            # Prevent overflow in exp()
            scaled = evaluations / temperature
            scaled = scaled - scaled.max()  # Numerical stability
            
            # Softmax: convert evaluations to probabilities
            exp_scaled = np.exp(scaled)
            probs = exp_scaled / exp_scaled.sum()
            
            # Sample move according to probability distribution
            selected_idx = np.random.choice(len(valid_moves), p=probs)
        else:
            # Deterministic: choose best move
            selected_idx = np.argmax(evaluations)
        
        selected_move = valid_moves[selected_idx]
        selected_evaluation = float(evaluations[selected_idx])
        
        return selected_move, selected_evaluation
    
    def play_games(self, num_games: int, temperature: float = None) -> List[GameResult]:
        """
        Play multiple self-play games.
        
        Parameters
        ----------
        num_games : int
            Number of games to play
        temperature : float, optional
            Exploration temperature. If None, use config default.
        
        Returns
        -------
        list of GameResult
            Records of all games played
        """
        results = []
        for i in range(num_games):
            result = self.play_game(temperature=temperature)
            results.append(result)
            
            # Print progress
            nn_result = "WIN" if result.winner == result.nn_player else "LOSS"
            print(f"  Game {i+1}/{num_games}: {result.num_moves} moves, "
                  f"NN {nn_result}, temp={temperature:.3f}")
        
        return results
    
    def collect_game_data(
        self, num_games: int, temperature: float = None
    ) -> Tuple[List[Dict], List[float], List[Dict]]:
        """
        Play games and collect training data.
        
        Returns
        -------
        tuple of (boards, scores, metadata)
            boards : list of board dicts
            scores : list of corresponding evaluation scores
            metadata : list of dicts with game context (player, move_type, etc.)
        """
        games = self.play_games(num_games, temperature=temperature)
        
        boards = []
        scores = []
        metadata = []
        
        for game in games:
            for record in game.records:
                boards.append(record.board.copy())
                scores.append(record.nn_evaluation)
                metadata.append({
                    'player': record.player,
                    'winning_position': record.is_winning_move,
                    'game_length': game.num_moves,
                    'temperature': game.temperature,
                    'nn_won': game.winner == game.nn_player
                })
        
        print(f"\nCollected {len(boards)} board positions from {num_games} games")
        cache_stats = self.evaluator.cache_stats()
        print(f"Cache stats: {cache_stats['hits']} hits, "
              f"{cache_stats['misses']} misses, "
              f"hit_rate={cache_stats['hit_rate']:.2%}")
        
        return boards, scores, metadata
    
    def clear_cache(self) -> None:
        """Clear the NN evaluation cache between training epochs."""
        self.evaluator.clear_cache()

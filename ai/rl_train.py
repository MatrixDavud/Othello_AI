"""Reinforcement learning training for neural network evaluation.

Uses self-play games for data generation, trains with low learning rates,
applies gradient clipping, and evaluates periodically against Minimax opponent.
"""

import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from datetime import datetime
from typing import Dict, List, Tuple
import numpy as np

from ai.nn_model import create_model
from ai.nn_utils import batch_boards_to_tensor
from ai.rl_config import RLConfig
from ai.rl_self_play import SelfPlayGenerator
from ai.minimax import get_best_move_for_player, evaluate as heuristic_evaluate
from game.game_wrapper import get_initial_board, get_valid_moves, apply_move, is_game_over, opponent


class RLTrainingHistory:
    """Track metrics throughout RL training."""
    
    def __init__(self):
        self.epochs = []
        self.train_losses = []
        self.val_losses = []
        self.learning_rates = []
        self.temperatures = []
        self.evaluation_win_rates = []
        self.cache_hit_rates = []
    
    def add_epoch(self, epoch: int, train_loss: float, val_loss: float,
                  lr: float, temp: float, cache_hit_rate: float = 0.0):
        """Record a training epoch."""
        self.epochs.append(epoch)
        self.train_losses.append(train_loss)
        self.val_losses.append(val_loss)
        self.learning_rates.append(lr)
        self.temperatures.append(temp)
        self.cache_hit_rates.append(cache_hit_rate)
    
    def add_evaluation(self, epoch: int, win_rate: float):
        """Record evaluation results."""
        self.evaluation_win_rates.append((epoch, win_rate))
    
    def to_dict(self) -> Dict:
        """Convert history to dictionary for saving."""
        return {
            'epochs': self.epochs,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'learning_rates': self.learning_rates,
            'temperatures': self.temperatures,
            'cache_hit_rates': self.cache_hit_rates,
            'evaluation_win_rates': self.evaluation_win_rates,
        }
    
    @staticmethod
    def from_dict(data: Dict) -> 'RLTrainingHistory':
        """Restore history from dictionary."""
        history = RLTrainingHistory()
        history.epochs = data.get('epochs', [])
        history.train_losses = data.get('train_losses', [])
        history.val_losses = data.get('val_losses', [])
        history.learning_rates = data.get('learning_rates', [])
        history.temperatures = data.get('temperatures', [])
        history.cache_hit_rates = data.get('cache_hit_rates', [])
        history.evaluation_win_rates = data.get('evaluation_win_rates', [])
        return history


class RLTrainer:
    """
    Complete RL training pipeline.
    
    Orchestrates:
      1. Self-play game generation
      2. Neural network training on self-play data
      3. Periodic evaluation against Minimax opponent
      4. Checkpointing and recovery
      5. Exploration vs exploitation management
    """
    
    def __init__(self, config: RLConfig):
        """
        Initialize RL trainer.
        
        Parameters
        ----------
        config : RLConfig
            Training configuration with all hyperparameters
        """
        self.config = config
        
        # Ensure checkpoint directory exists
        os.makedirs(config.checkpoint_dir, exist_ok=True)
        
        # Initialize components
        self.model = create_model(use_batch_norm=True, device=config.device)
        self.self_play_gen = None  # Will be initialized later
        
        # Loss and optimizer (will be set during training)
        self.criterion = nn.MSELoss()
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay
        )
        
        # Training tracking
        self.history = RLTrainingHistory()
        self.best_val_loss = float('inf')
        self.best_checkpoint_epoch = 0
        self.plateau_counter = 0
        self.current_temperature = config.exploration_temperature
    
    def train(self, num_epochs: int = None):
        """
        Run complete RL training loop.
        
        Parameters
        ----------
        num_epochs : int, optional
            Number of epochs to train. If None, use config.epochs.
        """
        if num_epochs is None:
            num_epochs = self.config.epochs
        
        # Initialize self-play generator
        self.self_play_gen = SelfPlayGenerator(
            nn_model=self.model,
            config=self.config,
            nn_plays_white=True
        )
        
        print("\n" + "="*70)
        print("REINFORCEMENT LEARNING TRAINING")
        print("="*70)
        print(f"Device: {self.config.device}")
        print(f"Learning rate: {self.config.learning_rate}")
        print(f"Exploration temperature: {self.config.exploration_temperature}")
        print(f"Opponent depth: {self.config.opponent_depth}")
        print("="*70 + "\n")
        
        for epoch in range(num_epochs):
            print(f"\n--- Epoch {epoch + 1}/{num_epochs} ---")
            
            # ================================================================
            # 1. SELF-PLAY DATA GENERATION
            # ================================================================
            print(f"Generating self-play games (temp={self.current_temperature:.3f})...")
            boards, scores, metadata = self.self_play_gen.collect_game_data(
                num_games=self.config.num_self_play_games,
                temperature=self.current_temperature
            )
            
            # ================================================================
            # 2. TRAIN ON SELF-PLAY DATA
            # ================================================================
            train_loss, val_loss = self._train_epoch(boards, scores)
            
            # ================================================================
            # 3. RECORD METRICS
            # ================================================================
            current_lr = self._get_learning_rate()
            cache_stats = self.self_play_gen.evaluator.cache_stats()
            cache_hit_rate = cache_stats['hit_rate']
            
            self.history.add_epoch(
                epoch=epoch + 1,
                train_loss=train_loss,
                val_loss=val_loss,
                lr=current_lr,
                temp=self.current_temperature,
                cache_hit_rate=cache_hit_rate
            )
            
            # ================================================================
            # 4. CHECKPOINT & RECOVERY LOGIC
            # ================================================================
            is_best = False
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.best_checkpoint_epoch = epoch + 1
                self.plateau_counter = 0
                is_best = True
                
                # Save best checkpoint
                if self.config.keep_best_checkpoint:
                    self._save_checkpoint(epoch + 1, is_best=True)
                    print(f"  ✓ New best checkpoint (val_loss={val_loss:.6f})")
            else:
                self.plateau_counter += 1
            
            # Regular checkpoint
            if (epoch + 1) % self.config.checkpoint_interval == 0:
                self._save_checkpoint(epoch + 1)
                print(f"  ✓ Checkpoint saved")
            
            # Decay learning rate
            self._decay_learning_rate()
            
            # ================================================================
            # 5. PERIODIC EVALUATION
            # ================================================================
            if (epoch + 1) % self.config.evaluate_interval == 0:
                win_rate = self._evaluate_against_opponent()
                self.history.add_evaluation(epoch + 1, win_rate)
                print(f"  Evaluation win rate: {win_rate:.1%}")
            
            # ================================================================
            # 6. EXPLORATION MANAGEMENT (Address Convergence to Suboptimal)
            # ================================================================
            if self._should_reset_to_best_checkpoint():
                print(f"\n  > Resetting to best checkpoint (epoch {self.best_checkpoint_epoch})")
                self._load_best_checkpoint()
                self._increase_exploration_temperature()
                print(f"  > Increased exploration temperature to {self.current_temperature:.3f}")
            
            # ================================================================
            # 7. LOGGING
            # ================================================================
            if (epoch + 1) % self.config.logging_interval == 0:
                self._print_training_summary(epoch + 1, train_loss, val_loss, cache_hit_rate)
        
        print("\n" + "="*70)
        print("TRAINING COMPLETE")
        print("="*70)
        self._print_final_summary()
    
    def _train_epoch(self, boards: List[Dict], scores: List[float]) -> Tuple[float, float]:
        """
        Train the model for one epoch on self-play data.
        
        Parameters
        ----------
        boards : list of dict
            Board positions
        scores : list of float
            NN evaluation scores for each position
        
        Returns
        -------
        tuple of (train_loss, val_loss)
        """
        # Convert to tensors
        boards_tensor = batch_boards_to_tensor(boards, device=self.config.device)
        scores_tensor = torch.tensor(scores, dtype=torch.float32, device=self.config.device)
        
        # Normalize scores to [-1, 1]
        scores_min = scores_tensor.min()
        scores_max = scores_tensor.max()
        if scores_max > scores_min:
            scores_tensor = 2 * (scores_tensor - scores_min) / (scores_max - scores_min) - 1
        else:
            scores_tensor = torch.zeros_like(scores_tensor)
        
        scores_tensor = scores_tensor.unsqueeze(1)
        
        # Create dataset
        dataset = TensorDataset(boards_tensor, scores_tensor)
        total_size = len(dataset)
        val_size = int(total_size * self.config.validation_split)
        train_size = total_size - val_size
        
        train_dataset, val_dataset = torch.utils.data.random_split(
            dataset, [train_size, val_size]
        )
        
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=self.config.num_worker_threads
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=self.config.num_worker_threads
        )
        
        # Training phase
        self.model.train()
        train_loss = 0.0
        
        for batch_boards, batch_scores in train_loader:
            # Forward pass
            outputs = self.model(batch_boards)
            loss = self.criterion(outputs, batch_scores)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping (prevent exploding gradients)
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.config.max_gradient_norm
            )
            
            self.optimizer.step()
            train_loss += loss.item()
        
        train_loss /= len(train_loader) if train_loader else 1
        
        # Validation phase
        self.model.eval()
        val_loss = 0.0
        
        with torch.no_grad():
            for batch_boards, batch_scores in val_loader:
                outputs = self.model(batch_boards)
                loss = self.criterion(outputs, batch_scores)
                val_loss += loss.item()
        
        val_loss /= len(val_loader) if val_loader else 1
        
        return train_loss, val_loss
    
    def _evaluate_against_opponent(self) -> float:
        """
        Evaluate NN win rate against Minimax opponent.
        
        Returns
        -------
        float
            Win rate in [0.0, 1.0]
        """
        wins = 0
        
        for game_idx in range(self.config.num_evaluation_games):
            board, current_player = get_initial_board()
            nn_color = 'W'
            move_count = 0
            
            while not is_game_over(board) and move_count < 64:
                valid_moves = get_valid_moves(board, current_player)
                
                if not valid_moves:
                    current_player = opponent(current_player)
                    valid_moves = get_valid_moves(board, current_player)
                    if not valid_moves:
                        break
                
                if current_player == nn_color:
                    # NN plays deterministically (no exploration)
                    move, _ = self.self_play_gen._nn_move(
                        board, current_player, valid_moves, temperature=0.0
                    )
                else:
                    # Opponent plays with eval
                    move = get_best_move_for_player(
                        board, current_player,
                        depth=self.config.evaluation_opponent_depth
                    )
                
                if move:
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
                winner = None
            
            if winner == nn_color:
                wins += 1
        
        return wins / self.config.num_evaluation_games
    
    def _should_reset_to_best_checkpoint(self) -> bool:
        """
        Check if we should reset to best checkpoint and explore.
        
        Conditions:
          1. Haven't improved in checkpoint_reset_interval epochs
          2. Haven't improved for plateau_patience consecutive epochs
        """
        should_reset = (
            (self.plateau_counter >= self.config.plateau_patience) and
            (len(self.history.epochs) >= self.config.checkpoint_reset_interval)
        )
        return should_reset
    
    def _increase_exploration_temperature(self) -> None:
        """Increase exploration temperature for next training phase."""
        self.current_temperature = min(
            self.current_temperature + self.config.reset_temperature_increase,
            self.config.max_temperature
        )
    
    def _get_learning_rate(self) -> float:
        """Get current learning rate from optimizer."""
        return self.optimizer.param_groups[0]['lr']
    
    def _decay_learning_rate(self) -> None:
        """Apply learning rate decay every checkpoint interval."""
        current_lr = self._get_learning_rate()
        new_lr = current_lr * self.config.learning_rate_decay
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = new_lr
    
    def _save_checkpoint(self, epoch: int, is_best: bool = False) -> None:
        """Save training checkpoint."""
        checkpoint_name = f"best_checkpoint.pt" if is_best else f"checkpoint_epoch_{epoch}.pt"
        checkpoint_path = os.path.join(self.config.checkpoint_dir, checkpoint_name)
        
        checkpoint = {
            'epoch': epoch,
            'model_state': self.model.state_dict(),
            'optimizer_state': self.optimizer.state_dict(),
            'best_val_loss': self.best_val_loss,
            'temperature': self.current_temperature,
            'history': self.history.to_dict(),
            'config': self.config.to_dict(),
        }
        
        torch.save(checkpoint, checkpoint_path)
    
    def _load_best_checkpoint(self) -> None:
        """Load the best checkpoint."""
        best_ckpt_path = os.path.join(self.config.checkpoint_dir, "best_checkpoint.pt")
        
        if os.path.exists(best_ckpt_path):
            checkpoint = torch.load(best_ckpt_path, map_location=self.config.device)
            self.model.load_state_dict(checkpoint['model_state'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state'])
            self.current_temperature = checkpoint.get('temperature',
                                                       self.config.exploration_temperature)
            self.plateau_counter = 0  # Reset plateau counter after loading
    
    def _print_training_summary(self, epoch: int, train_loss: float,
                                val_loss: float, cache_hit_rate: float) -> None:
        """Print epoch summary."""
        print(f"Epoch {epoch:3d}: "
              f"train_loss={train_loss:.6f}, val_loss={val_loss:.6f}, "
              f"lr={self._get_learning_rate():.2e}, cache_hit={cache_hit_rate:.1%}")
    
    def _print_final_summary(self) -> None:
        """Print training completion summary."""
        print(f"\nBest validation loss: {self.best_val_loss:.6f} "
              f"(epoch {self.best_checkpoint_epoch})")
        print(f"Final temperature: {self.current_temperature:.3f}")
        
        if self.history.evaluation_win_rates:
            final_epoch, final_wr = self.history.evaluation_win_rates[-1]
            print(f"Final evaluation win rate: {final_wr:.1%}")
        
        best_ckpt = os.path.join(self.config.checkpoint_dir, "best_checkpoint.pt")
        if os.path.exists(best_ckpt):
            print(f"\nBest checkpoint saved to: {best_ckpt}")

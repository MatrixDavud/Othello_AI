"""
rl_config.py
-----------
Configuration parameters for reinforcement learning training.

This module centralizes all RL hyperparameters, making it easy to:
  1. Experiment with different configurations
  2. Track what settings produced good results
  3. Adjust parameters for different hardware (CPU vs GPU)
  4. Document the reasoning behind each parameter choice
"""

from dataclasses import dataclass, field
from typing import Dict


@dataclass
class RLConfig:
    """
    Complete configuration for RL training pipeline.
    
    Addresses three key challenges:
    1. Training Instability → low_learning_rate, checkpoint_interval
    2. Computational Cost → position_cache_size, batch_size, use_gpu
    3. Convergence to Suboptimal → exploration_temperature, opponent_depth,
                                    checkpoint_reset_interval, diversity_mode
    """
    
    # =========================================================================
    # SELF-PLAY GENERATION SETTINGS
    # =========================================================================
    
    num_self_play_games: int = 10
    """Number of games to play per self-play generation cycle."""
    
    exploration_temperature: float = 0.5
    """
    Temperature for sampling moves during self-play (τ > 0).
    
    - τ → 0 (deterministic): Network always picks best move
    - τ = 0.5 (moderate): More exploration, discovers diverse strategies
    - τ → ∞ (fully random): Uniform random moves
    
    Higher τ helps avoid local minima and promotes strategic diversity.
    """
    
    opponent_depth: int = 5
    """
    Minimax search depth for the opponent (heuristic evaluation).
    
    The NN must play against a strong opponent to ensure:
      - Training on strategically relevant positions
      - Forced to learn deeper strategies beyond basic heuristics
    
    Depth 5 provides good speed/strength trade-off on CPU.
    (Depth 3 during initial data generation, but RL opponent is stronger)
    """
    
    self_play_cache_enabled: bool = True
    """
    Cache position evaluations during self-play to reduce redundant computations.
    
    Addresses Computational Cost challenge: With vectorized caching, a single
    NN forward pass evaluates multiple positions, dramatically improving throughput.
    """
    
    # =========================================================================
    # TRAINING SETTINGS (Address Training Instability)
    # =========================================================================
    
    epochs: int = 100
    """Total number of training epochs. RL gradually improves from noisy early data."""
    
    batch_size: int = 32
    """
    Batch size for gradient updates.
    
    Larger batches provide more stable gradient estimates, reducing instability.
    32 is a good balance between stability and computational efficiency.
    """
    
    learning_rate: float = 0.0001
    """
    Adam optimizer learning rate (conservative for stability).
    
    CRITICAL FOR STABILITY:
    - Supervised training uses 0.001 (fast convergence to fixed target)
    - RL uses 0.0001 (much smaller steps for moving target)
    
    Moving target (self-play data) is very noisy, so small steps prevent:
      - Erratic weight updates from outlier positions
      - Oscillation around optimal parameters
      - Catastrophic forgetting of earlier good policies
    
    Low learning rate + batch norm + periodic resets = stable learning
    """
    
    learning_rate_decay: float = 0.95
    """
    Decay learning rate every checkpoint_interval epochs.
    
    Gradually reduce learning rate → fine-tuning in later epochs.
    """
    
    weight_decay: float = 1e-5
    """L2 regularization to prevent overfitting to noisy self-play data."""
    
    max_gradient_norm: float = 1.0
    """
    Clip gradients to prevent exploding gradients from noisy targets.
    
    Self-play outcomes can be noisy; gradient clipping prevents unstable updates.
    """
    
    validation_split: float = 0.1
    """Fraction of self-play data to reserve for validation."""
    
    # =========================================================================
    # CHECKPOINT & RECOVERY SETTINGS (Address Training Instability)
    # =========================================================================
    
    checkpoint_interval: int = 5
    """Save checkpoint every N epochs to handle interruptions gracefully."""
    
    checkpoint_dir: str = 'ai/rl_checkpoints'
    """Directory to store training checkpoints."""
    
    keep_best_checkpoint: bool = True
    """Maintain the best-performing checkpoint for later resumption."""
    
    best_checkpoint_metric: str = 'val_loss'
    """Metric to determine 'best' checkpoint: 'val_loss' or 'accuracy'."""
    
    # =========================================================================
    # EXPLORATION & DIVERSITY SETTINGS (Address Convergence to Suboptimal)
    # =========================================================================
    
    checkpoint_reset_interval: int = 15
    """
    Every N epochs: reset to the best checkpoint and explore from there.
    
    DIVERSITY STRATEGY:
    1. Train with exploration for ~15 epochs → discover new strategies
    2. Check if improvement has plateaued (val_loss unchanged)
    3. If stuck, reset to best known good state + increase temperature
    4. Resume exploring with fresh gradient trajectory
    
    Prevents getting trapped in local minima. Similar to:
      - Simulated annealing (periodic restarts)
      - Evolutionary algorithms (maintain best solution)
      - AlphaZero (periodic reset + temperature increase)
    """
    
    reset_temperature_increase: float = 0.1
    """
    When resetting, increase exploration_temperature by this amount.
    
    Each reset cycle explores in a slightly less greedy way,
    promoting discovery of alternative strategies.
    """
    
    min_temperature: float = 0.1
    """Minimum exploration temperature (don't go fully deterministic)."""
    max_temperature: float = 1.0
    """Maximum exploration temperature (don't go fully random)."""
    
    plateau_patience: int = 3
    """
    Number of epochs with no improvement before considering reset.
    
    If val_loss hasn't decreased for 3 epochs, we likely hit a plateau.
    """
    
    # =========================================================================
    # COMPUTATIONAL EFFICIENCY SETTINGS (Address Computational Cost)
    # =========================================================================
    
    position_cache_size: int = 10000
    """
    Maximum number of positions to cache during self-play.
    
    LRU cache (Least Recently Used eviction):
      - Dramatically reduces redundant NN forward passes
      - Single evaluation → all similar positions use cached value
      - Especially helpful for positions likely to reappear (corners, common patterns)
    
    On a modern CPU: 10k cached positions ≈ 10-100× speedup.
    """
    
    use_cudnn_benchmark: bool = True
    """Enable CuDNN benchmarking for faster CUDA operations (GPU training)."""
    
    num_worker_threads: int = 0
    """
    Number of worker threads for DataLoader.
    
    Set to 0 for CPU-only. Set to 4+ for GPU training to overlap
    data loading with GPU computation.
    """
    
    # =========================================================================
    # EVALUATION & LOGGING SETTINGS
    # =========================================================================
    
    evaluate_interval: int = 2
    """Play evaluation games against heuristic Minimax every N epochs."""
    
    num_evaluation_games: int = 5
    """Number of games to play during evaluation."""
    
    evaluation_opponent_depth: int = 3
    """Minimax depth for evaluation opponent (weaker than training opponent)."""
    
    logging_interval: int = 1
    """Print training progress every N epochs."""
    
    enable_detailed_logging: bool = True
    """Log detailed metrics (temperature, learning rate, cache stats)."""
    
    # =========================================================================
    # HARDWARE & DEVICE SETTINGS
    # =========================================================================
    
    device: str = 'cpu'
    """
    PyTorch device: 'cpu', 'cuda', or 'mps' (Apple Silicon).
    
    Note: Set automatically based on torch.cuda.is_available()
    but can be overridden for testing or specific hardware.
    """
    
    mixed_precision: bool = False
    """
    Use PyTorch's automatic mixed precision (AMP) for faster GPU training.
    
    Reduces memory and speeds up training with minimal accuracy loss.
    Only applicable when device='cuda'.
    """
    
    # =========================================================================
    # SAVE/LOAD UTILITIES
    # =========================================================================
    
    def to_dict(self) -> Dict:
        """Convert config to dictionary for saving."""
        return {
            k: v for k, v in self.__dict__.items()
            if not k.startswith('_')
        }
    
    @classmethod
    def from_dict(cls, config_dict: Dict) -> 'RLConfig':
        """Create config from dictionary."""
        return cls(**config_dict)
    
    def __str__(self) -> str:
        """Pretty print configuration."""
        lines = ["RL Configuration:"]
        
        sections = {
            "Self-Play Generation": [
                'num_self_play_games', 'exploration_temperature',
                'opponent_depth', 'self_play_cache_enabled'
            ],
            "Training Stability": [
                'learning_rate', 'batch_size', 'learning_rate_decay',
                'max_gradient_norm'
            ],
            "Checkpointing": [
                'checkpoint_interval', 'checkpoint_dir', 'keep_best_checkpoint'
            ],
            "Exploration & Diversity": [
                'checkpoint_reset_interval', 'reset_temperature_increase',
                'plateau_patience'
            ],
            "Computational Efficiency": [
                'position_cache_size', 'batch_size', 'num_worker_threads'
            ],
            "Evaluation": [
                'evaluate_interval', 'num_evaluation_games',
                'evaluation_opponent_depth'
            ],
        }
        
        for section, keys in sections.items():
            lines.append(f"\n  {section}:")
            for key in keys:
                if hasattr(self, key):
                    value = getattr(self, key)
                    lines.append(f"    {key}: {value}")
        
        return "\n".join(lines)


# =========================================================================
# Preset Configurations
# =========================================================================

def get_default_config() -> RLConfig:
    """Default RL configuration for most use cases."""
    return RLConfig()


def get_aggressive_config() -> RLConfig:
    """Aggressive exploration: discover more diverse strategies."""
    config = RLConfig()
    config.exploration_temperature = 0.8
    config.checkpoint_reset_interval = 10
    config.reset_temperature_increase = 0.15
    config.learning_rate = 0.00008  # Even more conservative
    return config


def get_fast_config() -> RLConfig:
    """Optimized for fast training on CPU."""
    config = RLConfig()
    config.num_self_play_games = 5  # Fewer games
    config.batch_size = 64  # Larger batches
    config.epochs = 50  # Fewer epochs
    config.checkpoint_interval = 10
    config.position_cache_size = 5000  # Smaller cache
    return config


def get_gpu_config() -> RLConfig:
    """Optimized for GPU training with acceleration."""
    config = RLConfig()
    config.device = 'cuda'
    config.batch_size = 128  # Larger batch on GPU
    config.num_self_play_games = 20
    config.epochs = 100
    config.num_worker_threads = 4
    config.mixed_precision = True
    config.use_cudnn_benchmark = True
    return config

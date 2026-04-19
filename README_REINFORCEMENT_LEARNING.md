"""
README_REINFORCEMENT_LEARNING.md
================================
Complete guide to Reinforcement Learning (RL) training system.

**For developers**: See REINFORCEMENT_LEARNING_IMPLEMENTATION_GUIDE.md for technical
architecture, code structure, and implementation details.

This document explains:
1. What is reinforcement learning and why it's powerful
2. The three key challenges and how they're addressed
3. How to run RL training on your machine
4. Understanding the training process
5. Evaluating learning progress
6. Advanced configurations
"""

# Reinforcement Learning for Othello AI

## Overview

**What is Reinforcement Learning?**

Unlike supervised learning (which learns from labeled data), reinforcement learning
(RL) lets the neural network **learn through self-play and experience**.

The process:
1. NN plays games against a strong opponent (heuristic Minimax)
2. NN receives feedback: win/loss outcome from games
3. NN gradually improves by adjusting weights to maximize future rewards
4. Over time, NN discovers strategies that work, without explicit human guidance

**Why RL for Othello?**

- NN starts with random evaluations but learns to improve through experience
- Self-play accelerates learning: each game provides data + feedback
- Discovers emergent strategies: corner control, mobility patterns, tempo
- More robust than supervised learning: tested against strong opponent


## Key Challenges & Solutions

### Challenge 1: Training Instability

**The Problem:**
- Early epochs: NN produces random/noisy evaluations
- Large gradient updates cause weights to oscillate
- Network can "forget" what it learned before

**Mitigations:**
```
✓ Low learning rate (0.0001 vs 0.001 in supervised)
  Smaller steps prevent unstable updates

✓ Batch normalization (already in model)
  Normalizes activations → more stable gradients

✓ Periodic checkpointing (every N epochs)
  Save state to recover from interruptions

✓ Gradient clipping
  Cap gradient magnitude to prevent exploding updates

Combined: Steady, stable learning trajectory
```


### Challenge 2: Computational Cost

**The Problem:**
- Self-play = many NN evaluations (often 1000s per epoch)
- Without optimization, training becomes very slow on CPU

**Mitigations:**
```
✓ Position caching (10-100× speedup)
  - LRU cache stores evaluated positions
  - Duplicates: cache hit instead of NN forward pass
  - Example: 1000 positions in game tree, 400 are unique
             → 400 NN evals needed instead of 1000 ✓

✓ Vectorized batch evaluation
  - Evaluate multiple positions in single forward pass
  - Leverages CPU/GPU parallelization

✓ Efficient game generation
  - Minimax opponent uses same evaluation cache
  - Shared cache benefits both players

Result: Modern CPU can play 10+ games per minute
```


### Challenge 3: Convergence to Suboptimal Strategies

**The Problem:**
- NN might converge to greedy/repetitive strategy
- Gets stuck in local minimum: good but not optimal
- Example: Always prioritize corner control → fails against flexibility

**Mitigations:**
```
✓ Exploration temperature (τ > 0)
  - τ → 0: Deterministic (always best move)
  - τ = 0.5: Balanced exploration/exploitation
  - τ → ∞: Mostly random (explore widely)
  
  Sampling: p(move_i) ∝ exp(evaluation_i / τ)
  - Low τ peaks on best move
  - High τ spreads across all moves
  
  Result: NN sometimes makes suboptimal moves → discovers alternatives

✓ Periodic reset to best checkpoint
  - Every N epochs: check if progress has plateaued
  - If stuck: reset to best known state + increase temperature
  - Resume exploring with fresh gradient trajectory
  
  Analogy: Simulated annealing restarts (escape local minima)

✓ Play against strong opponent (Minimax depth 5)
  - Forces NN to learn tactics that work against optimal play
  - Weak opponent = unrealistic training data

Combined: NN explores diverse strategies without getting stuck
```


## Architecture Overview

### Module Structure

```
ai/
├── rl_config.py           ← Hyperparameters & presets
├── rl_position_cache.py   ← LRU cache optimization
├── rl_self_play.py        ← Self-play game generation
├── rl_train.py            ← Main training loop
└── rl_evaluate.py         ← Evaluation metrics

run_rl_training.py         ← End-to-end script (entry point)
```

### Data Flow

```
┌─────────────────────────────────────────┐
│  Self-Play Game Generation              │ (rl_self_play.py)
│  - NN plays vs Minimax (depth 5)        │
│  - Position caching for efficiency      │
│  - Record (position, NN_evaluation)     │
└──────────────────┬──────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────┐
│  Training Loop                          │ (rl_train.py)
│  - Train NN on self-play data           │
│  - Low learning rate for stability      │
│  - Periodic checkpointing               │
│  - Evaluate progress                    │
└──────────────────┬──────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────┐
│  Exploration Management                 │
│  - Check if plateau reached             │
│  - If stuck: reset to best checkpoint   │
│  - Increase exploration temperature     │
└──────────────────┬──────────────────────┘
                   │
                   ▼ (repeat for N epochs)
         [Training Complete]
```


## Getting Started

### Basic Training (Default Settings)

```bash
# Run with default configuration (CPU, 10 games/epoch, 100 epochs)
python run_rl_training.py
```

This will:
1. Create initial NN (if not exists)
2. Play 10 self-play games per epoch
3. Train for 100 epochs
4. Save checkpoints every 5 epochs
5. Evaluate performance periodically

Expected time on modern CPU: 1-2 hours

### Fast Training (Reduce Epochs)

```bash
# Fast training: fewer games, fewer epochs
python run_rl_training.py --config fast
```

Settings:
- 5 games per epoch (vs 10 default)
- 50 epochs (vs 100 default)
- Larger batch size for stability
- Expected time: 30-45 minutes

### Aggressive Exploration

```bash
# Discover more diverse strategies
python run_rl_training.py --config aggressive
```

Settings:
- Higher exploration temperature (0.8)
- More frequent resets to best checkpoint
- Lower learning rate (more conservative)
- Expected time: 2-4 hours

### GPU Training (If Available)

```bash
# Use GPU for acceleration
python run_rl_training.py --config gpu
```

Settings:
- Automatic CUDA detection
- Larger batch size (128)
- Mixed precision for speed
- +More games per epoch
- Expected time: 30-60 minutes (10-40× speedup on modern GPU)

### Resume from Checkpoint

```bash
# Continue training from best checkpoint
python run_rl_training.py --resume --epochs 50
```

This will:
1. Load best checkpoint from previous run
2. Resume temperature and learning rate from last state
3. Continue training for 50 more epochs
4. Merge with previous history


## Understanding Training Output

### Epoch Summary

```
--- Epoch 25/100 ---
Generating self-play games (temp=0.500)...
  Game 1/10: LOSS, temp=0.5000
  Game 2/10: WIN, temp=0.5000
  ...
  Game 10/10: DRAW, temp=0.5000
Collected 215 board positions from 10 games
Cache stats: 89 hits, 126 misses, hit_rate=41.40%

Epoch  25: train_loss=0.001234, val_loss=0.001567, lr=8.33e-05, cache_hit=41.4%
  ✓ New best checkpoint (val_loss=0.001567)
  Evaluation win rate: 60.0%
```

**What to look for:**

```
✓ train_loss decreasing → NN learning
✓ val_loss decreasing → generalizing to new data
✓ cache_hit_rate > 40% → position caching working
✓ win_rate increasing → getting stronger
✓ game_length varying → discovering diverse strategies
```


### Plateau Detection & Reset

```
Epoch 47: val_loss=0.001289 (no improvement for 3 epochs)
  > Resetting to best checkpoint (epoch 42)
  > Increased exploration temperature to 0.600
  
Epoch 48: Generating self-play with higher exploration...
```

This means:
- Training had plateaued (val_loss not improving)
- Reset to state with best performance
- Increased temperature to explore new strategies
- Resume searching with fresh gradient trajectory


## Evaluating Learning Progress

### Run Evaluation After Training

```bash
# Evaluate final model
python run_rl_training.py --resume --evaluate 10
```

This generates a report:

```
======================================================================
              RL TRAINING EVALUATION REPORT
======================================================================

1. POSITION EVALUATION ACCURACY
----------------------------------------------------------------------
  Mean Absolute Error (MAE): 0.015234
  Root Mean Squared Error (RMSE): 0.021456
  Correlation with Heuristic: r = 0.9847 (p < 0.001)
  NN Mean Evaluation: 0.1234 ± 0.5678
  Heuristic Mean Eval: 0.1567 ± 0.5823

2. STRATEGIC PERFORMANCE
----------------------------------------------------------------------
  vs Minimax (depth 3):
    Win rate: 65.0% (13 wins, 7 losses, 0 draws)
    Avg game length: 42.3 ± 5.2 moves

  vs Minimax (depth 5):
    Win rate: 45.0% (9 wins, 11 losses, 0 draws)
    Avg game length: 41.8 ± 4.1 moves

  Endgame performance: 70.0%

3. LEARNING DYNAMICS
----------------------------------------------------------------------
  Total epochs trained: 100
  Training loss trajectory:
    Epoch 1: 0.523456
    Final: 0.001234
  Validation loss trajectory:
    Epoch 1: 0.498765
    Final: 0.001567
  Learning rate schedule:
    Initial: 1.00e-04
    Final: 2.91e-05
  Exploration trajectory:
    Initial temp: 0.500
    Final temp: 0.650
======================================================================
```

**Interpreting Results:**

```
MAE, RMSE close to 0
  → NN closely matches heuristic evaluations
  
Correlation r > 0.95
  → NN picks same moves as heuristic in most positions
  
Win rate vs depth-3: 60-70%
  → NN outperforms simpler opponent
  
Win rate vs depth-5: 40-50%
  → NN learns to handle optimal play, though weaker
  
Endgame performance: >60%
  → NN learns critical late-game decisions
```


## Advanced Configuration

### Custom Hyperparameters

Edit `ai/rl_config.py` or use command-line:

```bash
# Custom settings
python run_rl_training.py \
  --epochs 150 \
  --games-per-epoch 20 \
  --opponent-depth 5 \
  --temperature 0.7 \
  --device cuda
```

### Config Presets

In code, use presets:

```python
from ai.rl_config import (
    get_default_config,
    get_fast_config,
    get_aggressive_config,
    get_gpu_config
)

# Choose config
config = get_aggressive_config()

# Or manually create
from ai.rl_config import RLConfig
config = RLConfig(
    num_self_play_games=20,
    exploration_temperature=0.8,
    learning_rate=0.00005,
    checkpoint_reset_interval=10,
)
```

### Monitor Training in Notebook

```python
from ai.rl_train import RLTrainer
from ai.rl_config import get_default_config

config = get_default_config()
trainer = RLTrainer(config)
trainer.train(num_epochs=50)

# Access history
import matplotlib.pyplot as plt
history = trainer.history

plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
plt.plot(history.epochs, history.train_losses, label='Train')
plt.plot(history.epochs, history.val_losses, label='Val')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.subplot(1, 3, 2)
plt.plot(history.epochs, history.temperatures)
plt.xlabel('Epoch')
plt.ylabel('Exploration Temperature')

plt.subplot(1, 3, 3)
epochs, wrs = zip(*history.evaluation_win_rates)
plt.plot(epochs, wrs)
plt.xlabel('Epoch')
plt.ylabel('Win Rate vs Minimax')

plt.tight_layout()
plt.show()
```


## Troubleshooting

### Training is too slow

```bash
# Use fast config
python run_rl_training.py --config fast

# Or enable GPU
python run_rl_training.py --config gpu

# Or reduce games per epoch
python run_rl_training.py --games-per-epoch 5
```

### Loss is not decreasing

```bash
# Check if learning rate is too low
# Try resuming with higher initial temperature to explore more
python run_rl_training.py --resume --temperature 0.8

# Or reset to fresh state and increase opponent strength
python run_rl_training.py --opponent-depth 5 --epochs 50
```

### Training got interrupted

```bash
# Resume from best checkpoint (all progress saved)
python run_rl_training.py --resume
```

### GPU not being used

```bash
# Check CUDA availability
python -c "import torch; print(torch.cuda.is_available())"

# Force GPU
python run_rl_training.py --device cuda --config gpu
```


## Next Steps

After training:

1. **Play against NN:**
   ```bash
   python ui/reversi_gui.py
   # Select "NN Evaluate" as opponent
   ```

2. **Compare NN vs Heuristic:**
   ```bash
   python compare_evaluators.py
   ```

3. **Analyze learning curves:**
   Generate plots showing loss, win rate, temperature

4. **Try different configs:**
   - More aggressive exploration (larger τ, more resets)
   - Stronger opponent (depth 6 games)
   - Longer training (more epochs)


## Reference: All Configuration Options

See `ai/rl_config.py` for complete parameter documentation:

```
Self-Play Generation:
  - num_self_play_games (default: 10)
  - exploration_temperature (default: 0.5)
  - opponent_depth (default: 5)
  - self_play_cache_enabled (default: True)

Training Stability:
  - learning_rate (default: 0.0001) ← Critical!
  - batch_size (default: 32)
  - learning_rate_decay (default: 0.95)
  - max_gradient_norm (default: 1.0)

Checkpointing:
  - checkpoint_interval (default: 5)
  - checkpoint_dir (default: 'ai/rl_checkpoints')
  - keep_best_checkpoint (default: True)

Exploration:
  - checkpoint_reset_interval (default: 15)
  - reset_temperature_increase (default: 0.1)
  - plateau_patience (default: 3)

Efficiency:
  - position_cache_size (default: 10000)
  - num_worker_threads (default: 0)
```


## Further Reading

Papers on related techniques:
- AlphaGo Zero (Mastering the game of Go without human knowledge)
- Policy Gradient Methods
- Temporal Difference Learning
- Self-play in Game AI

Our implementation combines ideas from these approaches for Othello.
"""

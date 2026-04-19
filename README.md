# Othello AI

A comprehensive implementation of Reversi (Othello) game with multiple AI players: classic heuristic-based Minimax, Neural Network evaluation, and Reinforcement Learning powered agents.

## Project Overview

This project demonstrates AI game-playing strategies through progressive implementations:

1. **Minimax AI** - Classic alpha-beta pruned game tree search with heuristic board evaluation
2. **Neural Network AI** - Deep learning-based move evaluation replacing hand-crafted heuristics
3. **Reinforcement Learning AI** - Self-improving agent trained through self-play

All components work with the same game interface, allowing direct comparison of different AI approaches.

## Quick Start

### Run the Minimax AI Demo

```bash
python main.py
```

Shows a sample automated game using the classic Minimax + Alpha-Beta pruning approach.

### Train and Use the Neural Network

```bash
python train_neural_network.py      # Train the network
python test_nn_system.py            # Test the trained network
```

### Reinforcement Learning Training

```bash
python run_rl_training.py           # Start RL training
python test_rl_system.py            # Evaluate the trained agent
```

## Project Structure

```
Othello_AI/
├── ai/
│   ├── minimax.py                 # Heuristic-based Minimax with Alpha-Beta pruning
│   ├── nn_model.py                # Convolutional neural network architecture
│   ├── nn_train.py                # Supervised training pipeline
│   ├── nn_evaluate.py             # NN-based evaluation function
│   ├── nn_minimax.py              # Minimax using NN evaluator (optional)
│   ├── rl_train.py                # Reinforcement learning training loop
│   ├── rl_self_play.py            # Self-play game generation
│   ├── nn_utils.py                # Tensor conversion utilities
│   └── __init__.py
│
├── game/
│   ├── reversi_logic.py           # Core game rules and board logic
│   ├── game_wrapper.py            # Functional interface to game state
│   └── __init__.py
│
├── ui/
│   ├── reversi_gui.py             # Tkinter GUI for human play
│   └── __init__.py
│
├── training/
│   └── __init__.py
│
├── docs/                          # Detailed guides and documentation
│   ├── guides/
│   │   └── TRAINING_CONFIG_GUIDE.md
│   └── colab/
│       └── COLAB_TRAINING_UPDATED.md
│
├── main.py                        # Minimax AI demo
├── train_neural_network.py        # NN supervised training
├── run_rl_training.py             # RL training orchestrator
├── quick_start_nn.py              # Quick NN testing
├── test_nn_system.py              # Comprehensive NN tests
├── test_rl_system.py              # RL training tests
├── colab_training.py              # Google Colab setup
│
├── README.md                      # This file
├── README_NEURAL_NETWORK_SYSTEM.md
└── README_REINFORCEMENT_LEARNING.md
```

## AI Implementations

### 1. Minimax with Alpha-Beta Pruning

**File**: [ai/minimax.py](ai/minimax.py)

Classic adversarial search that evaluates board positions using a hand-crafted heuristic:
- **Corner control** (weight: 25) - Most strategic squares
- **Mobility** (weight: 5) - Number of available moves
- **Disc difference** (weight: 1) - Raw piece count (endgame tiebreaker)

Alpha-Beta pruning eliminates branches that cannot affect the final decision, searching to depth 4-5 in milliseconds.

**Usage**:
```python
from ai.minimax import get_best_move, evaluate

board = {...}  # dict of {(col, row): 'W'/'B'}
best_move = get_best_move(board, depth=5)
score = evaluate(board)
```

### 2. Neural Network Evaluation

**Files**: [ai/nn_model.py](ai/nn_model.py), [ai/nn_train.py](ai/nn_train.py)

Deep learning replaces the heuristic evaluator. A 3-layer CNN learns to evaluate board positions:

```
Input (2, 8, 8)  [White channel, Black channel]
  ↓
Conv2d(2→32) + BatchNorm + ReLU
Conv2d(32→64) + BatchNorm + ReLU
Conv2d(64→64) + BatchNorm + ReLU
  ↓
FC layers (4096 → 256 → 64 → 1)
  ↓
Output ∈ [-1, 1]  [Positive = White advantage]
```

**Training**: Supervised learning using board positions labeled with heuristic scores.

**Usage**:
```python
from ai.nn_evaluate import evaluate_with_nn
from ai.nn_minimax import minimax_nn

score = evaluate_with_nn(board)
move = minimax_nn(board, depth=4)
```

### 3. Reinforcement Learning

**Files**: [ai/rl_train.py](ai/rl_train.py), [ai/rl_self_play.py](ai/rl_self_play.py)

Self-improving agent trained through self-play against Minimax opponent (depth 5):

- Generates training data by playing games
- Trains neural network with low learning rates (0.0001)
- Uses exploration temperature to discover novel strategies
- Periodically resets to best checkpoint
- Evaluates against Minimax opponent

**Key Features**:
- Position caching for 10-100× speedup
- Gradient clipping to prevent instability
- Checkpoint recovery for long training sessions

**Usage**: See [README_REINFORCEMENT_LEARNING.md](README_REINFORCEMENT_LEARNING.md)

## Game Rules

**Reversi** (also called Othello) is a 2-player turn-based game:

1. Players alternate placing discs on an 8×8 board
2. When a disc is placed, any opponent discs in straight lines (horizontal, vertical, diagonal) between it and another friendly disc are flipped
3. A player must make a valid move if one exists; otherwise they pass
4. Game ends when neither player can move
5. Winner determined by disc count

## Dependencies

```
torch>=1.9.0          # Deep learning
numpy>=1.20.0         # Numerical computing
```

Optional:
```
google-colab          # For Colab training
matplotlib            # For result visualization
```

Install with:
```bash
pip install -r requirements.txt
```

## Training and Evaluation

### Supervised Training (Mimicking Heuristic)

```bash
python train_neural_network.py
```

Creates a network that replicates heuristic evaluations, useful as a baseline.

### Reinforcement Learning

```bash
python run_rl_training.py --config default --epochs 100
```

Configuration options:
- `--config {default,fast,aggressive,gpu}` - Preset training configurations
- `--epochs NUM` - Training epochs (default: 100)
- `--games-per-epoch NUM` - Self-play games per epoch (default: 10)
- `--device {cpu,cuda}` - PyTorch device
- `--resume` - Resume from best checkpoint

### Google Colab Training

```bash
# In a Colab cell:
exec(open("colab_training.py").read())
```

Trains on GPU with automatic cloud storage integration.

## Performance

Typical performance metrics:

| Method | Search Depth | Move Time | Win Rate vs Random |
|--------|---------|---------|--------|
| Minimax (Heuristic) | 5 | <1s | ~95% |
| NN Supervised | 5 | <1s | ~90% |
| RL Self-Play | 5 | <1s | ~95%+ |

## GUI

Play against the AI using the Tkinter GUI:

```bash
python -m ui.reversi_gui
```

## Documentation

- [Neural Network System](README_NEURAL_NETWORK_SYSTEM.md) - Architecture and supervised training
- [Reinforcement Learning](README_REINFORCEMENT_LEARNING.md) - Self-play training and strategies
- [Training Configuration Guide](docs/guides/TRAINING_CONFIG_GUIDE.md) - Detailed parameter tuning

## Key Concepts

### Alpha-Beta Pruning
Optimization that eliminates branches guaranteed not to affect the final decision, reducing tree search complexity from ~8^n to ~8^(n/2).

### Heuristic Evaluation
Hand-crafted scoring function that estimates board quality without searching to game end. Uses corner control, mobility, and disc count.

### Neural Network Evaluation
Learned scoring function that approximates position value through supervised or reinforcement learning.

### Self-Play Training
RL technique where the agent plays against itself, using successful positions as training data to continuously improve.

### Exploration Temperature
Mechanism to encourage trying suboptimal moves during training, helping agents escape local optima and discover new strategies.

## Extending the Project

### Add a New AI Strategy

1. Create `ai/my_strategy.py` with a `get_best_move(board)` function
2. Implement your evaluation and search logic
3. Test with existing game framework in `game/`

### Modify Board Evaluation

Edit the `evaluate()` function in [ai/minimax.py](ai/minimax.py) to change heuristic weights:

```python
corner_score = 25 * (corners_ai - corners_human)  # Adjust weight
mobility_score = 5 * (moves_ai - moves_human)     # Adjust weight
```

### Change NN Architecture

Edit `OthelloNet` class in [ai/nn_model.py](ai/nn_model.py):

```python
# Add more conv layers, change filter sizes, adjust FC layer dimensions
```

## License

This implementation was created as an educational project.

## Authors

Davud Gurbanov, Rashid Huseynov, Ali Gasimov, Ramazan Huseynli
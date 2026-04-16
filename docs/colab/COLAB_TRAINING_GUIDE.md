# 🚀 Google Colab Training Guide - T4 GPU

## 📋 Files to Upload to Colab

You'll need these files from your project. Create a folder structure like this:

```
Othello_AI/                    (zip this and upload)
├── ai/
│   ├── __init__.py
│   ├── nn_model.py            ⭐ REQUIRED
│   ├── nn_train.py            ⭐ REQUIRED
│   ├── nn_evaluate.py         ⭐ REQUIRED
│   ├── nn_utils.py            ⭐ REQUIRED
│   ├── minimax.py             ⭐ REQUIRED (for data generation)
│   └── nn_minimax.py          (optional)
├── game/
│   ├── __init__.py
│   ├── game_wrapper.py        ⭐ REQUIRED
│   ├── reversi_logic.py       ⭐ REQUIRED
│   └── (any other game files)
└── (no UI files needed)
```

### Minimum Files (Essential)
```
ai/
  ├── __init__.py
  ├── nn_model.py
  ├── nn_train.py
  ├── nn_evaluate.py
  ├── nn_utils.py
  └── minimax.py

game/
  ├── __init__.py
  ├── game_wrapper.py
  └── reversi_logic.py
```

### Optional Files
- `ai/nn_minimax.py` - For testing NN-based moves
- `ai/nn_evaluate.py` - Already in the package

---

## ⚡ T4 GPU Parameter Optimization

### T4 Specs
- **VRAM**: 16 GB
- **Performance**: ~5-8 TFLOPS
- **Expected speedup**: 10-50x faster than CPU

### Recommended Parameters for T4

| Parameter | CPU Default | T4 Optimized | Reason |
|-----------|-------------|--------------|--------|
| **Batch Size** | 32 | **64** | More VRAM available |
| **Games (data)** | 10 | **50** | More strategic positions |
| **Search Depth** | 3 | **4** | Better board positions |
| **Epochs** | 50 | **150** | Time permits, better convergence |
| **Checkpoint Interval** | 5 | **10** | Less I/O overhead |
| **Conv Channels** | 32→64→64 | **64→128→128** | Stronger model |
| **FC Hidden Units** | 256→64 | **512→256** | More capacity |

### Recommended Configurations

#### **Fast Training** (good quality, ~30 min)
```python
num_games = 30
depth = 3
epochs = 100
batch_size = 64
conv_channels = [64, 128, 128]  # More than default
learning_rate = 0.001
```

#### **Standard Training** (strong model, ~1-1.5 hours)
```python
num_games = 50
depth = 4
epochs = 100
batch_size = 64
conv_channels = [64, 128, 128]
learning_rate = 0.001
```

#### **Premium Training** (best quality, ~2-3 hours)
```python
num_games = 100
depth = 4
epochs = 150
batch_size = 128
conv_channels = [64, 128, 128]
learning_rate = 0.0005  # Lower LR for more epochs
```

---

## 📝 Colab Training Notebook Template

Copy this into a Colab cell:

```python
# ============================================================================
# SETUP
# ============================================================================

# Mount Google Drive (where you'll save the model)
from google.colab import drive
drive.mount('/content/drive')

# Check GPU
import torch
print(f"PyTorch version: {torch.__version__}")
print(f"GPU available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

# ============================================================================
# PREPARE FILES
# ============================================================================

# Upload your Othello_AI folder and navigate
import os
os.chdir('/content/Othello_AI')  # or wherever you uploaded it
sys.path.insert(0, '/content/Othello_AI')

# ============================================================================
# IMPORT MODULES
# ============================================================================

from ai.nn_model import OthelloNet, create_model
from ai.nn_train import (
    generate_training_data, train_model, save_model,
    _find_latest_checkpoint, _load_checkpoint
)
from ai.nn_utils import batch_boards_to_tensor
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# ============================================================================
# TRAINING CONFIGURATION
# ============================================================================

# Choose one of the configurations:
CONFIG = "standard"  # "fast", "standard", or "premium"

configs = {
    "fast": {
        "num_games": 30,
        "depth": 3,
        "epochs": 100,
        "batch_size": 64,
        "channels": [64, 128, 128],
    },
    "standard": {
        "num_games": 50,
        "depth": 4,
        "epochs": 100,
        "batch_size": 64,
        "channels": [64, 128, 128],
    },
    "premium": {
        "num_games": 100,
        "depth": 4,
        "epochs": 150,
        "batch_size": 128,
        "channels": [64, 128, 128],
    },
}

config = configs[CONFIG]
device = 'cuda'
print(f"Using configuration: {CONFIG}")
print(f"Config: {config}")

# ============================================================================
# GENERATE TRAINING DATA
# ============================================================================

print("\n" + "="*70)
print("GENERATING TRAINING DATA")
print("="*70)

boards, scores = generate_training_data(
    num_games=config["num_games"],
    depth=config["depth"],
    max_positions_per_game=30
)

print(f"Training data ready: {len(boards)} positions")

# ============================================================================
# TRAIN MODEL
# ============================================================================

print("\n" + "="*70)
print("TRAINING MODEL")
print("="*70)

model, train_losses, val_losses = train_model(
    boards,
    scores,
    epochs=config["epochs"],
    batch_size=config["batch_size"],
    learning_rate=0.001,
    device=device,
    validation_split=0.1,
    checkpoint_dir='ai/checkpoints',
    checkpoint_interval=10,
    resume=False
)

print("\nTraining complete!")

# ============================================================================
# SAVE MODEL
# ============================================================================

print("\n" + "="*70)
print("SAVING MODEL")
print("="*70)

# Save to Colab's /content/drive/ for download
save_dir = '/content/drive/MyDrive/Othello_AI_Models'
os.makedirs(save_dir, exist_ok=True)

save_model(model, filepath=f'{save_dir}/othello_model_t4.pth')

# Also save training history
import json
history = {
    "config": config,
    "train_losses": train_losses,
    "val_losses": val_losses,
    "final_train_loss": train_losses[-1],
    "final_val_loss": val_losses[-1],
}
with open(f'{save_dir}/training_history.json', 'w') as f:
    json.dump(history, f, indent=2)

print(f"\nModel saved to: {save_dir}/othello_model_t4.pth")
print(f"History saved to: {save_dir}/training_history.json")

# ============================================================================
# DOWNLOAD RESULTS
# ============================================================================

print("\nFiles ready for download:")
print(f"  - othello_model_t4.pth")
print(f"  - training_history.json")
print(f"  - Checkpoints in ai/checkpoints/")
```

---

## 🔧 Enhanced Model Architecture (Optional)

If you want a stronger model on T4, modify `ai/nn_model.py`:

```python
class OthelloNetT4(nn.Module):
    """Enhanced OthelloNet for T4 GPU training."""
    
    def __init__(self, use_batch_norm=True):
        super(OthelloNetT4, self).__init__()
        
        # Stronger convolutional layers
        self.conv1 = nn.Conv2d(2, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(64) if use_batch_norm else None
        
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(128) if use_batch_norm else None
        
        self.conv3 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128) if use_batch_norm else None
        
        # Stronger dense layers
        self.fc1 = nn.Linear(128 * 8 * 8, 512)
        self.relu_fc1 = nn.ReLU(inplace=True)
        
        self.fc2 = nn.Linear(512, 256)
        self.relu_fc2 = nn.ReLU(inplace=True)
        
        self.fc_out = nn.Linear(256, 1)
        self.tanh_out = nn.Tanh()
    
    # ...rest of forward() method similar to OthelloNet
```

---

## 📤 Step-by-Step Colab Setup

### Step 1: Prepare Files
```bash
# On your local machine, zip these files:
zip -r Othello_AI.zip \
  ai/nn_model.py \
  ai/nn_train.py \
  ai/nn_evaluate.py \
  ai/nn_utils.py \
  ai/minimax.py \
  ai/__init__.py \
  game/game_wrapper.py \
  game/reversi_logic.py \
  game/__init__.py
```

### Step 2: Upload to Colab
1. Open Google Colab: https://colab.research.google.com
2. Upload your `Othello_AI.zip`:
   ```python
   from google.colab import files
   files.upload()  # Upload Othello_AI.zip
   
   # Unzip it
   !unzip Othello_AI.zip
   ```

### Step 3: Run Training
- Copy the notebook template above
- Change `CONFIG = "standard"` to your choice
- Run the cells
- Model saves to Google Drive automatically

### Step 4: Download Results
- Go to Google Drive
- Find `/MyDrive/Othello_AI_Models/`
- Download `othello_model_t4.pth`

---

## 💡 Tips for Colab

### Avoid Timeout (12 hours limit)
- Use "Standard" or "Fast" config for reliability
- "Premium" config might hit time limit
- Colab disconnects after 12 hours of inactivity

### Monitor Training
```python
# Add this in a cell to show live loss plots
import matplotlib.pyplot as plt

def plot_losses(train_losses, val_losses):
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.show()

plot_losses(train_losses, val_losses)
```

### Save During Training
```python
# Checkpoints auto-save every 10 epochs to:
# ai/checkpoints/checkpoint_epoch_NNN.pt
# So if interrupted, you can resume
```

### Use Persistent Storage
```python
# Save to Google Drive (persists after Colab exits)
from google.colab import drive
drive.mount('/content/drive')

# Then save to:
save_model(model, '/content/drive/MyDrive/othello_model.pth')
```

---

## 📊 Expected Results with T4

### Training Speed
| Configuration | Time | Final Loss | Model Quality |
|---------------|------|-----------|---------------|
| Fast | ~30 min | 0.04-0.06 | Good |
| Standard | ~1 hour | 0.03-0.05 | Very Good |
| Premium | ~2.5 hours | 0.02-0.04 | Excellent |

### Speedup vs CPU
- Single epoch: **20-40x faster** on T4
- Full training: **15-30x faster** depending on data generation

---

## ✅ Checklist

- [ ] Zip required files (8 files minimum)
- [ ] Upload to Colab
- [ ] Choose config (fast/standard/premium)
- [ ] Run training notebook
- [ ] Monitor loss (should decrease)
- [ ] Download model from Google Drive
- [ ] Copy back to local machine

---

## 🎯 Quick Command Summary

```bash
# Local: Prepare files
zip -r Othello_AI.zip ai/ game/

# Colab: In first cell
!unzip Othello_AI.zip
!pip install torch

# Colab: Run training notebook (see template above)

# Local: Copy downloaded model back
cp ~/Downloads/othello_model_t4.pth ai/othello_model.pth
```

---

**Happy training on T4! You'll have a much stronger model in 1-3 hours.** 🚀

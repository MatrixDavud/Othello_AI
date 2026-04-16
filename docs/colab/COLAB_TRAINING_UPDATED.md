# ⚡ UPDATED Colab Training (With Game Length Fix)

## 🎯 What Changed

**Major Fix Implemented**: Games now run to completion (~61 moves per game instead of 6)
- **Before**: ~300 positions total (50 games × 6 moves)
- **After**: ~3050 positions total (50 games × 61 moves)
- **Improvement**: 10x more training data ✅

---

## 📋 Quick Colab Setup (Updated)

### Part 1: Mount Drive & Install Dependencies
```python
# Mount Google Drive (do this first!)
from google.colab import drive
drive.mount('/content/drive')

# Install PyTorch with GPU support
!pip install -q torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Verify GPU
!nvidia-smi
```

### Part 2: Upload Your Files
```python
# Option 1: If you haven't uploaded yet
from google.colab import files
files.upload()  # Upload your Othello_AI.zip

# Then unzip
!unzip -q Othello_AI.zip
!ls ai/ game/
```

### Part 3: Training
```python
import sys
sys.path.insert(0, '/content/Othello_AI')

from ai.nn_train import train_model

# Choose config:
CONFIG = 'standard'  # or 'fast' or 'premium'

configs = {
    'fast': {
        'num_games': 30,
        'depth': 3,
        'epochs': 100,
        'batch_size': 64
    },
    'standard': {
        'num_games': 50,
        'depth': 4,
        'epochs': 100,
        'batch_size': 64
    },
    'premium': {
        'num_games': 100,
        'depth': 4,
        'epochs': 150,
        'batch_size': 128
    }
}

config = configs[CONFIG]

# Train!
model = train_model(
    num_games=config['num_games'],
    depth=config['depth'],
    epochs=config['epochs'],
    batch_size=config['batch_size'],
    save_dir='/content/drive/MyDrive/Othello_AI_Models'
)

print(f"✅ Training complete! Model saved to Google Drive.")
```

---

## 📊 New Training Data Statistics

### Expected Positions per Config

| Config | Games | Pos/Game | Total Pos | Time |
|--------|-------|----------|-----------|------|
| **Fast** | 30 | 61 | **~1,830** | 30 min |
| **Standard** | 50 | 61 | **~3,050** | 1 hour |
| **Premium** | 100 | 61 | **~6,100** | 2.5 hours |

**vs Old (Buggy) Numbers**:
- Fast: 30 → 1,830 (**61x improvement**)
- Standard: 300 → 3,050 (**10x improvement**)
- Premium: 600 → 6,100 (**10x improvement**)

---

## 🔍 What Was Fixed

**Bug**: Training games ended at move ~6 instead of ~58
**Root Cause**: `get_best_move()` only worked for White player
**Fix**: Added `get_best_move_for_player()` for symmetric play
**Result**: Games now complete normally with 61+ moves

See [FIX_GAME_LENGTH_BUG.md](FIX_GAME_LENGTH_BUG.md) for technical details.

---

## ✅ What You Should Expect

### During Training
```
Converting boards to tensors...
  Score range before normalization: [-4.2, 18.5]
  Score range after normalization: [-1.0000, 1.0000]

Generating game 1/50... (61 positions)  ← NOW 61 instead of 6!
Generating game 2/50... (59 positions)
...
Total training positions: 3050  ← Much more data!

Epoch   1/100 | Train Loss: 0.185234 | Val Loss: 0.521489
Epoch  10/100 | Train Loss: 0.008123 | Val Loss: 0.009456
...
Epoch 100/100 | Train Loss: 0.000612 | Val Loss: 0.000558

Training complete! Loss: 99.7% reduction
```

### Loss Curve
- Smooth convergence (like before)
- **Better final loss** (more training data helps)
- More epochs justified (3050 positions vs 300)

---

## 💾 Output Files

Your model will save to:
```
Google Drive/Othello_AI_Models/
├── othello_model_[CONFIG].pth        ← Your trained model
├── training_history_[CONFIG].json    ← Loss values
├── training_plot_[CONFIG].png        ← Loss curve
└── checkpoint_[CONFIG]_epoch_XXX.pth ← Recovery checkpoints
```

**Download and use**:
```bash
cp ~/Downloads/othello_model_standard.pth ai/othello_model.pth
python quick_start_nn.py  # Test the model
```

---

## 🚀 Recommended Workflow

1. **Choose Config**
   - 🟢 **Fast**: Quick test if everything works (~30 min)
   - 🟡 **Standard**: Good balance (1 hour) ← RECOMMENDED
   - 🔴 **Premium**: Maximum strength (2.5 hours)

2. **Upload Fixed Files** 
   - Re-upload `ai/minimax.py` (updated with fix)
   - Re-upload `ai/nn_train.py` (updated with fix)
   - Other files unchanged

3. **Run Training**
   - Copy code from "Part 3: Training" above
   - Choose your CONFIG
   - Let it run

4. **Download & Test**
   - Download model from Google Drive
   - Copy to `ai/othello_model.pth`
   - Test with `python quick_start_nn.py` or `python main.py`

---

## 📈 Performance Comparison

### Before Fix
```
num_games: 50
Positions: 300
Loss: Started at 0.162, converged to 0.0008
```

### After Fix
```
num_games: 50
Positions: 3050  ← 10x more!
Loss: Expected to start ~0.18, converge to <0.0005
```

---

## 🆘 Troubleshooting

### "Module not found: ai"
```python
import sys
sys.path.insert(0, '/content/Othello_AI')
```

### "No GPU detected"
```python
# In Colab, go to: Runtime → Change runtime type → T4 GPU
!nvidia-smi  # Should show NVIDIA T4
```

### "Out of memory"
```python
# Use 'fast' config instead of 'premium'
# or reduce batch_size from 64 to 32
```

### Training very slow
```python
# Make sure GPU is active:
!nvidia-smi --query-gpu=name --format=csv,noheader
# Should show "NVIDIA T4" not CPU
```

---

## 📝 Files to Upload to Colab

**REQUIRED (updated)**:
- ✅ `ai/minimax.py` (UPDATED - has fix)
- ✅ `ai/nn_train.py` (UPDATED - has fix)
- ✅ `ai/nn_model.py`
- ✅ `ai/nn_evaluate.py`
- ✅ `ai/nn_utils.py`
- ✅ `ai/__init__.py`
- ✅ `game/game_wrapper.py`
- ✅ `game/reversi_logic.py`
- ✅ `game/__init__.py`

**OPTIONAL**:
- `colab_training.py`
- Documentation files
- `main.py`, `quick_start_nn.py` (for local testing only)

---

## Summary

- ✅ **Bug Fixed**: Games now generate 61 moves instead of 6
- ✅ **Data Quality**: 10x more training positions
- ✅ **Model Quality**: Expected to be even better with fix
- ✅ **Ready**: Just re-upload fixed files and retrain!

**Recommended Action**: Retrain with 'standard' config (~1 hour) to get the benefit of the 10x more data! 🚀

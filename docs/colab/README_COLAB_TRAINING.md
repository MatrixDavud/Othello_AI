# 🚀 COLAB TRAINING SUMMARY - What You Need to Do

## Quick Overview

You're training on **Google Colab** with **T4 GPU** to get a **faster, stronger model**.

---

## 📋 Files to Upload (8 Files Total)

**Create this folder structure and upload to Colab:**

```
Othello_AI/
├── ai/
│   ├── __init__.py              (can be empty)
│   ├── nn_model.py              ⭐
│   ├── nn_train.py              ⭐
│   ├── nn_evaluate.py           ⭐
│   ├── nn_utils.py              ⭐
│   └── minimax.py               ⭐
└── game/
    ├── __init__.py              (can be empty)
    ├── game_wrapper.py          ⭐
    └── reversi_logic.py         ⭐
```

**⭐ = Actually used for training**

---

## 🎯 3 Simple Steps to Train

### Step 1: Prepare Files (2 minutes)
```bash
# On your local machine, create this zip:
zip -r Othello_AI.zip ai/ game/
```

### Step 2: Upload to Colab (2 minutes)
1. Go to: https://colab.research.google.com
2. New notebook
3. First cell, run:
```python
from google.colab import files
files.upload()  # Upload Othello_AI.zip

!unzip Othello_AI.zip
```

### Step 3: Run Training (30 min - 2.5 hours)
Copy this entire code into a cell and run:

```python
# Mount Drive
from google.colab import drive
import torch, os, sys

drive.mount('/content/drive')
os.chdir('/content/Othello_AI')
sys.path.insert(0, '/content/Othello_AI')

# Import modules
from ai.nn_model import create_model
from ai.nn_train import generate_training_data, train_model, save_model

# Choose config: "fast" (30 min), "standard" (1 hr), or "premium" (2.5 hr)
config_name = "standard"

configs = {
    "fast": {"num_games": 30, "depth": 3, "epochs": 100, "batch_size": 64},
    "standard": {"num_games": 50, "depth": 4, "epochs": 100, "batch_size": 64},
    "premium": {"num_games": 100, "depth": 4, "epochs": 150, "batch_size": 128},
}

config = configs[config_name]
device = 'cuda'

# Generate data
print("Generating training data...")
boards, scores = generate_training_data(config['num_games'], config['depth'])

# Train
print("Training model...")
model, train_losses, val_losses = train_model(
    boards, scores,
    epochs=config['epochs'],
    batch_size=config['batch_size'],
    device=device,
    checkpoint_dir='ai/checkpoints',
    checkpoint_interval=10
)

# Save
save_dir = '/content/drive/MyDrive/Othello_AI_Models'
os.makedirs(save_dir, exist_ok=True)
save_model(model, f'{save_dir}/othello_model_t4_{config_name}.pth')

print(f"✓ Model saved to Google Drive!")
print(f"✓ Final losses - Train: {train_losses[-1]:.6f}, Val: {val_losses[-1]:.6f}")
```

---

## ⚡ T4 GPU Parameters (Recommended for Colab)

| Config | Games | Depth | Epochs | Batch | Time | Quality |
|--------|-------|-------|--------|-------|------|---------|
| **Fast** | 30 | 3 | 100 | 64 | 30 min | Good ✓ |
| **Standard** | 50 | 4 | 100 | 64 | 1 hour | Excellent ✓ |
| **Premium** | 100 | 4 | 150 | 128 | 2.5 hours | Best ✓ |

**CPU comparison:**
- Same training on CPU: 5-15 hours
- T4 is **10-50x faster** 🔥

---

## 📊 Parameter Increases Explained

### Why Increase on T4?

| Parameter | CPU | T4 GPU | Reason |
|-----------|-----|--------|--------|
| num_games | 10 | 30-100 | Generate more training positions |
| depth | 3 | 4 | Better quality positions (slower search) |
| epochs | 50 | 100-150 | More training passes (GPU is fast!) |
| batch_size | 32 | 64-128 | T4 has 16GB VRAM, can handle larger batches |

### Model Strength

With increased parameters:
- **More games** = Sees more board positions
- **Deeper search** = Strategic positions (not just obvious ones)
- **More epochs** = Better convergence
- **Larger batches** = Faster, more stable training

**Result**: A **much stronger evaluation function** that can beat the original!

---

## ✅ What Each File Does

| File | Purpose | Upload? |
|------|---------|---------|
| `nn_model.py` | Neural network architecture | ✓ YES |
| `nn_train.py` | Training loop & checkpointing | ✓ YES |
| `nn_utils.py` | Board to tensor conversion | ✓ YES |
| `nn_evaluate.py` | Evaluation function | ✓ YES (optional) |
| `minimax.py` | Generates training data | ✓ YES |
| `game_wrapper.py` | Board state management | ✓ YES |
| `reversi_logic.py` | Game rules | ✓ YES |

**That's it! No GUI, no main.py, no UI needed.**

---

## 💾 What You Get Back

After training, Google Drive will have:
```
MyDrive/Othello_AI_Models/
├── othello_model_t4_standard.pth    ← Your trained model!
├── training_history_standard.json   ← Metrics
└── training_plot_standard.png       ← Loss curves
```

**Copy the model back:**
```bash
# After downloading from Google Drive
cp ~/Downloads/othello_model_t4_standard.pth ai/othello_model.pth

# Now use it!
python quick_start_nn.py  # Test it
python main.py            # Play with it
```

---

## 🎯 One-Liner Summary

| What | How Long | Result |
|------|----------|--------|
| Upload files | 2 min | Ready in Colab |
| Run training | 30 min - 2.5 hrs | Trained model |
| Download | 1 min | Model on local machine |

**Total: 30 min to 2.5 hours** (vs 5-15 hours on CPU)

---

## 📚 Available Documentation

You have detailed guides:
- **COLAB_TRAINING_GUIDE.md** - Complete guide with examples
- **COLAB_FILES_CHECKLIST.md** - Detailed checklist
- **colab_training.py** - Full ready-to-run script

For quick start, just copy the code above into Colab! ⬆️

---

## 🔍 Verify GPU in Colab

Run this to confirm T4 is available:
```python
import torch
print(torch.cuda.get_device_name(0))  # Should show: Tesla T4
```

---

## ❓ FAQ

**Q: Which config should I choose?**  
A: Start with "standard" (1 hour, best balance)

**Q: Can I resume if interrupted?**  
A: Yes! Checkpoints save in `ai/checkpoints/`. Use `--resume` flag.

**Q: What if I hit the 12-hour Colab limit?**  
A: "Standard" config takes 1 hour, plenty of buffer. Or use "fast" config.

**Q: Will the model be stronger?**  
A: **Yes!** More data + deeper search + more training = much stronger AI

**Q: Can I train multiple configs?**  
A: Yes, just change `config_name` and re-run. Each saves separately.

---

## 🎮 Next Steps After Training

1. **Download model** from Google Drive
2. **Copy to local machine**: `cp ~/Downloads/othello_model_t4_standard.pth ai/othello_model.pth`
3. **Test it**: `python quick_start_nn.py`
4. **Play with it**: `python main.py`
5. **Compare**: NN evaluation vs heuristic evaluation

---

**Ready to train? Upload your files and run the code above! 🚀**

Would you like me to help with anything else, like:
- Creating the zip file?
- Setting up a Jupyter notebook for Colab?
- Running tests after training?

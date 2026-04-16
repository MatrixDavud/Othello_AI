# 📦 Colab Upload Checklist

## Quick File List

Use this checklist to know exactly which files to upload to Google Colab.

---

## ✅ REQUIRED Files (Must Upload)

These files are essential for training:

### AI Module
```
ai/
├── __init__.py                 ✓ Package init (can be empty)
├── nn_model.py                 ✓ CORE: Neural network architecture
├── nn_train.py                 ✓ CORE: Training pipeline
├── nn_evaluate.py              ✓ Evaluation function
├── nn_utils.py                 ✓ Board ↔ tensor conversion
└── minimax.py                  ✓ CORE: Minimax for data generation
```

### Game Module
```
game/
├── __init__.py                 ✓ Package init (can be empty)
├── game_wrapper.py             ✓ CORE: Board state management
└── reversi_logic.py            ✓ Core game logic
```

---

## 🎯 Quick Upload Steps

### Option 1: Upload Folder (Easy)
```bash
# 1. Zip your project locally
zip -r Othello_AI.zip ai/ game/

# 2. In Colab (first cell):
from google.colab import files
files.upload()  # Upload Othello_AI.zip

# 3. Unzip in Colab:
!unzip Othello_AI.zip
```

### Option 2: Individual Files
```python
# In Colab, upload files one by one using:
from google.colab import files
files.upload()

# Then organize as shown above
```

### Option 3: From GitHub
```python
# If your code is on GitHub:
!git clone https://github.com/yourname/Othello_AI.git
%cd Othello_AI
```

---

## ❌ DON'T UPLOAD (Not Needed)

These are not needed for Colab training:

```
ui/                     ← GUI code (not used in training)
main.py                 ← Demo code (not used in training)
quick_start_nn.py       ← Development script (not used in training)
README files            ← Documentation (optional)
VERIFICATION_REPORT.md  ← Documentation (optional)
test_nn_system.py       ← Testing script (optional)
```

---

## 🚀 Three Ways to Train on Colab

### Method 1: Copy-Paste (Simplest) ⭐
1. Upload your files (see above)
2. Copy entire content of `colab_training.py` 
3. Paste into a Colab cell
4. Run

**Time**: 5 minutes setup

### Method 2: Jupyter Notebook Import
1. Upload files
2. Create new notebook
3. Import the training script:
```python
import sys
sys.path.insert(0, '/content/Othello_AI')

from colab_training import *
# All cells run
```

### Method 3: Full Project Download
1. Download entire project as zip
2. Upload to Colab
3. Unzip in Colab:
```bash
!unzip Othello_AI.zip
```

---

## 📊 File Sizes (Reference)

| File | Size | Purpose |
|------|------|---------|
| nn_model.py | ~4 KB | Architecture |
| nn_train.py | ~12 KB | Training logic |
| nn_utils.py | ~2 KB | Utilities |
| nn_evaluate.py | ~3 KB | Evaluation |
| minimax.py | ~8 KB | Data generation |
| game_wrapper.py | ~5 KB | Board management |
| reversi_logic.py | ~10 KB | Game rules |
| colab_training.py | ~8 KB | Full training script |

**Total: ~50 KB** (very small, quick upload)

---

## ✨ Recommended Setup

Create this folder structure in Colab:

```
/content/
├── Othello_AI/           ← Your project folder
│   ├── ai/
│   │   ├── __init__.py
│   │   ├── nn_model.py
│   │   ├── nn_train.py
│   │   ├── nn_evaluate.py
│   │   ├── nn_utils.py
│   │   └── minimax.py
│   ├── game/
│   │   ├── __init__.py
│   │   ├── game_wrapper.py
│   │   └── reversi_logic.py
│   └── colab_training.py  ← Our script (copy from local)
└── drive/                ← Google Drive (auto, for saving)
    └── MyDrive/
        └── Othello_AI_Models/  ← Where your model saves
```

---

## 🎯 Copy-Paste Ready Content

### For Immediate Colab Usage

**File 1 to paste**: `colab_training.py` - Everything in one file!
**Configuration**: Change line ~95 for fast/standard/premium

---

## 📝 Checklist Before Training

- [ ] Uploaded all AI files (nn_*.py, minimax.py)
- [ ] Uploaded all game files (game_wrapper.py, reversi_logic.py)
- [ ] Created __init__.py files in ai/ and game/ folders
- [ ] Copied colab_training.py (or COLAB_TRAINING_GUIDE.md template)
- [ ] Google Drive mounted in first cell
- [ ] GPU verified (should show T4)
- [ ] CONFIG set to desired level (fast/standard/premium)
- [ ] Ready to run!

---

## ⚡ T4 Training Times

With T4 GPU:
- **Fast config** (30 games, depth 3): ~30 minutes
- **Standard config** (50 games, depth 4): ~1 hour
- **Premium config** (100 games, depth 4): ~2.5 hours

---

## 💾 Output Files

After training completes, these files save to Google Drive:
```
MyDrive/Othello_AI_Models/
├── othello_model_t4_standard.pth   ← Your trained model
├── training_history_standard.json  ← Metrics
└── training_plot_standard.png      ← Loss curves
```

Download, copy back to local machine:
```bash
cp ~/Downloads/othello_model_t4_standard.pth ai/othello_model.pth
```

---

## 🆘 Troubleshooting

| Problem | Solution |
|---------|----------|
| "Module not found: ai" | Check folder structure, run from `/content/Othello_AI` |
| "No GPU detected" | Switch runtime: Runtime → Change runtime type → T4 GPU |
| "Out of memory" | Use "fast" config instead of "premium" |
| "Training too slow" | Check GPU: `!nvidia-smi` |
| "Can't find Google Drive" | Run `drive.mount('/content/drive')` first |

---

**Ready? Start with option 1 (zip upload) for easiest setup! 🚀**

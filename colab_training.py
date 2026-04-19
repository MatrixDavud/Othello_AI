#!/usr/bin/env python3
"""
colab_training_setup.py
------------------------
One-file Colab training setup.

This script contains everything you need to train on Google Colab.
Copy it to a Colab cell and run.

Make sure you've already:
1. Uploaded your Othello_AI folder (or zip)
2. Unzipped it if needed: !unzip Othello_AI.zip
"""

# ============================================================================
# CELL 1: Mount Drive & Check GPU
# ============================================================================

from google.colab import drive
import torch
import os
import sys

# Mount Google Drive
drive.mount('/content/drive')

# Check GPU
print("="*70)
print("ENVIRONMENT SETUP")
print("="*70)
print(f"PyTorch version: {torch.__version__}")
print(f"GPU available: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    device_name = torch.cuda.get_device_name(0)
    vram = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"GPU: {device_name}")
    print(f"VRAM: {vram:.2f} GB")
else:
    print("WARNING: No GPU detected!")

# ============================================================================
# CELL 2: Configure Project Path
# ============================================================================

# Change to your project directory
PROJECT_DIR = '/content/Othello_AI'  # Adjust if needed
os.chdir(PROJECT_DIR)
sys.path.insert(0, PROJECT_DIR)

print(f"\nWorking directory: {os.getcwd()}")
print("Files in current directory:")
for item in os.listdir('.')[:10]:
    print(f"  - {item}")

# ============================================================================
# CELL 3: Import Modules & Configure Training
# ============================================================================

from ai.nn_model import OthelloNet, create_model
from ai.nn_train import (
    generate_training_data, train_model, save_model,
)
from ai.nn_utils import batch_boards_to_tensor

print("\n" + "="*70)
print("TRAINING CONFIGURATION")
print("="*70)

# ─────────────────────────────────────────────────────────────────────────
# CHOOSE YOUR CONFIGURATION HERE
# ─────────────────────────────────────────────────────────────────────────

CONFIG_NAME = "standard"  # Change to: "fast", "standard", or "premium"

CONFIGS = {
    "fast": {
        "num_games": 30,
        "depth": 3,
        "epochs": 100,
        "batch_size": 64,
        "description": "Fast training (~30 min, good quality)"
    },
    "standard": {
        "num_games": 50,
        "depth": 4,
        "epochs": 100,
        "batch_size": 64,
        "description": "Standard training (~1 hour, very good quality)"
    },
    "premium": {
        "num_games": 100,
        "depth": 4,
        "epochs": 150,
        "batch_size": 128,
        "description": "Premium training (~2.5 hours, excellent quality)"
    },
}

CONFIG = CONFIGS[CONFIG_NAME]
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

print(f"\n✓ Configuration: {CONFIG_NAME}")
print(f"  {CONFIG['description']}")
print(f"\nParameters:")
print(f"  - Num games: {CONFIG['num_games']}")
print(f"  - Search depth: {CONFIG['depth']}")
print(f"  - Epochs: {CONFIG['epochs']}")
print(f"  - Batch size: {CONFIG['batch_size']}")
print(f"  - Device: {DEVICE.upper()}")
print(f"\n✓ Automatic score normalization: ENABLED")
print(f"  Scores will be normalized to [-1, 1] range for proper training")

# ============================================================================
# CELL 4: Generate Training Data
# ============================================================================

print("\n" + "="*70)
print("GENERATING TRAINING DATA")
print("="*70)
print()

boards, scores = generate_training_data(
    num_games=CONFIG['num_games'],
    depth=CONFIG['depth'],
    max_positions_per_game=100  # ← Increased to capture more positions
)

print(f"\n✓ Training data generated: {len(boards)} board positions")

# ============================================================================
# CELL 5: Train Model
# ============================================================================

print("\n" + "="*70)
print("TRAINING NEURAL NETWORK")
print("="*70)
print()

model, train_losses, val_losses = train_model(
    boards,
    scores,
    epochs=CONFIG['epochs'],
    batch_size=CONFIG['batch_size'],
    learning_rate=0.001,
    device=DEVICE,
    validation_split=0.1,
    checkpoint_dir='ai/checkpoints',
    checkpoint_interval=10,
    resume=False
)

print("\n✓ Training complete!")

# ============================================================================
# CELL 6: Save & Evaluate
# ============================================================================

print("\n" + "="*70)
print("SAVING MODEL")
print("="*70)

# Create save directory
SAVE_DIR = '/content/drive/MyDrive/Othello_AI_Models'
os.makedirs(SAVE_DIR, exist_ok=True)

# Save model
model_path = f'{SAVE_DIR}/othello_model_t4_{CONFIG_NAME}.pth'
save_model(model, filepath=model_path)

# Save training history
import json
history = {
    "config_name": CONFIG_NAME,
    "config": {k: v for k, v in CONFIG.items() if k != 'description'},
    "device": DEVICE,
    "final_train_loss": float(train_losses[-1]),
    "final_val_loss": float(val_losses[-1]),
    "num_epochs_completed": len(train_losses),
}

history_path = f'{SAVE_DIR}/training_history_{CONFIG_NAME}.json'
with open(history_path, 'w') as f:
    json.dump(history, f, indent=2)

print(f"\n✓ Model saved:")
print(f"  {model_path}")
print(f"\n✓ History saved:")
print(f"  {history_path}")

# ============================================================================
# CELL 7: Visualize Training (Optional)
# ============================================================================

import matplotlib.pyplot as plt

print("\n" + "="*70)
print("TRAINING RESULTS")
print("="*70)

# Print summary
print(f"\nConfiguration: {CONFIG_NAME}")
print(f"Epochs trained: {len(train_losses)}")
print(f"Initial train loss: {train_losses[0]:.6f}")
print(f"Final train loss: {train_losses[-1]:.6f}")
print(f"Initial val loss: {val_losses[0]:.6f}")
print(f"Final val loss: {val_losses[-1]:.6f}")
print(f"Loss reduction: {((train_losses[0] - train_losses[-1]) / train_losses[0] * 100):.1f}%")

# Plot
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4))

# Loss curves
ax1.plot(train_losses, label='Training Loss', linewidth=2)
ax1.plot(val_losses, label='Validation Loss', linewidth=2)
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Loss (MSE)')
ax1.set_title(f'Training Progress - {CONFIG_NAME.upper()}')
ax1.legend()
ax1.grid(True, alpha=0.3)

# Loss reduction
reductions = [(train_losses[0] - train_losses[i]) / train_losses[0] * 100 
              for i in range(len(train_losses))]
ax2.plot(reductions, linewidth=2, color='green')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Loss Reduction (%)')
ax2.set_title('Training Improvement')
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(f'{SAVE_DIR}/training_plot_{CONFIG_NAME}.png', dpi=150)
plt.show()

print(f"\n✓ Plot saved: {SAVE_DIR}/training_plot_{CONFIG_NAME}.png")

# ============================================================================
# CELL 8: Final Instructions
# ============================================================================

print("\n" + "="*70)
print("✓ TRAINING COMPLETE!")
print("="*70)

print(f"""
Next steps:

1. ✓ Model trained and saved to Google Drive
   Location: {SAVE_DIR}
   
2. Download your model:
   - Open Google Drive
   - Navigate to: My Drive > Othello_AI_Models
   - Download: othello_model_t4_{CONFIG_NAME}.pth

3. Copy model back to your local project:
   cp ~/Downloads/othello_model_t4_{CONFIG_NAME}.pth ai/othello_model.pth

4. Test your trained model:
   python quick_start_nn.py

5. Play with your new AI:
   python main.py
   
Files available for download:
  - othello_model_t4_{CONFIG_NAME}.pth (your trained model)
  - training_history_{CONFIG_NAME}.json (training metrics)
  - training_plot_{CONFIG_NAME}.png (loss curves)
  - ai/checkpoints/ (if you want to resume later)

Your model is now stronger thanks to T4 training! 🚀
""")

print("="*70)

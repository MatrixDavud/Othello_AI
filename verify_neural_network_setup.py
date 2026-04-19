#!/usr/bin/env python3
"""
verify_neural_network_setup.py
------------------------------
Quick verification script to check if everything is ready for training.

Run: python verify_neural_network_setup.py
"""

import os
import sys
from pathlib import Path

def check_files():
    """Check if all required files exist."""
    print("🔍 Checking required files...")
    print()
    
    required_files = {
        'ai/nn_model.py': 'Neural network architecture',
        'ai/nn_train.py': 'Training pipeline with checkpointing',
        'ai/nn_evaluate.py': 'Model evaluation function',
        'ai/nn_utils.py': 'Board/tensor utilities',
        'ai/nn_minimax.py': 'Minimax with NN evaluator',
        'train_neural_network.py': 'Main training script (NEW)',
        'NEURAL_NETWORK_TRAINING_GUIDE.md': 'Training documentation',
    }
    
    all_exist = True
    for filepath, description in required_files.items():
        exists = Path(filepath).exists()
        status = "✓" if exists else "✗"
        print(f"{status} {filepath:40} - {description}")
        if not exists:
            all_exist = False
    
    print()
    return all_exist

def check_directories():
    """Check directory structure."""
    print("📁 Checking directories...")
    print()
    
    required_dirs = {
        'ai': 'AI module',
        'game': 'Game logic',
        'ui': 'UI components',
    }
    
    all_exist = True
    for dirname, description in required_dirs.items():
        exists = Path(dirname).is_dir()
        status = "✓" if exists else "✗"
        print(f"{status} {dirname:40} - {description}")
        if not exists:
            all_exist = False
    
    print()
    return all_exist

def check_imports():
    """Check if key imports work."""
    print("📦 Checking imports...")
    print()
    
    imports = {
        'torch': 'PyTorch',
        'numpy': 'NumPy',
        'game.game_wrapper': 'Game wrapper',
        'ai.minimax': 'Minimax module',
    }
    
    all_work = True
    for module, name in imports.items():
        try:
            __import__(module)
            print(f"✓ {module:30} - {name}")
        except ImportError as e:
            print(f"✗ {module:30} - {name} (not installed)")
            all_work = False
    
    print()
    return all_work

def check_torch_setup():
    """Check PyTorch setup."""
    print("⚡ Checking PyTorch setup...")
    print()
    
    try:
        import torch
        
        print(f"✓ PyTorch version: {torch.__version__}")
        
        cuda_available = torch.cuda.is_available()
        if cuda_available:
            device_count = torch.cuda.device_count()
            device_name = torch.cuda.get_device_name(0)
            print(f"✓ CUDA available: Yes")
            print(f"  - Device count: {device_count}")
            print(f"  - Device: {device_name}")
        else:
            print(f"✓ CUDA available: No (will use CPU)")
        
        print()
        return True
    except ImportError:
        print("✗ PyTorch not installed")
        print("  Install with: pip install torch")
        print()
        return False

def main():
    print("=" * 70)
    print("Neural Network Setup Verification")
    print("=" * 70)
    print()
    
    files_ok = check_files()
    dirs_ok = check_directories()
    imports_ok = check_imports()
    torch_ok = check_torch_setup()
    
    print("=" * 70)
    print("Summary")
    print("=" * 70)
    print()
    
    status_checks = [
        ("Files", files_ok),
        ("Directories", dirs_ok),
        ("Imports (except torch)", imports_ok and torch_ok),
        ("PyTorch", torch_ok),
    ]
    
    all_ok = all(ok for _, ok in status_checks)
    
    for name, ok in status_checks:
        symbol = "✓" if ok else "✗"
        print(f"{symbol} {name:30} {'Ready' if ok else 'Missing'}")
    
    print()
    
    if all_ok:
        print("✓ All checks passed! Ready to train.")
        print()
        print("Start training with:")
        print("  python train_neural_network.py")
        return 0
    else:
        print("✗ Some checks failed. Please fix the issues:")
        print()
        if not torch_ok:
            print("  1. Install PyTorch:")
            print("     pip install torch")
            print()
        print("  2. Then run verification again:")
        print("     python verify_neural_network_setup.py")
        return 1

if __name__ == '__main__':
    sys.exit(main())

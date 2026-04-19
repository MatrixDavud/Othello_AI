#!/usr/bin/env python3
"""
train_neural_network.py
-----------------------
Main training script with automatic interruption recovery.

This script:
  1. Trains the neural network for board evaluation
  2. Saves checkpoints every 5 epochs
  3. Can resume from checkpoints if interrupted
  4. Provides clear progress and status information

Usage:
  python train_neural_network.py                 # Start fresh training
  python train_neural_network.py --resume        # Resume from checkpoint
  python train_neural_network.py --help          # Show all options
"""

import os
import sys
import argparse
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

import torch
from ai.nn_train import main as train_main


def setup_environment():
    """Check and display environment information."""
    print("=" * 70)
    print("Neural Network Training Environment")
    print("=" * 70)
    print()

    # Check Python version
    py_version = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    print(f"✓ Python version: {py_version}")

    # Check PyTorch
    torch_version = torch.__version__
    print(f"✓ PyTorch version: {torch_version}")

    # Check CUDA
    cuda_available = torch.cuda.is_available()
    if cuda_available:
        cuda_version = torch.version.cuda
        device_count = torch.cuda.device_count()
        device_name = torch.cuda.get_device_name(0)
        print(f"✓ CUDA available: Yes (v{cuda_version})")
        print(f"  - Device count: {device_count}")
        print(f"  - Device: {device_name}")
    else:
        print(f"✓ CUDA available: No (will use CPU)")

    print()
    return "cuda" if cuda_available else "cpu"


def check_training_data():
    """Check if training data exists."""
    checkpoint_dir = Path('ai/checkpoints')
    model_path = Path('ai/othello_model.pth')

    print("=" * 70)
    print("Training State")
    print("=" * 70)
    print()

    if checkpoint_dir.exists():
        checkpoints = list(checkpoint_dir.glob('checkpoint_epoch_*.pt'))
        if checkpoints:
            checkpoints.sort()
            latest = checkpoints[-1]
            print(f"✓ Checkpoints found: {len(checkpoints)} checkpoint(s)")
            print(f"  - Latest: {latest.name}")

            # Try to load metadata
            metadata_path = checkpoint_dir / 'checkpoint_metadata.json'
            if metadata_path.exists():
                import json
                with open(metadata_path) as f:
                    metadata = json.load(f)
                print(f"  - Latest epoch: {metadata.get('latest_epoch', 'unknown')}")
                print(f"  - Latest train loss: {metadata.get('latest_train_loss', 'unknown'):.6f}")
                print(f"  - Latest val loss: {metadata.get('latest_val_loss', 'unknown'):.6f}")
        else:
            print("✓ Checkpoint directory exists but is empty")
    else:
        print("- No checkpoints found (will start from scratch)")

    if model_path.exists():
        size_mb = model_path.stat().st_size / (1024 ** 2)
        print(f"✓ Final model found: {model_path} ({size_mb:.2f} MB)")
    else:
        print("- No final model found yet")

    print()


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Train neural network for Reversi evaluation with automatic recovery',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python train_neural_network.py                     # Start training
  python train_neural_network.py --resume             # Resume from checkpoint
  python train_neural_network.py --epochs 100        # Train for 100 epochs
  python train_neural_network.py --resume --epochs 100  # Resume for 100 epochs
        """
    )

    parser.add_argument(
        '--resume',
        action='store_true',
        help='Resume training from the most recent checkpoint'
    )
    parser.add_argument(
        '--num-games',
        type=int,
        default=10,
        help='Number of games for training data generation (default: 10)'
    )
    parser.add_argument(
        '--depth',
        type=int,
        default=3,
        help='Minimax search depth for data generation (default: 3)'
    )
    parser.add_argument(
        '--epochs',
        type=int,
        default=50,
        help='Number of training epochs (default: 50)'
    )
    parser.add_argument(
        '--skip-checks',
        action='store_true',
        help='Skip environment checks and proceed with training'
    )

    args = parser.parse_args()

    # Setup and display environment
    if not args.skip_checks:
        device = setup_environment()
        check_training_data()

        print("=" * 70)
        print("Training Configuration")
        print("=" * 70)
        print(f"Device: {device}")
        print(f"Games: {args.num_games}")
        print(f"Depth: {args.depth}")
        print(f"Epochs: {args.epochs}")
        print(f"Resume from checkpoint: {'Yes' if args.resume else 'No'}")
        print(f"Checkpoint interval: 5 epochs")
        print()

        # Confirm before training
        if not args.resume:
            confirmation = input("Ready to start training? (yes/no): ").strip().lower()
            if confirmation != 'yes':
                print("Training cancelled.")
                return
        print()

    # Start training
    try:
        print("=" * 70)
        print("Starting training...")
        print("=" * 70)
        print()

        train_main(
            resume=args.resume,
            num_games=args.num_games,
            depth=args.depth,
            epochs=args.epochs
        )

        print()
        print("=" * 70)
        print("✓ Training completed successfully!")
        print("=" * 70)
        print()
        print("Next steps:")
        print("  - View model at: ai/othello_model.pth")
        print("  - View checkpoints at: ai/checkpoints/")
        print("  - Test the model: python quick_start_nn.py")

    except KeyboardInterrupt:
        print()
        print("=" * 70)
        print("⚠ Training interrupted (Ctrl+C)")
        print("=" * 70)
        print()
        print("Your progress has been saved in checkpoints!")
        print("Resume training with: python train_neural_network.py --resume")
        sys.exit(1)

    except Exception as e:
        print()
        print("=" * 70)
        print("✗ Training failed with error:")
        print("=" * 70)
        print(str(e))
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()

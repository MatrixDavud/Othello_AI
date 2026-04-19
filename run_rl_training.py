"""End-to-end RL training script.

Orchestrates RL pipeline: load model, configure parameters, run training
with self-play, evaluate, and save results.

Usage: python run_rl_training.py [--config {default,fast,aggressive,gpu}] [--epochs NUM] [--device {cpu,cuda}] [--resume]
"""

import argparse
import sys
import torch

from ai.rl_config import (
    RLConfig, get_default_config, get_fast_config,
    get_aggressive_config, get_gpu_config
)
from ai.rl_train import RLTrainer
from ai.rl_evaluate import RLEvaluator, print_evaluation_report


def parse_arguments():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Reinforcement Learning Training for Othello AI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Default RL training (CPU, 10 games/epoch, 100 epochs)
  python run_rl_training.py
  
  # Fast training on CPU
  python run_rl_training.py --config fast --epochs 50
  
  # Aggressive exploration (discover more diverse strategies)
  python run_rl_training.py --config aggressive --epochs 150
  
  # GPU training with acceleration
  python run_rl_training.py --config gpu --epochs 200
  
  # Resume from checkpoint
  python run_rl_training.py --resume
  
  # Custom settings
  python run_rl_training.py --epochs 100 --games-per-epoch 20 --device cuda
        """
    )
    
    parser.add_argument(
        '--config',
        choices=['default', 'fast', 'aggressive', 'gpu'],
        default='default',
        help='Use preset configuration (default: default)'
    )
    
    parser.add_argument(
        '--epochs',
        type=int,
        default=None,
        help='Override number of epochs (default: use config value)'
    )
    
    parser.add_argument(
        '--games-per-epoch',
        type=int,
        default=None,
        help='Override self-play games per epoch'
    )
    
    parser.add_argument(
        '--opponent-depth',
        type=int,
        default=None,
        help='Minimax depth for opponent during self-play'
    )
    
    parser.add_argument(
        '--temperature',
        type=float,
        default=None,
        help='Exploration temperature (0=deterministic, >1=random)'
    )
    
    parser.add_argument(
        '--device',
        choices=['cpu', 'cuda'],
        default=None,
        help='PyTorch device (default: auto-detect)'
    )
    
    parser.add_argument(
        '--resume',
        action='store_true',
        help='Resume from best checkpoint if available'
    )
    
    parser.add_argument(
        '--evaluate',
        type=int,
        default=None,
        help='Run evaluation games after training (e.g., --evaluate 5)'
    )
    
    parser.add_argument(
        '--no-gpu',
        action='store_true',
        help='Force CPU training even if GPU available'
    )
    
    return parser.parse_args()


def get_config(args) -> RLConfig:
    """Create RLConfig from command-line arguments."""
    
    # Start with preset
    if args.config == 'default':
        config = get_default_config()
    elif args.config == 'fast':
        config = get_fast_config()
    elif args.config == 'aggressive':
        config = get_aggressive_config()
    elif args.config == 'gpu':
        config = get_gpu_config()
    else:
        config = get_default_config()
    
    # Override with command-line arguments
    if args.epochs is not None:
        config.epochs = args.epochs
    
    if args.games_per_epoch is not None:
        config.num_self_play_games = args.games_per_epoch
    
    if args.opponent_depth is not None:
        config.opponent_depth = args.opponent_depth
    
    if args.temperature is not None:
        config.exploration_temperature = args.temperature
    
    # Handle device
    if args.no_gpu:
        config.device = 'cpu'
    elif args.device is not None:
        config.device = args.device
    else:
        # Auto-detect
        config.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    return config


def print_banner(config: RLConfig):
    """Print training banner."""
    print("\n")
    print("╔" + "═" * 68 + "╗")
    print("║" + " " * 15 + "REINFORCEMENT LEARNING TRAINING" + " " * 22 + "║")
    print("║" + " " * 18 + "Othello AI Neural Network" + " " * 25 + "║")
    print("╚" + "═" * 68 + "╝")
    print()
    print(config)
    print()


def main():
    """Run complete RL training pipeline."""
    
    args = parse_arguments()
    config = get_config(args)
    
    print_banner(config)
    
    # =========================================================================
    # TRAINING
    # =========================================================================
    print("\nStarting RL training...")
    print("-" * 70)
    
    trainer = RLTrainer(config)
    
    try:
        trainer.train(num_epochs=config.epochs)
    except KeyboardInterrupt:
        print("\n\n⚠️  Training interrupted by user")
        print("Last checkpoint has been saved.")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n❌ Training failed with error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    # =========================================================================
    # EVALUATION
    # =========================================================================
    if args.evaluate and args.evaluate > 0:
        print("\n" + "="*70)
        print("EVALUATION")
        print("="*70 + "\n")
        
        evaluator = RLEvaluator(trainer.model, device=config.device)
        
        # Evaluate accuracy
        print("1. Evaluating position evaluation accuracy...")
        accuracy_metrics = evaluator.evaluate_accuracy(
            test_positions=None,
            num_samples=100
        )
        
        # Evaluate performance vs different depths
        print("\n2. Evaluating performance vs Minimax...")
        perf_depth_3 = evaluator.evaluate_against_opponent(
            num_games=args.evaluate,
            opponent_depth=3
        )
        print()
        perf_depth_5 = evaluator.evaluate_against_opponent(
            num_games=args.evaluate,
            opponent_depth=5
        )
        
        # Evaluate endgame
        print("\n3. Evaluating endgame performance...")
        endgame_metrics = evaluator.evaluate_endgame_performance(
            num_games=3
        )
        
        # Print report
        final_metrics = {
            'accuracy': accuracy_metrics,
            'performance_depth_3': perf_depth_3,
            'performance_depth_5': perf_depth_5,
            'endgame': endgame_metrics,
        }
        
        print_evaluation_report(
            epochs_data=trainer.history.to_dict(),
            final_metrics=final_metrics
        )
    
    # =========================================================================
    # COMPLETION
    # =========================================================================
    print("\n" + "="*70)
    print("✅ RL TRAINING COMPLETE")
    print("="*70)
    print(f"\nBest checkpoint: {config.checkpoint_dir}/best_checkpoint.pt")
    print(f"Training config: {config.checkpoint_dir}/rl_config.json")
    print("\nNext steps:")
    print("  1. Resume training:  python run_rl_training.py --resume")
    print("  2. Evaluate model:   python run_rl_training.py --evaluate 10 --resume")
    print("  3. Play vs NN:       See reversi_gui.py for interactive testing")


if __name__ == '__main__':
    main()

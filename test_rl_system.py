"""
test_rl_system.py
-----------------
Validation tests for the RL system implementation.

Run with:
    python test_rl_system.py
"""

import sys
import traceback
from typing import List, Tuple


class TestResult:
    def __init__(self, name: str):
        self.name = name
        self.passed = False
        self.error = None
    
    def success(self):
        self.passed = True
    
    def fail(self, error: str):
        self.passed = False
        self.error = error
    
    def __str__(self):
        status = "✓ PASS" if self.passed else "✗ FAIL"
        result = f"{status:8} | {self.name}"
        if self.error:
            result += f"\n         | Error: {self.error}"
        return result


def test_imports() -> TestResult:
    """Test that all RL modules can be imported."""
    result = TestResult("Import RL modules")
    
    try:
        from ai.rl_config import RLConfig, get_default_config
        from ai.rl_position_cache import PositionCache, VectorizedPositionEvaluator
        from ai.rl_self_play import SelfPlayGenerator, GameRecord, GameResult
        from ai.rl_train import RLTrainer, RLTrainingHistory
        from ai.rl_evaluate import RLEvaluator, print_evaluation_report
        result.success()
    except ImportError as e:
        result.fail(f"Import error: {e}")
    except Exception as e:
        result.fail(f"Unexpected error: {e}")
    
    return result


def test_config_creation() -> TestResult:
    """Test creating RL configurations."""
    result = TestResult("Create RL configs")
    
    try:
        from ai.rl_config import (
            get_default_config, get_fast_config,
            get_aggressive_config, get_gpu_config
        )
        
        configs = [
            get_default_config(),
            get_fast_config(),
            get_aggressive_config(),
        ]
        
        for config in configs:
            assert config.learning_rate > 0
            assert config.epochs > 0
            assert config.num_self_play_games > 0
        
        result.success()
    except Exception as e:
        result.fail(str(e))
    
    return result


def test_position_cache() -> TestResult:
    """Test LRU position cache."""
    result = TestResult("LRU position cache")
    
    try:
        from ai.rl_position_cache import PositionCache
        
        cache = PositionCache(max_size=10)
        
        # Create test board
        board1 = {(1, 1): 'W', (2, 2): 'B', (3, 3): 'W'}
        board2 = {(4, 4): 'B', (5, 5): 'W'}
        
        # Test put/get
        cache.put(board1, 0.5)
        assert cache.get(board1) == 0.5, "Cache get failed"
        
        # Test cache miss
        assert cache.get(board2) is None, "Should be cache miss"
        
        # Test cache hit rate
        cache.put(board2, 0.75)
        cache.get(board1)  # Cache hit
        cache.get(board2)  # Cache hit
        cache.get({(6, 6): 'W'})  # Cache miss
        
        hit_rate = cache.hit_rate()
        assert 0.4 < hit_rate < 0.8, f"Hit rate unexpected: {hit_rate}"
        
        result.success()
    except Exception as e:
        result.fail(str(e))
    
    return result


def test_self_play_generator() -> TestResult:
    """Test self-play game generation."""
    result = TestResult("Self-play game generation")
    
    try:
        from ai.nn_model import create_model
        from ai.rl_self_play import SelfPlayGenerator
        from ai.rl_config import RLConfig
        
        # Create minimal config
        config = RLConfig(
            num_self_play_games=1,
            epochs=1,
            opponent_depth=2,  # Quick for testing
            device='cpu'
        )
        
        # Create model
        model = create_model(device='cpu')
        
        # Create generator
        generator = SelfPlayGenerator(
            nn_model=model,
            config=config,
            nn_plays_white=True
        )
        
        # Play one game
        game = generator.play_game(temperature=0.5)
        
        assert game is not None, "Game result is None"
        assert game.num_moves > 0, "Game has no moves"
        assert len(game.records) > 0, "Game has no records"
        
        result.success()
    except Exception as e:
        result.fail(str(e))
        traceback.print_exc()
    
    return result


def test_rl_trainer_creation() -> TestResult:
    """Test creating RL trainer instance."""
    result = TestResult("RLTrainer instantiation")
    
    try:
        from ai.rl_config import RLConfig
        from ai.rl_train import RLTrainer
        
        config = RLConfig(
            epochs=2,
            num_self_play_games=1,
            opponent_depth=2,
            checkpoint_dir='/tmp/test_rl_checkpoints',
            device='cpu'
        )
        
        trainer = RLTrainer(config)
        
        assert trainer.model is not None, "Model not created"
        assert trainer.config is not None, "Config not set"
        
        result.success()
    except Exception as e:
        result.fail(str(e))
    
    return result


def test_rl_evaluator() -> TestResult:
    """Test RL evaluator."""
    result = TestResult("RLEvaluator creation")
    
    try:
        from ai.nn_model import create_model
        from ai.rl_evaluate import RLEvaluator
        
        model = create_model(device='cpu')
        evaluator = RLEvaluator(nn_model=model, device='cpu')
        
        assert evaluator.nn_model is not None
        assert evaluator.evaluator is not None
        
        result.success()
    except Exception as e:
        result.fail(str(e))
    
    return result


def test_model_creation() -> TestResult:
    """Test that NN model can be created and used."""
    result = TestResult("Neural network model")
    
    try:
        from ai.nn_model import create_model
        from ai.nn_utils import board_to_tensor
        from game.game_wrapper import get_initial_board
        import torch
        
        # Create model
        model = create_model(device='cpu')
        model.eval()
        
        # Get initial board
        board, _ = get_initial_board()
        
        # Convert to tensor
        board_tensor = board_to_tensor(board, device='cpu')
        board_tensor = board_tensor.unsqueeze(0)  # Add batch dimension
        
        # Forward pass
        with torch.no_grad():
            output = model(board_tensor)
        
        assert output.shape == (1, 1), f"Unexpected output shape: {output.shape}"
        assert -1 <= output.item() <= 1, f"Output out of range: {output.item()}"
        
        result.success()
    except Exception as e:
        result.fail(str(e))
    
    return result


def test_game_logic() -> TestResult:
    """Test that game logic works."""
    result = TestResult("Game logic integration")
    
    try:
        from game.game_wrapper import (
            get_initial_board, get_valid_moves, apply_move, is_game_over, opponent
        )
        
        board, player = get_initial_board()
        
        assert board is not None
        assert player in ['W', 'B']
        
        # Check initial valid moves
        moves = get_valid_moves(board, player)
        assert len(moves) > 0, "Initial position has no valid moves"
        
        # Make a move
        if moves:
            move = moves[0]
            new_board = apply_move(board, move, player)
            assert new_board is not None
        
        result.success()
    except Exception as e:
        result.fail(str(e))
    
    return result


def test_minimax() -> TestResult:
    """Test minimax evaluation and move selection."""
    result = TestResult("Minimax algorithm")
    
    try:
        from ai.minimax import (
            evaluate, get_best_move_for_player
        )
        from game.game_wrapper import get_initial_board
        
        board, player = get_initial_board()
        
        # Test evaluation
        score = evaluate(board)
        assert isinstance(score, (int, float)), "Evaluation not numeric"
        
        # Test move selection
        move = get_best_move_for_player(board, player, depth=2)
        assert move is not None or len(get_valid_moves(board, player)) == 0
        
        result.success()
    except Exception as e:
        result.fail(str(e))


def run_all_tests() -> Tuple[List[TestResult], int, int]:
    """Run all tests and return results."""
    tests = [
        test_imports,
        test_config_creation,
        test_position_cache,
        test_model_creation,
        test_game_logic,
        test_minimax,
        test_self_play_generator,
        test_rl_trainer_creation,
        test_rl_evaluator,
    ]
    
    results = []
    for test_func in tests:
        try:
            result = test_func()
            results.append(result)
        except Exception as e:
            result = TestResult(test_func.__name__)
            result.fail(f"Test crashed: {e}")
            results.append(result)
    
    passed = sum(1 for r in results if r.passed)
    total = len(results)
    
    return results, passed, total


def main():
    """Run test suite."""
    print("\n" + "="*70)
    print("REINFORCEMENT LEARNING SYSTEM - TEST SUITE")
    print("="*70 + "\n")
    
    results, passed, total = run_all_tests()
    
    print("Test Results:")
    print("-" * 70)
    for result in results:
        print(result)
    
    print("-" * 70)
    print(f"\nSummary: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n✅ All tests passed! RL system is ready to use.")
        print("\nNext steps:")
        print("  python quick_start_rl.py")
        print("  or")
        print("  python run_rl_training.py")
        return 0
    else:
        print(f"\n❌ {total - passed} test(s) failed. Please review errors above.")
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)

"""
Quick validation script to test the environment implementation.
"""

import sys
import numpy as np


def test_environment():
    """Test the custom environment implementation."""
    print("=" * 60)
    print("Environment Validation Test")
    print("=" * 60)
    
    try:
        # Import environment
        print("\n1. Importing environment...")
        from src.environment import CarRacingEnv
        print("   ✓ Import successful")
        
        # Create environment
        print("\n2. Creating environment instance...")
        env = CarRacingEnv(render_mode=None, num_rays=8, max_steps=100)
        print("   ✓ Environment created")
        print(f"   - Observation space: {env.observation_space}")
        print(f"   - Action space: {env.action_space}")
        
        # Test reset
        print("\n3. Testing reset...")
        obs, info = env.reset()
        print("   ✓ Reset successful")
        print(f"   - Observation shape: {obs.shape}")
        print(f"   - Observation dtype: {obs.dtype}")
        print(f"   - Observation sample: {obs[:3]}...")
        
        # Test step
        print("\n4. Testing step function...")
        for action_id, action_name in enumerate(["nothing", "accelerate", "brake", "left", "right"]):
            obs, reward, terminated, truncated, info = env.step(action_id)
            print(f"   ✓ Action {action_id} ({action_name}): reward={reward:.3f}")
        
        # Test episode
        print("\n5. Running short episode (50 steps)...")
        obs, info = env.reset()
        total_reward = 0
        for step in range(50):
            action = env.action_space.sample()  # Random action
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            if terminated or truncated:
                print(f"   Episode ended at step {step + 1}")
                break
        print(f"   ✓ Episode completed: total_reward={total_reward:.2f}")
        
        # Test gymnasium environment checker
        print("\n6. Running Gymnasium environment checker...")
        from gymnasium.utils.env_checker import check_env
        check_env(env, skip_render_check=True)
        print("   ✓ Environment passes all Gymnasium checks!")
        
        env.close()
        
        print("\n" + "=" * 60)
        print("✓ ALL TESTS PASSED")
        print("=" * 60)
        return True
        
    except Exception as e:
        print(f"\n✗ TEST FAILED: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def test_imports():
    """Test all required imports."""
    print("\n" + "=" * 60)
    print("Testing Required Dependencies")
    print("=" * 60)
    
    packages = [
        ('pygame', 'Pygame'),
        ('gymnasium', 'Gymnasium'),
        ('stable_baselines3', 'Stable-Baselines3'),
        ('torch', 'PyTorch'),
        ('numpy', 'NumPy'),
        ('matplotlib', 'Matplotlib'),
        ('yaml', 'PyYAML')
    ]
    
    all_passed = True
    for module_name, display_name in packages:
        try:
            __import__(module_name)
            print(f"✓ {display_name}")
        except ImportError:
            print(f"✗ {display_name} - NOT INSTALLED")
            all_passed = False
    
    print("=" * 60)
    return all_passed


if __name__ == "__main__":
    print("\n")
    print("╔" + "═" * 58 + "╗")
    print("║" + " " * 10 + "RL Self-Driving Car - Validation" + " " * 16 + "║")
    print("╚" + "═" * 58 + "╝")
    
    # Test imports first
    imports_ok = test_imports()
    
    if not imports_ok:
        print("\n⚠ Please install missing dependencies:")
        print("   pip install -r requirements.txt")
        sys.exit(1)
    
    # Test environment
    env_ok = test_environment()
    
    if env_ok:
        print("\n✓ Environment is ready for training!")
        print("  Run: python train.py")
        sys.exit(0)
    else:
        print("\n✗ Environment validation failed")
        sys.exit(1)

"""
Training script for PPO agent on the car racing environment.
"""

import os
import yaml
import json
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv
from src.environment import CarRacingEnv
import torch


class TrainingLogger(BaseCallback):
    """
    Callback for logging training progress.
    """
    
    def __init__(self, check_freq: int = 1000, log_dir: str = "results"):
        super(TrainingLogger, self).__init__()
        self.check_freq = check_freq
        self.log_dir = log_dir
        self.timesteps = []
        self.mean_rewards = []
        self.episode_rewards = []
        self.current_episode_reward = 0
        
        os.makedirs(log_dir, exist_ok=True)
    
    def _on_step(self) -> bool:
        """Called at each step of the environment."""
        # Track episode rewards
        if len(self.locals['rewards']) > 0:
            self.current_episode_reward += self.locals['rewards'][0]
        
        # Check if episode is done
        if len(self.locals['dones']) > 0 and self.locals['dones'][0]:
            self.episode_rewards.append(self.current_episode_reward)
            self.current_episode_reward = 0
        
        # Log period
        if self.num_timesteps % self.check_freq == 0:
            if len(self.episode_rewards) > 0:
                mean_reward = float(np.mean(self.episode_rewards[-100:]))  # Last 100 episodes
                self.timesteps.append(int(self.num_timesteps))
                self.mean_rewards.append(mean_reward)
                
                print(f"Timesteps: {self.num_timesteps}, "
                      f"Episodes: {len(self.episode_rewards)}, "
                      f"Mean Reward (last 100): {mean_reward:.2f}")
        
        return True
    
    def _on_training_end(self) -> None:
        """Called at the end of training."""
        # Save training log
        log_data = {
            'timesteps': [int(t) for t in self.timesteps],
            'mean_rewards': [float(r) for r in self.mean_rewards]
        }
        
        log_path = os.path.join(self.log_dir, 'training_log.json')
        with open(log_path, 'w') as f:
            json.dump(log_data, f, indent=2)
        
        print(f"Training log saved to {log_path}")
        
        # Generate reward curve plot
        self._plot_reward_curve()
    
    def _plot_reward_curve(self):
        """Generate and save reward curve plot."""
        if len(self.timesteps) == 0:
            print("No data to plot")
            return
        
        plt.figure(figsize=(10, 6))
        plt.plot(self.timesteps, self.mean_rewards, linewidth=2)
        plt.xlabel('Timesteps', fontsize=12)
        plt.ylabel('Mean Reward (Last 100 Episodes)', fontsize=12)
        plt.title('Training Progress: PPO Self-Driving Agent', fontsize=14)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        plot_path = os.path.join(self.log_dir, 'reward_curve.png')
        plt.savefig(plot_path, dpi=150)
        plt.close()
        
        print(f"Reward curve saved to {plot_path}")


def load_config(config_path: str = "config.yaml") -> dict:
    """
    Load configuration from YAML file.
    
    Args:
        config_path: Path to config file
        
    Returns:
        Configuration dictionary
    """
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        return config
    else:
        # Return default configuration
        return {
            'ppo_params': {
                'learning_rate': 0.0003,
                'n_steps': 2048,
                'batch_size': 64,
                'gamma': 0.99,
                'gae_lambda': 0.95,
                'clip_range': 0.2,
                'ent_coef': 0.01
            },
            'env_params': {
                'num_rays': 8,
                'max_steps_per_episode': 1000
            },
            'training': {
                'total_timesteps': 100000,
                'seed': 42
            }
        }


def train_agent():
    """Main training function."""
    print("=" * 60)
    print("RL Self-Driving Car - Training Script")
    print("=" * 60)
    
    # Load configuration
    config = load_config()
    print(f"\nConfiguration loaded:")
    print(f"  - Learning rate: {config['ppo_params']['learning_rate']}")
    print(f"  - Total timesteps: {config['training']['total_timesteps']}")
    print(f"  - Number of rays: {config['env_params']['num_rays']}")
    
    # Set random seed for reproducibility
    seed = config['training'].get('seed', 42)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    # Create directories
    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    
    # Create environment
    print("\nCreating environment...")
    track_file = "tracks/track_1.txt"
    env = CarRacingEnv(
        render_mode=None,
        num_rays=config['env_params']['num_rays'],
        max_steps=config['env_params']['max_steps_per_episode'],
        track_file=track_file if os.path.exists(track_file) else None
    )
    
    # Validate environment
    print("Validating environment with Gymnasium checker...")
    try:
        from gymnasium.utils.env_checker import check_env
        check_env(env, skip_render_check=True)
        print("✓ Environment validation passed!")
    except Exception as e:
        print(f"✗ Environment validation warning: {e}")
    
    # Create PPO model
    print("\nInitializing PPO agent...")
    model = PPO(
        'MlpPolicy',
        env,
        learning_rate=config['ppo_params']['learning_rate'],
        n_steps=config['ppo_params']['n_steps'],
        batch_size=config['ppo_params']['batch_size'],
        gamma=config['ppo_params']['gamma'],
        gae_lambda=config['ppo_params']['gae_lambda'],
        clip_range=config['ppo_params']['clip_range'],
        ent_coef=config['ppo_params']['ent_coef'],
        verbose=1,
        seed=seed,
        device='cpu'
    )
    
    print(f"Model architecture:")
    print(f"  - Policy: MLP (Multi-Layer Perceptron)")
    print(f"  - Observation space: {env.observation_space}")
    print(f"  - Action space: {env.action_space}")
    
    # Create callback for logging
    logger = TrainingLogger(check_freq=1000, log_dir="results")
    
    # Train the model
    print("\n" + "=" * 60)
    print("Starting training...")
    print("=" * 60 + "\n")
    
    try:
        model.learn(
            total_timesteps=config['training']['total_timesteps'],
            callback=logger,
            progress_bar=True
        )
        
        # Save the model
        model_path = "models/ppo_car_agent"
        model.save(model_path)
        print(f"\n✓ Model saved to {model_path}.zip")
        
        print("\n" + "=" * 60)
        print("Training completed successfully!")
        print("=" * 60)
        
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user.")
        # Save model anyway
        model_path = "models/ppo_car_agent"
        model.save(model_path)
        print(f"Model saved to {model_path}.zip")
    
    finally:
        env.close()


if __name__ == "__main__":
    train_agent()

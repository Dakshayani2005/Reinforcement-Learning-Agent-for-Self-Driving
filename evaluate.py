"""
Evaluation script for trained PPO agent.
"""

import os
import numpy as np
from stable_baselines3 import PPO
from src.environment import CarRacingEnv


def evaluate_agent(model_path: str = "models/ppo_car_agent.zip",
                   n_episodes: int = 20,
                   render: bool = False):
    """
    Evaluate the trained agent.
    
    Args:
        model_path: Path to saved model
        n_episodes: Number of episodes to evaluate
        render: Whether to render the environment
    """
    print("=" * 60)
    print("RL Self-Driving Car - Evaluation Script")
    print("=" * 60)
    
    # Check if model exists
    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}")
        print("Please train the model first using train.py")
        return
    
    # Load the trained model
    print(f"\nLoading model from {model_path}...")
    model = PPO.load(model_path)
    print("✓ Model loaded successfully")
    
    # Create environment
    print("\nCreating environment...")
    track_file = "tracks/track_1.txt"
    env = CarRacingEnv(
        render_mode="human" if render else None,
        num_rays=8,
        max_steps=1000,
        track_file=track_file if os.path.exists(track_file) else None
    )
    
    # Run evaluation episodes
    print(f"\nRunning {n_episodes} evaluation episodes...")
    print("-" * 60)
    
    episode_rewards = []
    episode_lengths = []
    checkpoints_per_episode = []
    
    for episode in range(n_episodes):
        obs, info = env.reset()
        episode_reward = 0
        episode_length = 0
        done = False
        
        while not done:
            # Get action from model
            action, _states = model.predict(obs, deterministic=True)
            
            # Take step in environment
            obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            episode_length += 1
            
            done = terminated or truncated
            
            if render:
                env.render()
        
        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)
        checkpoints_per_episode.append(info.get('checkpoints', 0))
        
        print(f"Episode {episode + 1:3d}: Reward = {episode_reward:7.2f}, "
              f"Length = {episode_length:4d}, "
              f"Checkpoints = {info.get('checkpoints', 0)}")
    
    # Calculate statistics
    mean_reward = np.mean(episode_rewards)
    std_reward = np.std(episode_rewards)
    mean_length = np.mean(episode_lengths)
    mean_checkpoints = np.mean(checkpoints_per_episode)
    
    # Print summary
    print("-" * 60)
    print("\nEvaluation Summary:")
    print("=" * 60)
    print(f"Mean Reward: {mean_reward:.2f}")
    print(f"Std Reward: {std_reward:.2f}")
    print(f"Mean Episode Length: {mean_length:.2f}")
    print(f"Mean Checkpoints Collected: {mean_checkpoints:.2f}")
    print("=" * 60)
    
    env.close()
    
    return mean_reward, std_reward


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Evaluate trained PPO agent")
    parser.add_argument("--model", type=str, default="models/ppo_car_agent.zip",
                       help="Path to trained model")
    parser.add_argument("--episodes", type=int, default=20,
                       help="Number of evaluation episodes")
    parser.add_argument("--render", action="store_true",
                       help="Render the environment during evaluation")
    
    args = parser.parse_args()
    
    evaluate_agent(args.model, args.episodes, args.render)

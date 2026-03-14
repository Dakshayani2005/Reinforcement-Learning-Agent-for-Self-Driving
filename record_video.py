"""
Script to record video demonstration of trained agent.
"""

import os
import numpy as np
from stable_baselines3 import PPO
from gymnasium.wrappers import RecordVideo
from src.environment import CarRacingEnv


def record_agent_video(model_path: str = "models/ppo_car_agent.zip",
                       output_dir: str = "results",
                       n_episodes: int = 3):
    """
    Record video of the trained agent.
    
    Args:
        model_path: Path to saved model
        output_dir: Directory to save video
        n_episodes: Number of episodes to record
    """
    print("=" * 60)
    print("RL Self-Driving Car - Video Recording Script")
    print("=" * 60)
    
    # Check if model exists
    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}")
        print("Please train the model first using train.py")
        return
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Load the trained model
    print(f"\nLoading model from {model_path}...")
    model = PPO.load(model_path)
    print("✓ Model loaded successfully")
    
    # Create environment with video recording
    print("\nCreating environment with video recording...")
    track_file = "tracks/track_1.txt"
    
    env = CarRacingEnv(
        render_mode="rgb_array",
        num_rays=8,
        max_steps=1000,
        track_file=track_file if os.path.exists(track_file) else None
    )
    
    # Wrap with RecordVideo
    video_folder = os.path.join(output_dir, "videos_temp")
    env = RecordVideo(
        env, 
        video_folder=video_folder,
        episode_trigger=lambda episode_id: True,  # Record all episodes
        name_prefix="rl-car"
    )
    
    print(f"Recording {n_episodes} episodes...")
    
    # Run episodes
    for episode in range(n_episodes):
        obs, info = env.reset()
        episode_reward = 0
        done = False
        step = 0
        
        print(f"\nRecording episode {episode + 1}/{n_episodes}...")
        
        while not done:
            # Get action from model
            action, _states = model.predict(obs, deterministic=True)
            
            # Take step in environment
            obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            step += 1
            
            done = terminated or truncated
        
        print(f"  Episode {episode + 1}: Reward = {episode_reward:.2f}, "
              f"Steps = {step}, "
              f"Checkpoints = {info.get('checkpoints', 0)}")
    
    env.close()
    
    # Find and rename the best video
    print("\nProcessing video files...")
    
    import glob
    video_files = glob.glob(os.path.join(video_folder, "*.mp4"))
    
    if video_files:
        # Use the first video (or you could select the best one)
        source_video = video_files[0]
        target_video = os.path.join(output_dir, "agent_demonstration.mp4")
        
        # Copy/move the video
        import shutil
        shutil.copy(source_video, target_video)
        
        print(f"✓ Video saved to {target_video}")
        
        # Clean up temp folder
        shutil.rmtree(video_folder, ignore_errors=True)
        
        print("\n" + "=" * 60)
        print("Video recording completed successfully!")
        print("=" * 60)
    else:
        print("Error: No video files were generated")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Record video of trained agent")
    parser.add_argument("--model", type=str, default="models/ppo_car_agent.zip",
                       help="Path to trained model")
    parser.add_argument("--output", type=str, default="results",
                       help="Output directory for video")
    parser.add_argument("--episodes", type=int, default=3,
                       help="Number of episodes to record")
    
    args = parser.parse_args()
    
    record_agent_video(args.model, args.output, args.episodes)

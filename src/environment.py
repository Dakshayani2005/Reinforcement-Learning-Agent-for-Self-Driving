"""
Custom Gymnasium environment for self-driving car with ray-casting sensors.
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pygame
from typing import Optional, Tuple, Dict, Any
import os

from src.car import Car
from src.utils import load_track, point_to_line_distance


class CarRacingEnv(gym.Env):
    """
    A custom Gymnasium environment for training a self-driving car.
    
    The car uses ray-casting sensors (LIDAR-like) to perceive the environment
    and must navigate a track while avoiding collisions and passing checkpoints.
    """
    
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}
    
    def __init__(self, render_mode: Optional[str] = None, 
                 num_rays: int = 8,
                 max_steps: int = 1000,
                 track_file: Optional[str] = None):
        """
        Initialize the car racing environment.
        
        Args:
            render_mode: How to render ("human" or "rgb_array")
            num_rays: Number of sensor rays for the car
            max_steps: Maximum steps per episode
            track_file: Path to track definition file
        """
        super().__init__()
        
        # Environment parameters
        self.num_rays = num_rays
        self.max_steps = max_steps
        self.track_file = track_file
        
        # Define action and observation spaces
        # Actions: 0=nothing, 1=accelerate, 2=brake, 3=accelerate+left, 4=accelerate+right
        self.action_space = spaces.Discrete(5)
        
        # Observations: ray distances (num_rays) + velocity (1)
        observation_low = np.array([0.0] * num_rays + [-1.0], dtype=np.float32)
        observation_high = np.array([1.0] * num_rays + [1.0], dtype=np.float32)
        self.observation_space = spaces.Box(
            low=observation_low,
            high=observation_high,
            dtype=np.float32
        )
        
        # Load track
        if track_file and os.path.exists(track_file):
            self.walls, self.checkpoints, start_pos = load_track(track_file)
        else:
            from src.utils import create_default_track, create_default_checkpoints
            self.walls = create_default_track()
            self.checkpoints = create_default_checkpoints()
            start_pos = (400, 350, 90)
        
        # Initialize car
        self.car = Car(start_pos[0], start_pos[1], start_pos[2], num_rays)
        
        # Episode tracking
        self.current_step = 0
        self.total_reward = 0.0
        self.checkpoints_collected = set()
        self.next_checkpoint_idx = 0
        self.prev_distance_to_next_checkpoint = 0.0
        self.stall_steps = 0
        self.steps_since_checkpoint = 0
        
        # Rendering
        self.render_mode = render_mode
        self.screen_width = 800
        self.screen_height = 600
        self.screen = None
        self.clock = None
        
    def reset(self, seed: Optional[int] = None, 
             options: Optional[Dict[str, Any]] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Reset the environment to initial state.
        
        Args:
            seed: Random seed for reproducibility
            options: Additional options
            
        Returns:
            Initial observation and info dict
        """
        super().reset(seed=seed)
        
        # Reset car
        self.car.reset()
        
        # Reset episode tracking
        self.current_step = 0
        self.total_reward = 0.0
        self.checkpoints_collected = set()
        self.next_checkpoint_idx = 0
        self.prev_distance_to_next_checkpoint = self._distance_to_next_checkpoint()
        self.stall_steps = 0
        self.steps_since_checkpoint = 0
        
        # Get initial observation
        self.car.cast_rays(self.walls)
        observation = self.car.get_state()
        
        info = {}
        
        return observation, info
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """
        Execute one step in the environment.
        
        Args:
            action: Action to take (0-4)
            
        Returns:
            Tuple of (observation, reward, terminated, truncated, info)
        """
        # Apply action
        if action == 1:  # Accelerate
            self.car.accelerate()
        elif action == 2:  # Brake
            self.car.brake()
        elif action == 3:  # Accelerate + turn left
            self.car.accelerate()
            self.car.turn_left()
        elif action == 4:  # Accelerate + turn right
            self.car.accelerate()
            self.car.turn_right()
        # action == 0: Do nothing
        
        # Update car physics
        self.car.update()
        
        # Cast rays to get new sensor readings
        self.car.cast_rays(self.walls)

        self.steps_since_checkpoint += 1
        
        # Check for collisions
        collision = self.car.check_collision(self.walls)
        
        # Calculate reward
        reward = self._calculate_reward(collision)
        
        # Check termination conditions
        terminated = False
        if collision:
            self.car.alive = False
            terminated = True
            reward += -10.0  # Large penalty for crashing
        
        # Check if all checkpoints collected (completed lap)
        if len(self.checkpoints_collected) == len(self.checkpoints):
            terminated = True
            reward += 100.0  # Large bonus for completing lap
        
        # Check truncation (max steps reached)
        self.current_step += 1
        truncated = self.current_step >= self.max_steps

        # End episodes that stall for too long to avoid local optima where the
        # agent parks and only harvests time-step rewards.
        if abs(self.car.velocity) < 0.05:
            self.stall_steps += 1
        else:
            self.stall_steps = 0

        if self.stall_steps >= 120:
            truncated = True
            reward -= 5.0

        # Stop episodes that make no checkpoint progress for too long.
        if self.steps_since_checkpoint >= 250:
            truncated = True
            reward -= 5.0
        
        # Get observation
        observation = self.car.get_state()
        
        # Info dict
        info = {
            'checkpoints': len(self.checkpoints_collected),
            'collision': collision,
            'velocity': self.car.velocity
        }
        
        self.total_reward += reward
        
        return observation, reward, terminated, truncated, info
    
    def _calculate_reward(self, collision: bool) -> float:
        """
        Calculate reward for current step.
        
        Args:
            collision: Whether collision occurred
            
        Returns:
            Reward value
        """
        reward = 0.0
        
        # Small time penalty to encourage faster completion
        reward -= 0.02
        
        # Reward sequential checkpoint progress to prevent farming the same
        # easy region of the track.
        if len(self.checkpoints) > 0 and self.next_checkpoint_idx < len(self.checkpoints):
            target_checkpoint = self.checkpoints[self.next_checkpoint_idx]

            current_distance = self._distance_to_next_checkpoint()
            distance_delta = self.prev_distance_to_next_checkpoint - current_distance
            reward += 0.02 * (distance_delta / 10.0)
            self.prev_distance_to_next_checkpoint = current_distance

            if self.car.check_checkpoint(target_checkpoint, self.next_checkpoint_idx):
                self.checkpoints_collected.add(self.next_checkpoint_idx)
                self.next_checkpoint_idx += 1
                self.steps_since_checkpoint = 0
                reward += 15.0

                if self.next_checkpoint_idx < len(self.checkpoints):
                    self.prev_distance_to_next_checkpoint = self._distance_to_next_checkpoint()
        
        # Reward for forward velocity
        if self.car.velocity > 0:
            reward += 0.05 * (self.car.velocity / self.car.max_velocity)
        
        # Penalty for being too close to walls (based on sensors)
        min_distance = min(self.car.ray_distances)
        if min_distance < 30:
            reward -= 0.1
        
        return reward

    def _distance_to_next_checkpoint(self) -> float:
        """Compute car center distance to the next required checkpoint."""
        if len(self.checkpoints) == 0 or self.next_checkpoint_idx >= len(self.checkpoints):
            return 0.0

        cp = self.checkpoints[self.next_checkpoint_idx]
        return point_to_line_distance(self.car.x, self.car.y, cp[0], cp[1], cp[2], cp[3])
    
    def render(self):
        """Render the environment."""
        if self.render_mode is None:
            return None
            
        if self.screen is None:
            pygame.init()
            if self.render_mode == "human":
                self.screen = pygame.display.set_mode((self.screen_width, self.screen_height))
                pygame.display.set_caption("RL Self-Driving Car")
            else:  # rgb_array
                self.screen = pygame.Surface((self.screen_width, self.screen_height))
            self.clock = pygame.time.Clock()
        
        # Clear screen
        self.screen.fill((40, 40, 40))
        
        # Draw walls
        for wall in self.walls:
            pygame.draw.line(self.screen, (255, 255, 255), 
                           (wall[0], wall[1]), (wall[2], wall[3]), 2)
        
        # Draw checkpoints (collected in green, uncollected in red)
        for i, checkpoint in enumerate(self.checkpoints):
            color = (0, 255, 0) if i in self.checkpoints_collected else (255, 0, 0)
            pygame.draw.line(self.screen, color,
                           (checkpoint[0], checkpoint[1]), 
                           (checkpoint[2], checkpoint[3]), 1)
        
        # Draw car
        self.car.draw(self.screen, draw_sensors=True)
        
        # Draw info text
        font = pygame.font.Font(None, 24)
        info_text = f"Step: {self.current_step} | Checkpoints: {len(self.checkpoints_collected)}/{len(self.checkpoints)} | Reward: {self.total_reward:.1f}"
        text_surface = font.render(info_text, True, (255, 255, 255))
        self.screen.blit(text_surface, (10, 10))
        
        if self.render_mode == "human":
            pygame.display.flip()
            self.clock.tick(self.metadata["render_fps"])
            
            # Handle pygame events
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.close()
        else:  # rgb_array
            return np.transpose(
                np.array(pygame.surfarray.pixels3d(self.screen)), 
                axes=(1, 0, 2)
            )
    
    def close(self):
        """Clean up resources."""
        if self.screen is not None:
            pygame.quit()
            self.screen = None
            self.clock = None

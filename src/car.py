"""
Car class with physics simulation and ray-casting sensors.
"""

import pygame
import math
import numpy as np
from typing import List, Tuple, Optional
from src.utils import line_intersection, normalize_angle


class Car:
    """
    A car with physics simulation and LIDAR-like ray-casting sensors.
    """
    
    def __init__(self, x: float, y: float, angle: float, num_rays: int = 8):
        """
        Initialize the car.
        
        Args:
            x: Initial x position
            y: Initial y position
            angle: Initial angle in degrees
            num_rays: Number of sensor rays
        """
        self.start_x = x
        self.start_y = y
        self.start_angle = angle
        
        self.x = x
        self.y = y
        self.angle = math.radians(angle)  # Convert to radians
        self.velocity = 0.0
        self.acceleration = 0.4
        self.brake_strength = 0.6
        self.turn_speed = 0.08
        self.max_velocity = 8.0
        self.friction = 0.96
        
        # Car dimensions
        self.width = 20
        self.height = 30
        
        # Sensor configuration
        self.num_rays = num_rays
        self.max_ray_distance = 300.0
        self.ray_angles = self._compute_ray_angles()
        self.ray_distances = [self.max_ray_distance] * num_rays
        
        # State tracking
        self.alive = True
        self.checkpoints_passed = []
        
    def _compute_ray_angles(self) -> List[float]:
        """
        Compute the angles for sensor rays relative to car's front.
        
        Returns:
            List of ray angles in radians
        """
        if self.num_rays == 1:
            return [0.0]
        
        # Spread rays from -90 to +90 degrees
        angles = []
        span = math.pi  # 180 degrees total span
        for i in range(self.num_rays):
            angle = -span/2 + (span * i / (self.num_rays - 1))
            angles.append(angle)
        return angles
    
    def reset(self):
        """Reset car to starting position."""
        self.x = self.start_x
        self.y = self.start_y
        self.angle = math.radians(self.start_angle)
        self.velocity = 0.0
        self.alive = True
        self.ray_distances = [self.max_ray_distance] * self.num_rays
        self.checkpoints_passed = []
    
    def accelerate(self):
        """Accelerate the car forward."""
        self.velocity = min(self.velocity + self.acceleration, self.max_velocity)
    
    def brake(self):
        """Apply brakes to slow down."""
        self.velocity = max(self.velocity - self.brake_strength, -self.max_velocity * 0.5)
    
    def turn_left(self):
        """Turn the car left."""
        # Turn rate depends on velocity
        turn_factor = max(0.3, abs(self.velocity) / self.max_velocity)
        self.angle += self.turn_speed * turn_factor
        self.angle = normalize_angle(self.angle)
    
    def turn_right(self):
        """Turn the car right."""
        # Turn rate depends on velocity
        turn_factor = max(0.3, abs(self.velocity) / self.max_velocity)
        self.angle -= self.turn_speed * turn_factor
        self.angle = normalize_angle(self.angle)
    
    def update(self):
        """Update car position based on velocity and angle."""
        # Apply friction
        self.velocity *= self.friction
        
        # Update position
        self.x += math.cos(self.angle) * self.velocity
        self.y -= math.sin(self.angle) * self.velocity  # Negative because pygame y increases downward
        
        # Stop if velocity is very small
        if abs(self.velocity) < 0.01:
            self.velocity = 0.0
    
    def get_corners(self) -> List[Tuple[float, float]]:
        """
        Get the four corner positions of the car.
        
        Returns:
            List of (x, y) corner positions
        """
        half_width = self.width / 2
        half_height = self.height / 2
        
        # Corners in car's local coordinate system
        local_corners = [
            (-half_width, -half_height),
            (half_width, -half_height),
            (half_width, half_height),
            (-half_width, half_height)
        ]
        
        # Rotate and translate to world coordinates
        corners = []
        cos_a = math.cos(self.angle)
        sin_a = math.sin(self.angle)
        
        for lx, ly in local_corners:
            # Rotate
            rx = lx * cos_a - ly * sin_a
            ry = lx * sin_a + ly * cos_a
            # Translate
            wx = self.x + rx
            wy = self.y + ry
            corners.append((wx, wy))
        
        return corners
    
    def check_collision(self, walls: List[Tuple[float, float, float, float]]) -> bool:
        """
        Check if car collides with any wall.
        
        Args:
            walls: List of wall segments
            
        Returns:
            True if collision detected
        """
        corners = self.get_corners()
        
        # Check each edge of the car against each wall
        for i in range(4):
            c1 = corners[i]
            c2 = corners[(i + 1) % 4]
            
            for wall in walls:
                intersection = line_intersection(c1, c2, 
                                                (wall[0], wall[1]), 
                                                (wall[2], wall[3]))
                if intersection is not None:
                    return True
        
        return False
    
    def cast_rays(self, walls: List[Tuple[float, float, float, float]]) -> List[float]:
        """
        Cast sensor rays and measure distances to walls.
        
        Args:
            walls: List of wall segments
            
        Returns:
            List of normalized distances [0, 1] for each ray
        """
        distances = []
        
        for ray_angle in self.ray_angles:
            # Calculate absolute angle of the ray
            absolute_angle = self.angle + ray_angle
            
            # Calculate ray end point
            ray_end_x = self.x + self.max_ray_distance * math.cos(absolute_angle)
            ray_end_y = self.y - self.max_ray_distance * math.sin(absolute_angle)
            
            # Find closest intersection
            min_distance = self.max_ray_distance
            
            for wall in walls:
                intersection = line_intersection(
                    (self.x, self.y), 
                    (ray_end_x, ray_end_y),
                    (wall[0], wall[1]), 
                    (wall[2], wall[3])
                )
                
                if intersection:
                    dist = math.sqrt((intersection[0] - self.x) ** 2 + 
                                   (intersection[1] - self.y) ** 2)
                    min_distance = min(min_distance, dist)
            
            distances.append(min_distance)
        
        self.ray_distances = distances
        # Normalize distances to [0, 1]
        return [d / self.max_ray_distance for d in distances]
    
    def check_checkpoint(self, checkpoint: Tuple[float, float, float, float], 
                        checkpoint_id: int) -> bool:
        """
        Check if car crosses a checkpoint.
        
        Args:
            checkpoint: Checkpoint line segment
            checkpoint_id: ID of the checkpoint
            
        Returns:
            True if checkpoint crossed for the first time
        """
        if checkpoint_id in self.checkpoints_passed:
            return False
        
        # Check if car's center crosses the checkpoint line
        # Use previous position to detect crossing
        prev_x = self.x - math.cos(self.angle) * self.velocity
        prev_y = self.y + math.sin(self.angle) * self.velocity
        
        intersection = line_intersection(
            (prev_x, prev_y),
            (self.x, self.y),
            (checkpoint[0], checkpoint[1]),
            (checkpoint[2], checkpoint[3])
        )
        
        if intersection:
            self.checkpoints_passed.append(checkpoint_id)
            return True
        
        return False
    
    def draw(self, surface: pygame.Surface, draw_sensors: bool = True):
        """
        Draw the car and optionally its sensors on a Pygame surface.
        
        Args:
            surface: Pygame surface to draw on
            draw_sensors: Whether to draw sensor rays
        """
        # Draw the car body
        corners = self.get_corners()
        color = (0, 255, 0) if self.alive else (255, 0, 0)
        pygame.draw.polygon(surface, color, corners, 0)
        
        # Draw the car's front indicator
        front_x = self.x + math.cos(self.angle) * self.height / 2
        front_y = self.y - math.sin(self.angle) * self.height / 2
        pygame.draw.circle(surface, (255, 255, 0), (int(front_x), int(front_y)), 5)
        
        # Draw sensor rays
        if draw_sensors:
            for i, ray_angle in enumerate(self.ray_angles):
                absolute_angle = self.angle + ray_angle
                distance = self.ray_distances[i]
                
                ray_end_x = self.x + distance * math.cos(absolute_angle)
                ray_end_y = self.y - distance * math.sin(absolute_angle)
                
                # Color based on distance (red = close, green = far)
                normalized_dist = distance / self.max_ray_distance
                color_val = int(255 * normalized_dist)
                ray_color = (255 - color_val, color_val, 0)
                
                pygame.draw.line(surface, ray_color, 
                               (int(self.x), int(self.y)), 
                               (int(ray_end_x), int(ray_end_y)), 1)
                
                # Draw hit point
                pygame.draw.circle(surface, (255, 255, 255), 
                                 (int(ray_end_x), int(ray_end_y)), 2)
    
    def get_state(self) -> np.ndarray:
        """
        Get the current state of the car for the RL agent.
        
        Returns:
            Numpy array of normalized sensor readings and velocity
        """
        normalized_rays = [d / self.max_ray_distance for d in self.ray_distances]
        normalized_velocity = self.velocity / self.max_velocity
        
        state = normalized_rays + [normalized_velocity]
        return np.array(state, dtype=np.float32)

"""
Utility functions for track loading and geometric calculations.
"""

import numpy as np
from typing import List, Tuple, Optional
import math


def load_track(filename: str) -> Tuple[List[Tuple[float, float, float, float]], List[Tuple[float, float, float, float]], Tuple[float, float, float]]:
    """
    Load track walls and checkpoints from a file.
    
    Args:
        filename: Path to track definition file
        
    Returns:
        Tuple of (walls, checkpoints, start_position)
        walls: List of wall segments [(x1, y1, x2, y2), ...]
        checkpoints: List of checkpoint segments
        start_position: (x, y, angle) for car starting position
    """
    walls = []
    checkpoints = []
    start_pos = (400, 550, 90)  # Default start position
    
    try:
        with open(filename, 'r') as f:
            lines = f.readlines()
            
        current_section = None
        for line in lines:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
                
            if line == '[WALLS]':
                current_section = 'walls'
            elif line == '[CHECKPOINTS]':
                current_section = 'checkpoints'
            elif line == '[START]':
                current_section = 'start'
            elif current_section == 'walls':
                parts = line.split(',')
                if len(parts) == 4:
                    walls.append(tuple(map(float, parts)))
            elif current_section == 'checkpoints':
                parts = line.split(',')
                if len(parts) == 4:
                    checkpoints.append(tuple(map(float, parts)))
            elif current_section == 'start':
                parts = line.split(',')
                if len(parts) == 3:
                    start_pos = tuple(map(float, parts))
                    
    except FileNotFoundError:
        # Create a default oval track
        walls = create_default_track()
        checkpoints = create_default_checkpoints()
        
    return walls, checkpoints, start_pos


def create_default_track() -> List[Tuple[float, float, float, float]]:
    """
    Create a default oval racing track.
    
    Returns:
        List of wall segments forming an oval track
    """
    walls = []
    
    # Outer walls - oval shape
    center_x, center_y = 400, 300
    width, height = 300, 200
    
    # Create outer oval using segments
    num_segments = 32
    outer_points = []
    for i in range(num_segments + 1):
        angle = 2 * math.pi * i / num_segments
        x = center_x + width * math.cos(angle)
        y = center_y + height * math.sin(angle)
        outer_points.append((x, y))
    
    for i in range(len(outer_points) - 1):
        walls.append((outer_points[i][0], outer_points[i][1], 
                     outer_points[i+1][0], outer_points[i+1][1]))
    
    # Inner walls - smaller oval
    inner_width, inner_height = 150, 100
    inner_points = []
    for i in range(num_segments + 1):
        angle = 2 * math.pi * i / num_segments
        x = center_x + inner_width * math.cos(angle)
        y = center_y + inner_height * math.sin(angle)
        inner_points.append((x, y))
    
    for i in range(len(inner_points) - 1):
        walls.append((inner_points[i][0], inner_points[i][1], 
                     inner_points[i+1][0], inner_points[i+1][1]))
    
    return walls


def create_default_checkpoints() -> List[Tuple[float, float, float, float]]:
    """
    Create checkpoints for the default track.
    
    Returns:
        List of checkpoint segments
    """
    checkpoints = []
    center_x, center_y = 400, 300
    
    # Create checkpoints at 8 positions around the track
    num_checkpoints = 8
    for i in range(num_checkpoints):
        angle = 2 * math.pi * i / num_checkpoints
        # Checkpoint spans from inner to outer radius
        x1 = center_x + 150 * math.cos(angle)
        y1 = center_y + 100 * math.sin(angle)
        x2 = center_x + 300 * math.cos(angle)
        y2 = center_y + 200 * math.sin(angle)
        checkpoints.append((x1, y1, x2, y2))
    
    return checkpoints


def line_intersection(p1: Tuple[float, float], p2: Tuple[float, float],
                     p3: Tuple[float, float], p4: Tuple[float, float]) -> Optional[Tuple[float, float]]:
    """
    Calculate the intersection point of two line segments.
    
    Args:
        p1, p2: First line segment endpoints
        p3, p4: Second line segment endpoints
        
    Returns:
        Intersection point (x, y) or None if no intersection
    """
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = p3
    x4, y4 = p4
    
    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-10:
        return None
    
    t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom
    u = -((x1 - x2) * (y1 - y3) - (y1 - y2) * (x1 - x3)) / denom
    
    if 0 <= t <= 1 and 0 <= u <= 1:
        x = x1 + t * (x2 - x1)
        y = y1 + t * (y2 - y1)
        return (x, y)
    
    return None


def normalize_angle(angle: float) -> float:
    """
    Normalize angle to [-pi, pi] range.
    
    Args:
        angle: Angle in radians
        
    Returns:
        Normalized angle
    """
    while angle > math.pi:
        angle -= 2 * math.pi
    while angle < -math.pi:
        angle += 2 * math.pi
    return angle


def point_to_line_distance(px: float, py: float, 
                          x1: float, y1: float, 
                          x2: float, y2: float) -> float:
    """
    Calculate the shortest distance from a point to a line segment.
    
    Args:
        px, py: Point coordinates
        x1, y1, x2, y2: Line segment endpoints
        
    Returns:
        Distance from point to line segment
    """
    line_len_sq = (x2 - x1) ** 2 + (y2 - y1) ** 2
    if line_len_sq < 1e-10:
        return math.sqrt((px - x1) ** 2 + (py - y1) ** 2)
    
    t = max(0, min(1, ((px - x1) * (x2 - x1) + (py - y1) * (y2 - y1)) / line_len_sq))
    proj_x = x1 + t * (x2 - x1)
    proj_y = y1 + t * (y2 - y1)
    
    return math.sqrt((px - proj_x) ** 2 + (py - proj_y) ** 2)

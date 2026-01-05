"""
Geometric utility functions for bounding boxes and points.

Provides functions for calculating distances, centers, and other geometric operations
used throughout the pipeline.
"""

import numpy as np
from typing import Tuple, List, Optional


def calculate_distance(point1: Tuple[float, float],
                      point2: Tuple[float, float]) -> float:
    """
    Calculate Euclidean distance between two points.

    Args:
        point1: First point as (x, y)
        point2: Second point as (x, y)

    Returns:
        Distance in same units as input points

    Example:
        >>> distance = calculate_distance((0, 0), (3, 4))
        >>> print(distance)
        5.0
    """
    return np.sqrt((point1[0] - point2[0])**2 + (point1[1] - point2[1])**2)


def get_bbox_center(bbox: np.ndarray) -> Tuple[float, float]:
    """
    Get center point of bounding box.

    Args:
        bbox: Bounding box as [x1, y1, x2, y2]

    Returns:
        Center point as (x, y)

    Example:
        >>> bbox = np.array([10, 20, 50, 80])
        >>> center = get_bbox_center(bbox)
        >>> print(center)
        (30.0, 50.0)
    """
    return ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)


def get_bbox_foot_position(bbox: np.ndarray) -> Tuple[float, float]:
    """
    Get bottom-center point (foot position) of bounding box.

    This is typically used for player tracking, where the bottom center
    represents the player's foot position on the ground.

    Args:
        bbox: Bounding box as [x1, y1, x2, y2]

    Returns:
        Foot position as (x, y) where x is center, y is bottom edge

    Example:
        >>> bbox = np.array([10, 20, 50, 80])
        >>> foot = get_bbox_foot_position(bbox)
        >>> print(foot)
        (30.0, 80.0)
    """
    return ((bbox[0] + bbox[2]) / 2, bbox[3])


def get_bbox_dimensions(bbox: np.ndarray) -> Tuple[float, float]:
    """
    Get width and height of bounding box.

    Args:
        bbox: Bounding box as [x1, y1, x2, y2]

    Returns:
        (width, height) tuple

    Example:
        >>> bbox = np.array([10, 20, 50, 80])
        >>> w, h = get_bbox_dimensions(bbox)
        >>> print(w, h)
        40.0 60.0
    """
    return (bbox[2] - bbox[0], bbox[3] - bbox[1])


def get_bbox_area(bbox: np.ndarray) -> float:
    """
    Calculate area of bounding box.

    Args:
        bbox: Bounding box as [x1, y1, x2, y2]

    Returns:
        Area in square pixels

    Example:
        >>> bbox = np.array([10, 20, 50, 80])
        >>> area = get_bbox_area(bbox)
        >>> print(area)
        2400.0
    """
    width, height = get_bbox_dimensions(bbox)
    return width * height


def calculate_iou(bbox1: np.ndarray, bbox2: np.ndarray) -> float:
    """
    Calculate Intersection over Union (IoU) between two bounding boxes.

    Args:
        bbox1: First bounding box as [x1, y1, x2, y2]
        bbox2: Second bounding box as [x1, y1, x2, y2]

    Returns:
        IoU value between 0 and 1

    Example:
        >>> box1 = np.array([0, 0, 10, 10])
        >>> box2 = np.array([5, 5, 15, 15])
        >>> iou = calculate_iou(box1, box2)
        >>> print(f"{iou:.2f}")
        0.14
    """
    # Calculate intersection
    x1 = max(bbox1[0], bbox2[0])
    y1 = max(bbox1[1], bbox2[1])
    x2 = min(bbox1[2], bbox2[2])
    y2 = min(bbox1[3], bbox2[3])

    # No intersection
    if x2 < x1 or y2 < y1:
        return 0.0

    intersection = (x2 - x1) * (y2 - y1)

    # Calculate union
    area1 = get_bbox_area(bbox1)
    area2 = get_bbox_area(bbox2)
    union = area1 + area2 - intersection

    return intersection / union if union > 0 else 0.0


def point_in_polygon(point: Tuple[float, float],
                     polygon: np.ndarray) -> bool:
    """
    Check if point is inside polygon using ray casting algorithm.

    Args:
        point: Point as (x, y)
        polygon: Polygon vertices as array of shape (N, 2)

    Returns:
        True if point is inside polygon, False otherwise

    Example:
        >>> polygon = np.array([[0, 0], [10, 0], [10, 10], [0, 10]])
        >>> inside = point_in_polygon((5, 5), polygon)
        >>> print(inside)
        True
    """
    x, y = point
    n = len(polygon)
    inside = False

    p1x, p1y = polygon[0]
    for i in range(1, n + 1):
        p2x, p2y = polygon[i % n]

        if y > min(p1y, p2y):
            if y <= max(p1y, p2y):
                if x <= max(p1x, p2x):
                    if p1y != p2y:
                        xinters = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                    if p1x == p2x or x <= xinters:
                        inside = not inside

        p1x, p1y = p2x, p2y

    return inside


def scale_point(point: Tuple[float, float],
                scale_x: float,
                scale_y: float) -> Tuple[float, float]:
    """
    Scale point coordinates.

    Args:
        point: Point as (x, y)
        scale_x: Scaling factor for x coordinate
        scale_y: Scaling factor for y coordinate

    Returns:
        Scaled point as (x, y)

    Example:
        >>> scaled = scale_point((10, 20), 2.0, 0.5)
        >>> print(scaled)
        (20.0, 10.0)
    """
    return (point[0] * scale_x, point[1] * scale_y)


def translate_point(point: Tuple[float, float],
                   offset: Tuple[float, float]) -> Tuple[float, float]:
    """
    Translate point by offset.

    Args:
        point: Point as (x, y)
        offset: Translation offset as (dx, dy)

    Returns:
        Translated point as (x, y)

    Example:
        >>> translated = translate_point((10, 20), (5, -3))
        >>> print(translated)
        (15.0, 17.0)
    """
    return (point[0] + offset[0], point[1] + offset[1])


def clip_point_to_bounds(point: Tuple[float, float],
                         width: int,
                         height: int) -> Tuple[float, float]:
    """
    Clip point coordinates to image bounds.

    Args:
        point: Point as (x, y)
        width: Image width
        height: Image height

    Returns:
        Clipped point within [0, width] x [0, height]

    Example:
        >>> clipped = clip_point_to_bounds((1500, -10), 1280, 720)
        >>> print(clipped)
        (1280, 0)
    """
    x = max(0, min(point[0], width))
    y = max(0, min(point[1], height))
    return (x, y)


def calculate_angle(p1: Tuple[float, float],
                   p2: Tuple[float, float],
                   p3: Tuple[float, float]) -> float:
    """
    Calculate angle formed by three points (in degrees).

    Calculates angle at p2 formed by vectors p2->p1 and p2->p3.

    Args:
        p1: First point
        p2: Vertex point
        p3: Third point

    Returns:
        Angle in degrees (0-180)

    Example:
        >>> angle = calculate_angle((0, 0), (0, 1), (1, 1))
        >>> print(f"{angle:.1f}")
        90.0
    """
    # Vectors from p2 to p1 and p3
    v1 = np.array([p1[0] - p2[0], p1[1] - p2[1]])
    v2 = np.array([p3[0] - p2[0], p3[1] - p2[1]])

    # Calculate angle using dot product
    cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
    angle_rad = np.arccos(np.clip(cos_angle, -1.0, 1.0))

    return np.degrees(angle_rad)


def interpolate_points(p1: Tuple[float, float],
                      p2: Tuple[float, float],
                      t: float) -> Tuple[float, float]:
    """
    Linear interpolation between two points.

    Args:
        p1: Start point
        p2: End point
        t: Interpolation factor (0.0 = p1, 1.0 = p2)

    Returns:
        Interpolated point

    Example:
        >>> mid = interpolate_points((0, 0), (10, 20), 0.5)
        >>> print(mid)
        (5.0, 10.0)
    """
    return (
        p1[0] + t * (p2[0] - p1[0]),
        p1[1] + t * (p2[1] - p1[1])
    )


def calculate_velocity(p1: Tuple[float, float],
                      p2: Tuple[float, float],
                      dt: float) -> Tuple[float, float]:
    """
    Calculate velocity vector between two points.

    Args:
        p1: Start point
        p2: End point
        dt: Time difference (e.g., 1/fps for consecutive frames)

    Returns:
        Velocity as (vx, vy) in units per time unit

    Example:
        >>> # For points 1 frame apart at 30 fps
        >>> velocity = calculate_velocity((10, 20), (13, 24), 1/30)
        >>> print(f"vx={velocity[0]:.1f}, vy={velocity[1]:.1f}")
        vx=90.0, vy=120.0
    """
    if dt == 0:
        return (0.0, 0.0)

    return ((p2[0] - p1[0]) / dt, (p2[1] - p1[1]) / dt)


def calculate_speed(p1: Tuple[float, float],
                   p2: Tuple[float, float],
                   dt: float) -> float:
    """
    Calculate speed (magnitude of velocity) between two points.

    Args:
        p1: Start point
        p2: End point
        dt: Time difference

    Returns:
        Speed in units per time unit

    Example:
        >>> speed = calculate_speed((10, 20), (13, 24), 1/30)
        >>> print(f"{speed:.1f}")
        150.0
    """
    velocity = calculate_velocity(p1, p2, dt)
    return np.sqrt(velocity[0]**2 + velocity[1]**2)

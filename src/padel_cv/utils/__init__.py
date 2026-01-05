"""
Utility modules for the Padel CV Pipeline.

Exports:
    - VideoReader, VideoWriter: Video I/O
    - Geometry functions: Bounding box and point operations
    - Configuration classes: YAML-based configuration system
"""

from .video_io import VideoReader, VideoWriter, create_video_info
from .geometry import (
    calculate_distance,
    get_bbox_center,
    get_bbox_foot_position,
    get_bbox_dimensions,
    get_bbox_area,
    calculate_iou,
    point_in_polygon,
    scale_point,
    translate_point,
    clip_point_to_bounds,
    calculate_angle,
    interpolate_points,
    calculate_velocity,
    calculate_speed
)
from .config import (
    PipelineConfig,
    BallDetectionConfig,
    PlayerDetectionConfig,
    BallTrackingConfig,
    PlayerTrackingConfig,
    CourtConfig,
    VisualizationConfig,
    InputConfig,
    OutputConfig,
    ProcessingConfig,
    create_default_config
)

__all__ = [
    # Video I/O
    'VideoReader',
    'VideoWriter',
    'create_video_info',

    # Geometry
    'calculate_distance',
    'get_bbox_center',
    'get_bbox_foot_position',
    'get_bbox_dimensions',
    'get_bbox_area',
    'calculate_iou',
    'point_in_polygon',
    'scale_point',
    'translate_point',
    'clip_point_to_bounds',
    'calculate_angle',
    'interpolate_points',
    'calculate_velocity',
    'calculate_speed',

    # Configuration
    'PipelineConfig',
    'BallDetectionConfig',
    'PlayerDetectionConfig',
    'BallTrackingConfig',
    'PlayerTrackingConfig',
    'CourtConfig',
    'VisualizationConfig',
    'InputConfig',
    'OutputConfig',
    'ProcessingConfig',
    'create_default_config'
]

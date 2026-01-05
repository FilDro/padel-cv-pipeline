"""
Padel CV Pipeline - Phase 1 MVP

A comprehensive computer vision pipeline for padel match analysis including:
- Ball detection and tracking (TrackNetV2)
- Player detection and tracking (YOLOv8 + ByteTrack)
- Court calibration and homography transformation
- Frame annotation and 2D court visualization
- Data export for analysis

Quick Start:
    >>> from padel_cv.pipeline import PadelPipeline
    >>> from padel_cv.utils.config import PipelineConfig
    >>>
    >>> config = PipelineConfig.from_yaml("config/pipeline.yaml")
    >>> pipeline = PadelPipeline(config)
    >>> pipeline.run()

Modules:
    - detection: Ball and player detection
    - tracking: Ball and player tracking with persistent IDs
    - transform: Homography and coordinate transformation
    - visualization: Frame annotation and 2D court views
    - utils: Video I/O, geometry utilities, configuration
    - pipeline: Main orchestrator

Version: 1.0.0 (Phase 1 MVP)
"""

__version__ = "1.0.0"
__author__ = "Padel CV Team"

# Main pipeline
from .pipeline import PadelPipeline

# Detection
from .detection.ball_detector import BallDetector, TrackNetV2
from .detection.player_detector import PlayerDetector, PlayerDetectorWithFiltering
from .detection.court_detector import CourtCalibrator

# Tracking
from .tracking.ball_tracker import BallTracker
from .tracking.player_tracker import PlayerTracker, PlayerTrackingAnalyzer

# Transform
from .transform.homography import HomographyEngine
from .transform.court_model import PadelCourtModel, CourtDimensions, Court2DCanvas

# Visualization
from .visualization.annotator import PadelAnnotator, AnnotationConfig
from .visualization.court_2d import Court2DVisualizer, Court2DConfig

# Utils
from .utils.video_io import VideoReader, VideoWriter
from .utils.config import PipelineConfig
from .utils import geometry

__all__ = [
    # Pipeline
    'PadelPipeline',

    # Detection
    'BallDetector',
    'TrackNetV2',
    'PlayerDetector',
    'PlayerDetectorWithFiltering',
    'CourtCalibrator',

    # Tracking
    'BallTracker',
    'PlayerTracker',
    'PlayerTrackingAnalyzer',

    # Transform
    'HomographyEngine',
    'PadelCourtModel',
    'CourtDimensions',
    'Court2DCanvas',

    # Visualization
    'PadelAnnotator',
    'AnnotationConfig',
    'Court2DVisualizer',
    'Court2DConfig',

    # Utils
    'VideoReader',
    'VideoWriter',
    'PipelineConfig',
    'geometry',
]

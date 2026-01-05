"""
Detection modules for the Padel CV Pipeline.

Exports:
    - BallDetector: TrackNetV2-based ball detection
    - TrackNetV2: Neural network architecture
    - TrackNet: Alias for TrackNetV2 (backward compatibility)
"""

from .ball_detector import (
    BallDetector,
    TrackNetV2,
    TrackNet
)

__all__ = [
    'BallDetector',
    'TrackNetV2',
    'TrackNet'
]

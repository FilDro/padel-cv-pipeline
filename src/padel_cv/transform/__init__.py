"""
Coordinate transformation modules for the Padel CV Pipeline.

Provides homography-based coordinate mapping between pixel space and
real-world court coordinates, along with court model definitions.

Exports:
    - HomographyEngine: Pixel-to-world coordinate transformation
    - PadelCourtModel: Standard padel court dimensions and coordinates
    - CourtDimensions: Court dimension specifications
    - Court2DCanvas: 2D visualization canvas with coordinate conversion
"""

from .homography import HomographyEngine
from .court_model import PadelCourtModel, CourtDimensions, Court2DCanvas

__all__ = [
    'HomographyEngine',
    'PadelCourtModel',
    'CourtDimensions',
    'Court2DCanvas'
]

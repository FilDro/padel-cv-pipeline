"""
Visualization modules for the Padel CV Pipeline.

Provides frame annotation and 2D court visualization capabilities
for padel match analysis and presentation.

Exports:
    - PadelAnnotator: Frame annotation with players, ball, and statistics
    - AnnotationConfig: Configuration for frame annotations
    - Court2DVisualizer: 2D overhead court view with player/ball positions
    - Court2DConfig: Configuration for 2D court visualization
"""

from .annotator import PadelAnnotator, AnnotationConfig
from .court_2d import Court2DVisualizer, Court2DConfig

__all__ = [
    'PadelAnnotator',
    'AnnotationConfig',
    'Court2DVisualizer',
    'Court2DConfig'
]

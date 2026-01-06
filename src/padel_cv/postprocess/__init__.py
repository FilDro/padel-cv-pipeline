"""
Post-processing module for optimizing player tracking data.

This module provides tools to consolidate fragmented track IDs, smooth trajectories,
detect outliers, and validate tracking quality - all without requiring video re-inference.
"""

from .track_consolidator import TrackConsolidator, TrackSegment
from .track_optimizer import TrackOptimizer
from .validation import validate_optimized_data, compute_comparison_metrics

__all__ = [
    'TrackConsolidator',
    'TrackSegment',
    'TrackOptimizer',
    'validate_optimized_data',
    'compute_comparison_metrics',
]

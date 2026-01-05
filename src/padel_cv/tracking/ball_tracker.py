"""
Ball trajectory tracking with interpolation.

Maintains a trajectory buffer for the ball with interpolation capabilities
to handle missing detections and smooth the trajectory.
"""

import numpy as np
from typing import List, Optional, Tuple, Dict
from collections import deque
from scipy.interpolate import interp1d


class BallTracker:
    """
    Ball trajectory tracking with interpolation for missing detections.

    Maintains a circular buffer of ball positions and provides interpolation
    for short gaps in detection. Inspired by TrackNetV4 and padel_analytics
    approaches but rewritten from scratch.

    Args:
        buffer_size: Maximum number of frames to keep in trajectory buffer
        interpolate_max_gap: Maximum number of consecutive missing frames to interpolate
        min_history: Minimum trajectory history needed for interpolation

    Example:
        >>> tracker = BallTracker(buffer_size=30, interpolate_max_gap=10)
        >>> position = tracker.update((100, 200))  # Detected ball
        >>> position = tracker.update(None)  # Missing detection, may interpolate
        >>> trajectory = tracker.get_trajectory(num_frames=10)
    """

    def __init__(self,
                 buffer_size: int = 30,
                 interpolate_max_gap: int = 10,
                 min_history: int = 3):

        self.buffer_size = buffer_size
        self.interpolate_max_gap = interpolate_max_gap
        self.min_history = min_history

        # Trajectory buffer stores dictionaries with position, frame index, and detection flag
        self.trajectory: deque = deque(maxlen=buffer_size)

        # Frame counter
        self.frame_count = 0

    def update(self, ball_position: Optional[Tuple[int, int]]) -> Optional[Tuple[int, int]]:
        """
        Update tracker with new ball detection.

        Args:
            ball_position: (x, y) position or None if not detected

        Returns:
            Refined ball position (may interpolate missing detections) or None
        """
        self.frame_count += 1

        if ball_position is not None:
            # Ball detected - add to trajectory
            self.trajectory.append({
                'position': ball_position,
                'frame_idx': self.frame_count,
                'detected': True,
                'interpolated': False
            })
            return ball_position
        else:
            # Ball not detected - try to interpolate
            if self._can_interpolate():
                interpolated = self._interpolate_position()
                self.trajectory.append({
                    'position': interpolated,
                    'frame_idx': self.frame_count,
                    'detected': False,
                    'interpolated': True
                })
                return interpolated
            else:
                # Cannot interpolate - add None
                self.trajectory.append({
                    'position': None,
                    'frame_idx': self.frame_count,
                    'detected': False,
                    'interpolated': False
                })
                return None

    def _can_interpolate(self) -> bool:
        """
        Check if interpolation is possible.

        Returns:
            True if we have enough history and gap is not too large
        """
        if len(self.trajectory) < self.min_history:
            return False

        # Count consecutive missing detections
        gap = 0
        for item in reversed(self.trajectory):
            if item['detected']:
                break
            gap += 1

        # Check if gap is within interpolation limit
        if gap > self.interpolate_max_gap:
            return False

        # Check if we have at least 2 detected positions
        detected_count = sum(1 for item in self.trajectory if item['detected'])
        return detected_count >= 2

    def _interpolate_position(self) -> Tuple[int, int]:
        """
        Linear interpolation between last known positions.

        Uses the last two detected positions to predict the next position
        assuming constant velocity.

        Returns:
            (x, y) interpolated position
        """
        # Get detected positions only
        detected = [item for item in self.trajectory if item['detected']]

        if len(detected) >= 2:
            # Get last two detected positions
            p1 = detected[-2]['position']
            p2 = detected[-1]['position']

            # Calculate velocity
            vx = p2[0] - p1[0]
            vy = p2[1] - p1[1]

            # Count frames since last detection
            frames_since = 0
            for item in reversed(self.trajectory):
                if item['detected']:
                    break
                frames_since += 1

            # Extrapolate position
            x = int(p2[0] + vx * (frames_since + 1))
            y = int(p2[1] + vy * (frames_since + 1))

            return (x, y)

        # Fallback: return last detected position
        return detected[-1]['position']

    def get_trajectory(self, num_frames: int = 10) -> List[Optional[Tuple[int, int]]]:
        """
        Get recent trajectory for visualization.

        Args:
            num_frames: Number of recent frames to retrieve

        Returns:
            List of (x, y) positions or None for missing frames
        """
        recent = list(self.trajectory)[-num_frames:]
        return [item['position'] for item in recent]

    def get_detected_trajectory(self, num_frames: int = 10) -> List[Tuple[int, int]]:
        """
        Get recent detected-only trajectory (excluding interpolated).

        Args:
            num_frames: Number of recent frames to retrieve

        Returns:
            List of (x, y) positions for detected frames only
        """
        recent = list(self.trajectory)[-num_frames:]
        return [item['position'] for item in recent if item['detected']]

    def smooth_trajectory(self, window_size: int = 5) -> List[Optional[Tuple[int, int]]]:
        """
        Apply moving average smoothing to trajectory.

        Args:
            window_size: Size of smoothing window

        Returns:
            Smoothed trajectory positions
        """
        if len(self.trajectory) < window_size:
            return self.get_trajectory()

        positions = [item['position'] for item in self.trajectory]

        # Filter out None values for smoothing
        valid_positions = [(i, p) for i, p in enumerate(positions) if p is not None]

        if len(valid_positions) < window_size:
            return positions

        smoothed = [None] * len(positions)

        # Apply moving average
        for i in range(len(valid_positions) - window_size + 1):
            window_indices = [valid_positions[j][0] for j in range(i, i + window_size)]
            window_positions = [valid_positions[j][1] for j in range(i, i + window_size)]

            avg_x = sum(p[0] for p in window_positions) / window_size
            avg_y = sum(p[1] for p in window_positions) / window_size

            smoothed[window_indices[-1]] = (int(avg_x), int(avg_y))

        return smoothed

    def get_velocity(self) -> Optional[Tuple[float, float]]:
        """
        Calculate current ball velocity from last two detected positions.

        Returns:
            (vx, vy) velocity in pixels/frame or None if insufficient data
        """
        detected = [item for item in self.trajectory if item['detected']]

        if len(detected) < 2:
            return None

        p1 = detected[-2]['position']
        p2 = detected[-1]['position']

        # Calculate frame difference
        frame_diff = detected[-1]['frame_idx'] - detected[-2]['frame_idx']

        if frame_diff == 0:
            return None

        vx = (p2[0] - p1[0]) / frame_diff
        vy = (p2[1] - p1[1]) / frame_diff

        return (vx, vy)

    def get_speed(self) -> Optional[float]:
        """
        Calculate current ball speed (magnitude of velocity).

        Returns:
            Speed in pixels/frame or None if insufficient data
        """
        velocity = self.get_velocity()

        if velocity is None:
            return None

        vx, vy = velocity
        return np.sqrt(vx**2 + vy**2)

    def is_ball_visible(self) -> bool:
        """
        Check if ball is currently visible (detected in recent frames).

        Returns:
            True if ball was detected in last 5 frames
        """
        if not self.trajectory:
            return False

        recent = list(self.trajectory)[-5:]
        return any(item['detected'] for item in recent)

    def reset(self):
        """Reset tracker state (clear trajectory buffer)."""
        self.trajectory.clear()
        self.frame_count = 0

    def get_statistics(self) -> Dict[str, any]:
        """
        Get tracking statistics.

        Returns:
            Dictionary with detection rate, interpolation rate, etc.
        """
        if not self.trajectory:
            return {
                'total_frames': 0,
                'detected_frames': 0,
                'interpolated_frames': 0,
                'missing_frames': 0,
                'detection_rate': 0.0,
                'interpolation_rate': 0.0
            }

        total = len(self.trajectory)
        detected = sum(1 for item in self.trajectory if item['detected'])
        interpolated = sum(1 for item in self.trajectory if item['interpolated'])
        missing = total - detected - interpolated

        return {
            'total_frames': total,
            'detected_frames': detected,
            'interpolated_frames': interpolated,
            'missing_frames': missing,
            'detection_rate': detected / total if total > 0 else 0.0,
            'interpolation_rate': interpolated / total if total > 0 else 0.0
        }

    def __repr__(self) -> str:
        """String representation of tracker state."""
        stats = self.get_statistics()
        return (f"BallTracker("
                f"frames={stats['total_frames']}, "
                f"detected={stats['detected_frames']}, "
                f"detection_rate={stats['detection_rate']:.2%})")

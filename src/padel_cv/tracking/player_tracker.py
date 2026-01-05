"""
Player tracking using ByteTrack.

Provides multi-object tracking for players with persistent IDs across frames.
Uses supervision library's ByteTrack implementation with polygon zone filtering.
"""

import supervision as sv
import numpy as np
from typing import List, Optional, Dict, Tuple
from collections import defaultdict


class PlayerTracker:
    """
    ByteTrack-based player tracking with court zone filtering.

    Wraps supervision's ByteTrack implementation for persistent player ID
    assignment across frames. Optionally filters detections to players
    within the court boundaries using polygon zones.

    Args:
        track_activation_threshold: Detection confidence needed to activate a track
        lost_track_buffer: Frames to keep a track alive after it's lost
        minimum_matching_threshold: Minimum IOU for matching detections to tracks
        minimum_consecutive_frames: Minimum frames before a track is confirmed

    Example:
        >>> tracker = PlayerTracker()
        >>> tracker.set_court_zone(court_keypoints)
        >>> tracked = tracker.update(player_detections)
        >>> print(f"Tracking {len(tracked)} players")
        >>> for track_id in tracked.tracker_id:
        ...     print(f"Player ID: {track_id}")
    """

    def __init__(self,
                 track_activation_threshold: float = 0.25,
                 lost_track_buffer: int = 30,
                 minimum_matching_threshold: float = 0.8,
                 minimum_consecutive_frames: int = 3):

        self.track_activation_threshold = track_activation_threshold
        self.lost_track_buffer = lost_track_buffer
        self.minimum_matching_threshold = minimum_matching_threshold
        self.minimum_consecutive_frames = minimum_consecutive_frames

        # Initialize ByteTrack from supervision
        self.byte_tracker = sv.ByteTrack(
            track_activation_threshold=track_activation_threshold,
            lost_track_buffer=lost_track_buffer,
            minimum_matching_threshold=minimum_matching_threshold,
            minimum_consecutive_frames=minimum_consecutive_frames
        )

        # Court zone for filtering (optional)
        self.court_zone: Optional[sv.PolygonZone] = None

        # Track history for analysis
        self.track_history: Dict[int, List[Dict]] = defaultdict(list)

        # Frame counter
        self.frame_count = 0

    def set_court_zone(self, keypoints: np.ndarray):
        """
        Set polygon zone for filtering players inside court.

        Players detected outside this zone will be filtered out before tracking.
        This helps remove spectators, referees, and other non-players.

        Args:
            keypoints: Array of court corner keypoints, shape (N, 2) where N >= 4
                      First 4 points should be the court corners
        """
        if len(keypoints) < 4:
            raise ValueError("Need at least 4 keypoints to define court zone")

        # Use first 4 corners to create polygon (clockwise or counter-clockwise)
        polygon = keypoints[:4].astype(np.float32)

        # Create polygon zone
        self.court_zone = sv.PolygonZone(
            polygon=polygon,
            frame_resolution_wh=None  # Will be inferred from detections
        )

    def update(self, detections: sv.Detections) -> sv.Detections:
        """
        Update tracker with new detections from current frame.

        Args:
            detections: Player detections from current frame

        Returns:
            Detections with tracker_id assigned to each detection
        """
        self.frame_count += 1

        # Filter by court zone if set
        if self.court_zone is not None and len(detections) > 0:
            # Use foot position (bottom center of bbox) for zone filtering
            foot_positions = self._get_foot_positions(detections)
            mask = self.court_zone.trigger(detections=detections)
            detections = detections[mask]

        # Update ByteTrack
        tracked_detections = self.byte_tracker.update_with_detections(detections)

        # Update track history
        self._update_history(tracked_detections)

        return tracked_detections

    def _get_foot_positions(self, detections: sv.Detections) -> np.ndarray:
        """
        Get foot positions (bottom center) of bounding boxes.

        Args:
            detections: Player detections

        Returns:
            Array of shape (N, 2) with (x, y) foot positions
        """
        foot_positions = []
        for bbox in detections.xyxy:
            x_center = (bbox[0] + bbox[2]) / 2
            y_bottom = bbox[3]
            foot_positions.append([x_center, y_bottom])

        return np.array(foot_positions)

    def _update_history(self, tracked_detections: sv.Detections):
        """
        Update track history with current frame data.

        Args:
            tracked_detections: Detections with tracker IDs
        """
        if tracked_detections.tracker_id is None or len(tracked_detections) == 0:
            return

        for i, tracker_id in enumerate(tracked_detections.tracker_id):
            bbox = tracked_detections.xyxy[i]
            confidence = tracked_detections.confidence[i] if tracked_detections.confidence is not None else 1.0

            # Get foot position
            foot_x = (bbox[0] + bbox[2]) / 2
            foot_y = bbox[3]

            history_entry = {
                'frame': self.frame_count,
                'bbox': bbox.tolist(),
                'foot_position': (foot_x, foot_y),
                'confidence': float(confidence)
            }

            self.track_history[int(tracker_id)].append(history_entry)

    def get_track_history(self, tracker_id: int, num_frames: int = 30) -> List[Dict]:
        """
        Get recent history for a specific track.

        Args:
            tracker_id: ID of the track
            num_frames: Number of recent frames to retrieve

        Returns:
            List of history entries (dicts with frame, bbox, position, confidence)
        """
        if tracker_id not in self.track_history:
            return []

        return self.track_history[tracker_id][-num_frames:]

    def get_active_track_ids(self) -> List[int]:
        """
        Get list of currently active track IDs.

        Returns:
            List of active tracker IDs
        """
        return list(self.track_history.keys())

    def get_track_trajectory(self, tracker_id: int, num_frames: int = 30) -> List[Tuple[float, float]]:
        """
        Get trajectory (foot positions) for a specific track.

        Args:
            tracker_id: ID of the track
            num_frames: Number of recent frames to retrieve

        Returns:
            List of (x, y) foot positions
        """
        history = self.get_track_history(tracker_id, num_frames)
        return [entry['foot_position'] for entry in history]

    def get_track_duration(self, tracker_id: int) -> int:
        """
        Get duration (number of frames) for a specific track.

        Args:
            tracker_id: ID of the track

        Returns:
            Number of frames the track has been active
        """
        if tracker_id not in self.track_history:
            return 0

        return len(self.track_history[tracker_id])

    def calculate_track_distance(self, tracker_id: int) -> float:
        """
        Calculate total distance traveled by a track.

        Args:
            tracker_id: ID of the track

        Returns:
            Total distance in pixels
        """
        trajectory = self.get_track_trajectory(tracker_id)

        if len(trajectory) < 2:
            return 0.0

        total_distance = 0.0
        for i in range(len(trajectory) - 1):
            p1 = trajectory[i]
            p2 = trajectory[i + 1]
            distance = np.sqrt((p2[0] - p1[0])**2 + (p2[1] - p1[1])**2)
            total_distance += distance

        return total_distance

    def get_track_velocity(self, tracker_id: int, window_size: int = 5) -> Optional[Tuple[float, float]]:
        """
        Calculate average velocity for a track over recent frames.

        Args:
            tracker_id: ID of the track
            window_size: Number of frames to average over

        Returns:
            (vx, vy) velocity in pixels/frame or None
        """
        trajectory = self.get_track_trajectory(tracker_id, num_frames=window_size + 1)

        if len(trajectory) < 2:
            return None

        # Calculate displacement
        p_start = trajectory[0]
        p_end = trajectory[-1]

        dx = p_end[0] - p_start[0]
        dy = p_end[1] - p_start[1]

        # Calculate velocity
        frames = len(trajectory) - 1
        vx = dx / frames
        vy = dy / frames

        return (vx, vy)

    def get_statistics(self) -> Dict[str, any]:
        """
        Get tracking statistics.

        Returns:
            Dictionary with total tracks, active tracks, frame count, etc.
        """
        active_tracks = len(self.track_history)

        # Calculate average track duration
        if active_tracks > 0:
            total_duration = sum(len(history) for history in self.track_history.values())
            avg_duration = total_duration / active_tracks
        else:
            avg_duration = 0

        return {
            'frame_count': self.frame_count,
            'total_tracks': active_tracks,
            'active_track_ids': self.get_active_track_ids(),
            'average_track_duration': avg_duration,
            'has_court_zone': self.court_zone is not None
        }

    def reset(self):
        """Reset tracker state (clear all tracks and history)."""
        self.byte_tracker = sv.ByteTrack(
            track_activation_threshold=self.track_activation_threshold,
            lost_track_buffer=self.lost_track_buffer,
            minimum_matching_threshold=self.minimum_matching_threshold,
            minimum_consecutive_frames=self.minimum_consecutive_frames
        )
        self.track_history.clear()
        self.frame_count = 0

    def __repr__(self) -> str:
        """String representation of tracker state."""
        stats = self.get_statistics()
        return (f"PlayerTracker("
                f"frames={stats['frame_count']}, "
                f"tracks={stats['total_tracks']}, "
                f"zone={'enabled' if stats['has_court_zone'] else 'disabled'})")


class PlayerTrackingAnalyzer:
    """
    Advanced analytics for player tracking data.

    Provides higher-level analysis of player movements including court coverage,
    speed analysis, and player interaction patterns.
    """

    def __init__(self, player_tracker: PlayerTracker):
        self.tracker = player_tracker

    def get_player_court_coverage(self, tracker_id: int, grid_size: Tuple[int, int] = (10, 20)) -> np.ndarray:
        """
        Calculate heatmap of court coverage for a player.

        Args:
            tracker_id: ID of the player track
            grid_size: (width, height) of coverage grid

        Returns:
            2D array representing coverage heatmap
        """
        trajectory = self.tracker.get_track_trajectory(tracker_id)

        if not trajectory:
            return np.zeros(grid_size)

        # Find bounding box of all positions
        positions = np.array(trajectory)
        x_min, y_min = positions.min(axis=0)
        x_max, y_max = positions.max(axis=0)

        # Create heatmap
        heatmap = np.zeros(grid_size)

        for x, y in trajectory:
            # Normalize to grid coordinates
            grid_x = int((x - x_min) / (x_max - x_min + 1) * (grid_size[0] - 1))
            grid_y = int((y - y_min) / (y_max - y_min + 1) * (grid_size[1] - 1))

            # Clamp to grid bounds
            grid_x = np.clip(grid_x, 0, grid_size[0] - 1)
            grid_y = np.clip(grid_y, 0, grid_size[1] - 1)

            heatmap[grid_y, grid_x] += 1

        return heatmap

    def get_player_speed_profile(self, tracker_id: int) -> Dict[str, float]:
        """
        Calculate speed statistics for a player.

        Args:
            tracker_id: ID of the player track

        Returns:
            Dictionary with min, max, average, and median speed
        """
        trajectory = self.tracker.get_track_trajectory(tracker_id)

        if len(trajectory) < 2:
            return {
                'min_speed': 0.0,
                'max_speed': 0.0,
                'avg_speed': 0.0,
                'median_speed': 0.0
            }

        # Calculate speeds between consecutive positions
        speeds = []
        for i in range(len(trajectory) - 1):
            p1 = trajectory[i]
            p2 = trajectory[i + 1]
            speed = np.sqrt((p2[0] - p1[0])**2 + (p2[1] - p1[1])**2)
            speeds.append(speed)

        speeds = np.array(speeds)

        return {
            'min_speed': float(speeds.min()),
            'max_speed': float(speeds.max()),
            'avg_speed': float(speeds.mean()),
            'median_speed': float(np.median(speeds))
        }

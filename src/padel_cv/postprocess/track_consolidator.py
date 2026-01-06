"""
Track consolidator for merging fragmented player tracks.

This module implements spatial-temporal clustering to consolidate multiple
fragmented track IDs into a smaller set of IDs representing physical players.
"""

from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional
import pandas as pd
import numpy as np
from collections import defaultdict

from .config import ConsolidationConfig


@dataclass
class TrackSegment:
    """
    Represents a contiguous track segment for a single player ID.

    Attributes:
        id: Player track ID
        frames: List of frame numbers where this track appears
        positions: List of (x, y) positions in world coordinates (meters)
        start_frame: First frame of this track
        end_frame: Last frame of this track
        duration: Number of frames in this track
        mean_position: Average (x, y) position across all frames
        quadrant: Court quadrant assignment ('top_left', 'top_right', etc.)
    """
    id: int
    frames: List[int]
    positions: List[Tuple[float, float]]
    start_frame: int
    end_frame: int
    duration: int
    mean_position: Tuple[float, float]
    quadrant: str

    def get_initial_velocity(self, window_size: int = 5) -> float:
        """
        Calculate velocity magnitude from first N frames.

        Args:
            window_size: Number of frames to average over

        Returns:
            Average velocity in m/s (assuming 30 fps)
        """
        if len(self.positions) < 2:
            return 0.0

        # Take first window_size frames
        window = min(window_size, len(self.positions) - 1)
        velocities = []

        for i in range(window):
            p1 = self.positions[i]
            p2 = self.positions[i + 1]
            dist = np.sqrt((p2[0] - p1[0])**2 + (p2[1] - p1[1])**2)
            # Assume 30 fps: velocity = distance / (1/30) = distance * 30
            velocities.append(dist * 30.0)

        return np.mean(velocities) if velocities else 0.0

    def get_final_velocity(self, window_size: int = 5) -> float:
        """
        Calculate velocity magnitude from last N frames.

        Args:
            window_size: Number of frames to average over

        Returns:
            Average velocity in m/s (assuming 30 fps)
        """
        if len(self.positions) < 2:
            return 0.0

        # Take last window_size frames
        window = min(window_size, len(self.positions) - 1)
        velocities = []

        for i in range(len(self.positions) - window - 1, len(self.positions) - 1):
            p1 = self.positions[i]
            p2 = self.positions[i + 1]
            dist = np.sqrt((p2[0] - p1[0])**2 + (p2[1] - p1[1])**2)
            velocities.append(dist * 30.0)

        return np.mean(velocities) if velocities else 0.0


def assign_quadrant(x: float, y: float, x_split: float = 5.0, y_split: float = 10.0, tolerance: float = 0.5) -> str:
    """
    Assign a position to a court quadrant.

    Padel court is 10m × 20m, divided into 4 quadrants:
    - top_left: x < 5.0, y < 10.0
    - top_right: x > 5.0, y < 10.0
    - bottom_left: x < 5.0, y > 10.0
    - bottom_right: x > 5.0, y > 10.0

    Args:
        x: X coordinate in meters
        y: Y coordinate in meters
        x_split: X-axis split point
        y_split: Y-axis split point
        tolerance: Tolerance buffer for boundaries

    Returns:
        Quadrant name ('top_left', 'top_right', 'bottom_left', 'bottom_right')
    """
    if x < x_split - tolerance:
        if y < y_split - tolerance:
            return 'top_left'
        else:
            return 'bottom_left'
    else:
        if y < y_split - tolerance:
            return 'top_right'
        else:
            return 'bottom_right'


def calculate_distance(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    """Calculate Euclidean distance between two points"""
    return np.sqrt((p2[0] - p1[0])**2 + (p2[1] - p1[1])**2)


def extract_player_ids(df: pd.DataFrame) -> List[int]:
    """
    Extract all unique player IDs from DataFrame columns.

    Args:
        df: DataFrame with player_X_x_world and player_X_y_world columns

    Returns:
        List of unique player IDs
    """
    player_cols = [col for col in df.columns if col.startswith('player_') and col.endswith('_x_world')]
    player_ids = [int(col.split('_')[1]) for col in player_cols]
    return sorted(set(player_ids))


class TrackConsolidator:
    """
    Consolidates fragmented player tracks using spatial-temporal clustering.

    The algorithm uses a multi-pass strategy:
    1. Spatial Clustering: Assign tracks to court quadrants
    2. Temporal Gap Analysis: Merge tracks with small time gaps
    3. Velocity Continuity: Check velocity compatibility
    4. Noise Filtering: Remove brief tracks
    """

    def __init__(self, config: ConsolidationConfig):
        self.config = config

    def consolidate(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[int, int]]:
        """
        Main entry point for track consolidation.

        Args:
            df: DataFrame with tracking data

        Returns:
            Tuple of (consolidated DataFrame, consolidation map {old_id → new_id})
        """
        # Extract track segments
        tracks = self.extract_track_segments(df)

        if not tracks:
            return df, {}

        # Pass 1: Group by quadrant and merge within quadrants
        quadrant_groups = self.group_by_quadrant(tracks)

        consolidation_map = {}

        for quadrant, quad_tracks in quadrant_groups.items():
            quad_map = self.merge_within_quadrant(quad_tracks)
            consolidation_map.update(quad_map)

        # Pass 2: Try cross-quadrant merges (for players who move across court)
        # Sort all tracks by start frame
        all_tracks_sorted = sorted(tracks, key=lambda t: t.start_frame)

        changed = True
        while changed:
            changed = False
            for i in range(len(all_tracks_sorted) - 1):
                track1 = all_tracks_sorted[i]
                track2 = all_tracks_sorted[i + 1]

                # Skip if already merged
                if consolidation_map[track1.id] == consolidation_map[track2.id]:
                    continue

                # Try to merge across quadrants
                if self.can_merge(track1, track2):
                    # Merge track2 into track1's group
                    target_id = consolidation_map[track1.id]
                    if consolidation_map[track2.id] != target_id:
                        consolidation_map[track2.id] = target_id
                        changed = True

        # Apply consolidation to DataFrame
        df_consolidated = self.apply_consolidation_map(df, consolidation_map)

        return df_consolidated, consolidation_map

    def extract_track_segments(self, df: pd.DataFrame) -> List[TrackSegment]:
        """
        Parse DataFrame into TrackSegment objects.

        Args:
            df: DataFrame with tracking data

        Returns:
            List of TrackSegment objects
        """
        player_ids = extract_player_ids(df)
        tracks = []

        for player_id in player_ids:
            x_col = f'player_{player_id}_x_world'
            y_col = f'player_{player_id}_y_world'

            # Get frames where this player appears
            valid_mask = df[x_col].notna() & df[y_col].notna()
            frames = df[valid_mask]['frame'].tolist()
            positions = list(zip(df[valid_mask][x_col], df[valid_mask][y_col]))

            if not frames:
                continue

            # Calculate metadata
            start_frame = min(frames)
            end_frame = max(frames)
            duration = len(frames)
            mean_x = np.mean([p[0] for p in positions])
            mean_y = np.mean([p[1] for p in positions])
            mean_position = (mean_x, mean_y)

            quadrant = assign_quadrant(
                mean_x, mean_y,
                self.config.quadrant_split_x,
                self.config.quadrant_split_y,
                self.config.quadrant_tolerance
            )

            track = TrackSegment(
                id=player_id,
                frames=frames,
                positions=positions,
                start_frame=start_frame,
                end_frame=end_frame,
                duration=duration,
                mean_position=mean_position,
                quadrant=quadrant
            )

            # Filter noise tracks
            if duration >= self.config.min_track_duration_frames:
                tracks.append(track)

        return tracks

    def group_by_quadrant(self, tracks: List[TrackSegment]) -> Dict[str, List[TrackSegment]]:
        """
        Group tracks by court quadrant.

        Args:
            tracks: List of TrackSegment objects

        Returns:
            Dictionary mapping quadrant names to lists of tracks
        """
        quadrant_groups = defaultdict(list)

        for track in tracks:
            quadrant_groups[track.quadrant].append(track)

        return dict(quadrant_groups)

    def merge_within_quadrant(self, tracks: List[TrackSegment]) -> Dict[int, int]:
        """
        Create consolidation map for tracks in same quadrant.

        Uses iterative merging to consolidate temporally adjacent tracks.

        Args:
            tracks: List of TrackSegment objects in same quadrant

        Returns:
            Dictionary mapping old IDs to new IDs
        """
        if not tracks:
            return {}

        if len(tracks) == 1:
            return {tracks[0].id: tracks[0].id}

        # Sort by start frame
        tracks_sorted = sorted(tracks, key=lambda t: t.start_frame)

        # Initialize consolidation map - each track starts mapped to itself
        consolidation_map = {track.id: track.id for track in tracks_sorted}

        # Iteratively try to merge adjacent tracks
        # Keep merging until no more merges are possible
        changed = True
        while changed:
            changed = False

            for i in range(len(tracks_sorted) - 1):
                track1 = tracks_sorted[i]
                track2 = tracks_sorted[i + 1]

                # Check if these tracks can merge
                if self.can_merge(track1, track2):
                    # Merge track2 into track1's group
                    # Find what track1 is currently mapped to
                    target_id = consolidation_map[track1.id]

                    # Map track2 to the same target
                    if consolidation_map[track2.id] != target_id:
                        consolidation_map[track2.id] = target_id
                        changed = True

        return consolidation_map

    def can_merge(self, track1: TrackSegment, track2: TrackSegment) -> bool:
        """
        Check if two tracks can be merged.

        Args:
            track1: First track segment (earlier in time)
            track2: Second track segment (later in time)

        Returns:
            True if tracks should be merged, False otherwise
        """
        # Don't merge track with itself
        if track1.id == track2.id:
            return False

        # Determine which track is earlier
        if track1.start_frame < track2.start_frame:
            earlier_track = track1
            later_track = track2
        else:
            earlier_track = track2
            later_track = track1

        # Temporal gap check: gap between end of earlier track and start of later track
        time_gap = later_track.start_frame - earlier_track.end_frame

        if time_gap > self.config.max_time_gap_frames:
            return False

        # Spatial distance check at junction
        pos1 = earlier_track.positions[-1]  # Last position of earlier track
        pos2 = later_track.positions[0]     # First position of later track

        spatial_dist = calculate_distance(pos1, pos2)
        if spatial_dist > self.config.max_spatial_gap_meters:
            return False

        # Velocity continuity check (if enabled)
        if self.config.check_velocity_continuity:
            v1 = earlier_track.get_final_velocity()
            v2 = later_track.get_initial_velocity()

            velocity_diff = abs(v2 - v1)
            if velocity_diff > self.config.max_velocity_change_mps:
                return False

        return True

    def apply_consolidation_map(self, df: pd.DataFrame, consolidation_map: Dict[int, int]) -> pd.DataFrame:
        """
        Apply consolidation map to rename player IDs in DataFrame.

        Args:
            df: Original DataFrame
            consolidation_map: Dictionary mapping old IDs to new IDs

        Returns:
            DataFrame with consolidated player IDs
        """
        df_consolidated = df.copy()

        # Get all player IDs from DataFrame
        all_player_ids = extract_player_ids(df)

        # Drop noise tracks that were filtered out (not in consolidation_map)
        for player_id in all_player_ids:
            if player_id not in consolidation_map:
                x_col = f'player_{player_id}_x_world'
                y_col = f'player_{player_id}_y_world'
                if x_col in df_consolidated.columns and y_col in df_consolidated.columns:
                    df_consolidated = df_consolidated.drop(columns=[x_col, y_col])

        # Group IDs by their new ID
        new_id_groups = defaultdict(list)
        for old_id, new_id in consolidation_map.items():
            new_id_groups[new_id].append(old_id)

        # For each new ID, merge data from all old IDs
        for new_id, old_ids in new_id_groups.items():
            # If only one old ID maps to this new ID, just rename
            if len(old_ids) == 1 and old_ids[0] == new_id:
                continue  # No change needed

            x_new_col = f'player_{new_id}_x_world'
            y_new_col = f'player_{new_id}_y_world'

            # Merge data from all old IDs
            for old_id in old_ids:
                if old_id == new_id:
                    continue  # Skip renaming to self

                x_old_col = f'player_{old_id}_x_world'
                y_old_col = f'player_{old_id}_y_world'

                # Copy data from old ID to new ID where new ID is NaN
                mask = df_consolidated[x_new_col].isna() & df_consolidated[x_old_col].notna()
                df_consolidated.loc[mask, x_new_col] = df_consolidated.loc[mask, x_old_col]
                df_consolidated.loc[mask, y_new_col] = df_consolidated.loc[mask, y_old_col]

                # Drop old ID columns
                df_consolidated = df_consolidated.drop(columns=[x_old_col, y_old_col])

        return df_consolidated

"""
Main pipeline orchestrator for Padel CV Analytics.

Integrates all detection, tracking, transformation, and visualization modules
into a cohesive end-to-end video processing pipeline.
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple
import pandas as pd
from tqdm import tqdm
import time

from .detection.ball_detector import BallDetector
from .detection.player_detector import PlayerDetector
from .detection.court_detector import CourtCalibrator
from .tracking.ball_tracker import BallTracker
from .tracking.player_tracker import PlayerTracker
from .transform.homography import HomographyEngine
from .transform.court_model import PadelCourtModel
from .visualization.annotator import PadelAnnotator, AnnotationConfig
from .visualization.court_2d import Court2DVisualizer, Court2DConfig
from .utils.video_io import VideoReader, VideoWriter
from .utils.config import PipelineConfig


class PadelPipeline:
    """
    Main pipeline orchestrator for Phase 1 MVP.

    Orchestrates the complete padel computer vision pipeline including:
    - Court calibration and homography computation
    - Ball detection and tracking with TrackNetV2
    - Player detection and tracking with YOLOv8 + ByteTrack
    - Coordinate transformation to real-world court coordinates
    - Frame annotation and 2D court visualization
    - Data export to CSV

    Args:
        config: PipelineConfig instance with all settings

    Example:
        >>> from padel_cv.utils.config import PipelineConfig
        >>> config = PipelineConfig.from_yaml("config/pipeline.yaml")
        >>> pipeline = PadelPipeline(config)
        >>> pipeline.run()
    """

    def __init__(self, config: PipelineConfig):
        """
        Initialize pipeline with configuration.

        Args:
            config: PipelineConfig instance
        """
        self.config = config

        # Initialize components (lazy loading for performance)
        self.ball_detector: Optional[BallDetector] = None
        self.player_detector: Optional[PlayerDetector] = None
        self.ball_tracker: Optional[BallTracker] = None
        self.player_tracker: Optional[PlayerTracker] = None
        self.homography: Optional[HomographyEngine] = None
        self.annotator: Optional[PadelAnnotator] = None
        self.court_2d: Optional[Court2DVisualizer] = None

        # Court model
        self.court_model = PadelCourtModel()

        # Data collection
        self.frame_data: List[Dict] = []

        # Performance tracking
        self.processing_stats: Dict[str, Any] = {}

    def _initialize_components(self):
        """Initialize all pipeline components."""
        print("Initializing pipeline components...")

        # Ball detector
        print("  - Loading ball detector (TrackNetV2)...")
        self.ball_detector = BallDetector(
            model_path=self.config.ball_detection.model_path,
            device=self.config.processing.device,
            confidence_threshold=self.config.ball_detection.confidence_threshold,
            seq_len=8,  # TrackNetV2 uses 8-frame sequences
            bg_mode="concat"  # Use background concatenation mode
        )

        # Player detector
        print("  - Loading player detector (YOLOv8)...")
        self.player_detector = PlayerDetector(
            model_name=self.config.player_detection.model_name,
            confidence=self.config.player_detection.confidence_threshold,
            device=self.config.processing.device
        )

        # Trackers
        print("  - Initializing trackers...")
        self.ball_tracker = BallTracker(
            buffer_size=self.config.ball_tracking.buffer_size,
            interpolate_max_gap=self.config.ball_tracking.interpolate_max_gap
        )

        self.player_tracker = PlayerTracker(
            track_activation_threshold=self.config.player_tracking.track_activation_threshold,
            lost_track_buffer=self.config.player_tracking.lost_track_buffer,
            minimum_matching_threshold=self.config.player_tracking.minimum_matching_threshold
        )

        # Homography
        self.homography = HomographyEngine(self.court_model)

        # Visualizers
        print("  - Initializing visualizers...")
        annotation_config = AnnotationConfig(
            show_player_boxes=self.config.visualization.show_player_boxes,
            show_player_labels=self.config.visualization.show_player_labels,
            show_player_traces=self.config.visualization.show_player_traces,
            show_ball=self.config.visualization.show_ball,
            show_ball_trajectory=self.config.visualization.show_ball_trajectory,
            show_court_keypoints=self.config.visualization.show_court_keypoints
        )
        self.annotator = PadelAnnotator(config=annotation_config)

        court_2d_config = Court2DConfig(
            canvas_width=self.config.visualization.court_2d_canvas_size[0],
            canvas_height=self.config.visualization.court_2d_canvas_size[1]
        )
        self.court_2d = Court2DVisualizer(self.court_model, config=court_2d_config)

        print("All components initialized successfully!\n")

    def run(self):
        """
        Execute full pipeline on input video.

        Performs complete processing:
        1. Load video
        2. Court calibration (manual or load saved)
        3. Process all frames (detect → track → transform)
        4. Visualize and annotate
        5. Export results
        """
        print("=" * 70)
        print("PADEL CV PIPELINE - Phase 1 MVP")
        print("=" * 70)
        print(f"Input video: {self.config.input.video_path}")
        print(f"Output video: {self.config.output.video_path}")
        print(f"Device: {self.config.processing.device}")
        print("=" * 70 + "\n")

        # Initialize components
        self._initialize_components()

        # Step 1: Load video
        print("Step 1: Loading video...")
        video_reader = VideoReader(self.config.input.video_path)
        video_info = video_reader.video_info

        # Read frames (or subset if max_frames specified)
        if self.config.input.max_frames is not None:
            print(f"Reading first {self.config.input.max_frames} frames...")
            frames = video_reader.read_frames(max_frames=self.config.input.max_frames)
        else:
            print(f"Reading all frames ({video_info.total_frames} frames)...")
            frames = video_reader.read_frames()

        print(f"Loaded {len(frames)} frames\n")

        # Step 2: Court calibration
        print("Step 2: Court calibration...")
        court_keypoints = self._calibrate_court(frames[0])
        print("Homography matrix computed")
        print(f"Calibration quality: {self.homography.get_calibration_quality()}\n")

        # Step 2.5: Compute background for ball detection
        print("Step 2.5: Computing background for ball detection...")
        background = self.ball_detector.compute_background(frames, max_samples=100)
        print(f"Background computed from {min(100, len(frames))} sampled frames\n")

        # Step 3: Process frames
        print("Step 3: Processing frames...")
        annotated_frames, court_2d_frames = self._process_frames(frames)
        print("Frame processing complete!\n")

        # Step 4: Save outputs
        print("Step 4: Saving outputs...")
        self._save_outputs(annotated_frames, court_2d_frames, video_info)
        print("All outputs saved!\n")

        # Step 5: Print statistics
        self._print_statistics()

        print("=" * 70)
        print("PIPELINE COMPLETE!")
        print("=" * 70)

    def _calibrate_court(self, first_frame: np.ndarray) -> np.ndarray:
        """
        Calibrate court using manual selection or load saved keypoints.

        Args:
            first_frame: First frame for calibration

        Returns:
            Court keypoints array (12, 2)
        """
        # Initialize calibrator
        calibrator = CourtCalibrator()

        # Try to load saved keypoints if cache path configured
        keypoints_cache = self.config.court.keypoints_cache_path
        if keypoints_cache and Path(keypoints_cache).exists():
            print(f"Loading saved keypoints from {keypoints_cache}")
            keypoints = calibrator.load_keypoints(keypoints_cache)
        else:
            print("Starting manual calibration...")
            print("Please click on the 12 court keypoints as instructed.")
            keypoints = calibrator.calibrate(first_frame)

            # Save keypoints if cache path configured
            if keypoints_cache:
                calibrator.save_keypoints(keypoints, keypoints_cache)

        # Compute homography
        self.homography.compute_homography(keypoints)

        # Set court zone for player tracker
        self.player_tracker.set_court_zone(keypoints)

        return keypoints

    def _process_frames(self,
                       frames: List[np.ndarray]) -> tuple[List[np.ndarray], List[np.ndarray]]:
        """
        Process all frames through detection, tracking, and visualization pipeline.

        Args:
            frames: List of video frames

        Returns:
            Tuple of (annotated_frames, court_2d_frames)
        """
        annotated_frames = []
        court_2d_frames = []

        start_time = time.time()

        # Process frames (start at index 2 for ball detector which needs 3 frames)
        for frame_idx in tqdm(range(2, len(frames)), desc="Processing frames"):
            frame = frames[frame_idx]

            # Detect ball (needs 3 consecutive frames)
            ball_pos = self._detect_ball(frames, frame_idx)

            # Track ball
            ball_pos_tracked = self.ball_tracker.update(ball_pos)

            # Detect players
            player_detections = self.player_detector.detect_frame(frame)

            # Track players
            player_detections = self.player_tracker.update(player_detections)

            # Transform coordinates to world space
            player_world_positions = self._transform_player_positions(player_detections)
            ball_world_pos = self._transform_ball_position(ball_pos_tracked)

            # Collect data for CSV
            self._collect_frame_data(
                frame_idx,
                player_detections,
                player_world_positions,
                ball_pos_tracked,
                ball_world_pos
            )

            # Visualize frame
            annotated = self._annotate_frame(
                frame,
                player_detections,
                ball_pos_tracked,
                frame_idx
            )
            annotated_frames.append(annotated)

            # Create 2D court visualization
            court_2d = self._create_court_2d_frame(
                player_world_positions,
                player_detections.tracker_id if player_detections.tracker_id is not None else [],
                ball_world_pos
            )
            court_2d_frames.append(court_2d)

        # Calculate processing statistics
        elapsed_time = time.time() - start_time
        fps = len(annotated_frames) / elapsed_time

        self.processing_stats = {
            'total_frames': len(annotated_frames),
            'elapsed_time': elapsed_time,
            'fps': fps,
            'ball_stats': self.ball_tracker.get_statistics(),
            'player_stats': self.player_tracker.get_statistics()
        }

        return annotated_frames, court_2d_frames

    def _detect_ball(self, frames: List[np.ndarray], frame_idx: int) -> Optional[tuple]:
        """
        Detect ball in current frame.

        Args:
            frames: All frames
            frame_idx: Current frame index

        Returns:
            Ball (x, y) position or None
        """
        prev_prev = frames[frame_idx - 2]
        prev = frames[frame_idx - 1]
        current = frames[frame_idx]

        ball_positions = self.ball_detector.detect_batch([(prev_prev, prev, current)])
        return ball_positions[0] if ball_positions else None

    def _transform_player_positions(self,
                                   player_detections) -> List[Tuple[float, float]]:
        """
        Transform player pixel positions to world coordinates.

        Args:
            player_detections: Player detections with bboxes

        Returns:
            List of (x, y) world positions
        """
        player_world_positions = []

        if len(player_detections) == 0:
            return player_world_positions

        for bbox in player_detections.xyxy:
            # Get foot position (bottom center of bbox)
            foot_x = (bbox[0] + bbox[2]) / 2
            foot_y = bbox[3]

            # Transform to world coordinates
            world_pos = self.homography.pixel_to_world((foot_x, foot_y))
            player_world_positions.append(world_pos)

        return player_world_positions

    def _transform_ball_position(self,
                                ball_pixel_pos: Optional[Tuple[int, int]]) -> Optional[Tuple[float, float]]:
        """
        Transform ball pixel position to world coordinates.

        Args:
            ball_pixel_pos: Ball (x, y) in pixels or None

        Returns:
            Ball (x, y) in world coordinates or None
        """
        if ball_pixel_pos is None:
            return None

        return self.homography.pixel_to_world(ball_pixel_pos)

    def _annotate_frame(self,
                       frame: np.ndarray,
                       player_detections,
                       ball_position: Optional[Tuple[int, int]],
                       frame_number: int) -> np.ndarray:
        """
        Annotate frame with all visual elements.

        Args:
            frame: Input frame
            player_detections: Player detections
            ball_position: Ball position
            frame_number: Current frame number

        Returns:
            Annotated frame
        """
        # Get ball trajectory
        ball_trajectory = self.ball_tracker.get_trajectory(
            num_frames=self.config.visualization.trajectory_length
        )

        # Prepare statistics
        stats = {
            'num_players': len(player_detections),
            'ball_detected': ball_position is not None,
            'fps': self.processing_stats.get('fps', 0) if self.processing_stats else 0
        }

        # Annotate
        annotated = self.annotator.annotate_frame(
            frame=frame,
            player_detections=player_detections,
            ball_position=ball_position,
            ball_trajectory=ball_trajectory,
            frame_number=frame_number,
            stats=stats
        )

        return annotated

    def _create_court_2d_frame(self,
                              player_positions: List[Tuple[float, float]],
                              tracker_ids: List[int],
                              ball_position: Optional[Tuple[float, float]]) -> np.ndarray:
        """
        Create 2D court visualization frame.

        Args:
            player_positions: Player world positions
            tracker_ids: Player IDs
            ball_position: Ball world position

        Returns:
            2D court canvas
        """
        canvas = self.court_2d.create_canvas()

        # Draw players
        canvas = self.court_2d.draw_players(canvas, player_positions, tracker_ids)

        # Draw ball
        canvas = self.court_2d.draw_ball(canvas, ball_position)

        return canvas

    def _collect_frame_data(self,
                           frame_idx: int,
                           player_detections,
                           player_world_positions: List[Tuple[float, float]],
                           ball_pixel_pos: Optional[Tuple[int, int]],
                           ball_world_pos: Optional[Tuple[float, float]]):
        """
        Collect frame data for CSV export.

        Args:
            frame_idx: Frame number
            player_detections: Player detections
            player_world_positions: Player positions in world coordinates
            ball_pixel_pos: Ball pixel position
            ball_world_pos: Ball world position
        """
        data_row = {
            'frame': frame_idx,
            'ball_x_world': ball_world_pos[0] if ball_world_pos else None,
            'ball_y_world': ball_world_pos[1] if ball_world_pos else None,
            'ball_x_pixel': ball_pixel_pos[0] if ball_pixel_pos else None,
            'ball_y_pixel': ball_pixel_pos[1] if ball_pixel_pos else None,
        }

        # Add player data
        if player_detections.tracker_id is not None and len(player_detections) > 0:
            for tracker_id, world_pos in zip(player_detections.tracker_id, player_world_positions):
                data_row[f'player_{tracker_id}_x_world'] = world_pos[0]
                data_row[f'player_{tracker_id}_y_world'] = world_pos[1]

        self.frame_data.append(data_row)

    def _save_outputs(self,
                     annotated_frames: List[np.ndarray],
                     court_2d_frames: List[np.ndarray],
                     video_info):
        """
        Save all pipeline outputs.

        Args:
            annotated_frames: Annotated video frames
            court_2d_frames: 2D court visualization frames
            video_info: Original video information
        """
        # Save annotated video
        print(f"  - Saving annotated video to {self.config.output.video_path}")
        self._save_video(annotated_frames, self.config.output.video_path, video_info)

        # Save 2D court video if configured
        if self.config.output.court_2d_video and court_2d_frames:
            print(f"  - Saving 2D court video to {self.config.output.court_2d_video}")
            # Create video info for 2D court (different dimensions)
            court_2d_height, court_2d_width = court_2d_frames[0].shape[:2]
            import supervision as sv
            court_2d_video_info = sv.VideoInfo(
                width=court_2d_width,
                height=court_2d_height,
                fps=video_info.fps,
                total_frames=len(court_2d_frames)
            )
            self._save_video(court_2d_frames, self.config.output.court_2d_video, court_2d_video_info)

        # Save CSV data
        print(f"  - Saving tracking data to {self.config.output.csv_path}")
        self._save_csv(self.config.output.csv_path)

    def _save_video(self, frames: List[np.ndarray], output_path: str, video_info):
        """Save frames as video file."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        writer = VideoWriter(str(output_path), video_info)
        writer.write_frames(frames)

    def _save_csv(self, output_path: str):
        """Save tracking data to CSV."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        df = pd.DataFrame(self.frame_data)
        df.to_csv(output_path, index=False)

        print(f"    Saved {len(df)} frames of data")

    def _print_statistics(self):
        """Print pipeline statistics."""
        print("\nPipeline Statistics:")
        print("-" * 50)
        print(f"Total frames processed: {self.processing_stats['total_frames']}")
        print(f"Processing time: {self.processing_stats['elapsed_time']:.2f}s")
        print(f"Average FPS: {self.processing_stats['fps']:.2f}")
        print()

        ball_stats = self.processing_stats['ball_stats']
        print("Ball Tracking:")
        print(f"  Detection rate: {ball_stats['detection_rate']:.1%}")
        print(f"  Interpolation rate: {ball_stats['interpolation_rate']:.1%}")
        print()

        player_stats = self.processing_stats['player_stats']
        print("Player Tracking:")
        print(f"  Total unique tracks: {player_stats['total_tracks']}")
        print(f"  Average track duration: {player_stats['average_track_duration']:.1f} frames")
        print("-" * 50)

"""
Frame annotation for visualization.

Provides comprehensive annotation capabilities for padel match frames including
player bounding boxes, ball trajectories, court overlays, and statistics.
Uses supervision library for efficient and clean visualizations.
"""

import cv2
import supervision as sv
import numpy as np
from typing import List, Optional, Tuple, Dict
from dataclasses import dataclass


@dataclass
class AnnotationConfig:
    """Configuration for frame annotations."""

    # Player annotation
    show_player_boxes: bool = True
    show_player_labels: bool = True
    show_player_traces: bool = True
    player_box_thickness: int = 2
    player_trace_length: int = 30
    player_trace_thickness: int = 2

    # Ball annotation
    show_ball: bool = True
    show_ball_trajectory: bool = True
    ball_radius: int = 8
    ball_trajectory_length: int = 15
    ball_trajectory_thickness: int = 2

    # Court annotation
    show_court_keypoints: bool = False
    show_court_lines: bool = False
    court_line_thickness: int = 2

    # Statistics overlay
    show_frame_number: bool = True
    show_detection_stats: bool = True

    # Colors (BGR format)
    player_color: Tuple[int, int, int] = (0, 255, 0)  # Green
    ball_color: Tuple[int, int, int] = (0, 255, 255)  # Yellow
    court_color: Tuple[int, int, int] = (255, 255, 255)  # White
    text_color: Tuple[int, int, int] = (255, 255, 255)  # White
    background_color: Tuple[int, int, int] = (0, 0, 0)  # Black


class PadelAnnotator:
    """
    Frame annotation using supervision library.

    Provides a unified interface for annotating padel match frames with
    players, ball, court overlays, and statistics. Uses supervision's
    annotators for clean and efficient visualizations.

    Args:
        config: AnnotationConfig instance with visualization settings

    Example:
        >>> annotator = PadelAnnotator()
        >>> annotated = annotator.annotate_frame(
        ...     frame=frame,
        ...     player_detections=detections,
        ...     ball_position=(320, 240),
        ...     ball_trajectory=trajectory
        ... )
    """

    def __init__(self, config: Optional[AnnotationConfig] = None):
        """
        Initialize annotator with configuration.

        Args:
            config: AnnotationConfig or None for defaults
        """
        self.config = config if config else AnnotationConfig()

        # Initialize supervision annotators
        self.box_annotator = sv.BoxAnnotator(
            thickness=self.config.player_box_thickness,
            text_thickness=1,
            text_scale=0.5
        )

        self.trace_annotator = sv.TraceAnnotator(
            thickness=self.config.player_trace_thickness,
            trace_length=self.config.player_trace_length
        )

        self.label_annotator = sv.LabelAnnotator(
            text_thickness=1,
            text_scale=0.5,
            text_padding=5
        )

    def annotate_frame(self,
                      frame: np.ndarray,
                      player_detections: Optional[sv.Detections] = None,
                      ball_position: Optional[Tuple[int, int]] = None,
                      ball_trajectory: Optional[List[Optional[Tuple[int, int]]]] = None,
                      court_keypoints: Optional[np.ndarray] = None,
                      frame_number: Optional[int] = None,
                      stats: Optional[Dict] = None) -> np.ndarray:
        """
        Annotate frame with all visualization elements.

        Args:
            frame: Input frame (BGR)
            player_detections: Player detections with tracker_id
            ball_position: Current ball (x, y) or None
            ball_trajectory: Recent ball trajectory points
            court_keypoints: Court calibration keypoints
            frame_number: Current frame number
            stats: Dictionary with statistics to display

        Returns:
            Annotated frame
        """
        annotated = frame.copy()

        # Annotate court (if requested and available)
        if court_keypoints is not None:
            if self.config.show_court_keypoints:
                annotated = self.annotate_court_keypoints(annotated, court_keypoints)

            if self.config.show_court_lines:
                annotated = self.annotate_court_lines(annotated, court_keypoints)

        # Annotate players (if available)
        if player_detections is not None and len(player_detections) > 0:
            annotated = self.annotate_players(annotated, player_detections)

        # Annotate ball (if available)
        if ball_position is not None or ball_trajectory is not None:
            annotated = self.annotate_ball(
                annotated,
                ball_position,
                ball_trajectory
            )

        # Annotate statistics overlay
        if self.config.show_frame_number and frame_number is not None:
            annotated = self._draw_frame_number(annotated, frame_number)

        if self.config.show_detection_stats and stats is not None:
            annotated = self._draw_statistics(annotated, stats)

        return annotated

    def annotate_players(self,
                        frame: np.ndarray,
                        detections: sv.Detections) -> np.ndarray:
        """
        Annotate frame with player bounding boxes, labels, and traces.

        Args:
            frame: Input frame
            detections: Player detections with tracker_id

        Returns:
            Annotated frame
        """
        annotated = frame.copy()

        if len(detections) == 0:
            return annotated

        # Draw bounding boxes
        if self.config.show_player_boxes:
            annotated = self.box_annotator.annotate(
                scene=annotated,
                detections=detections
            )

        # Draw traces (movement trails)
        if self.config.show_player_traces:
            annotated = self.trace_annotator.annotate(
                scene=annotated,
                detections=detections
            )

        # Draw labels with tracker IDs
        if self.config.show_player_labels and detections.tracker_id is not None:
            labels = [f"Player {tracker_id}" for tracker_id in detections.tracker_id]

            annotated = self.label_annotator.annotate(
                scene=annotated,
                detections=detections,
                labels=labels
            )

        return annotated

    def annotate_ball(self,
                     frame: np.ndarray,
                     ball_position: Optional[Tuple[int, int]],
                     trajectory: Optional[List[Optional[Tuple[int, int]]]] = None) -> np.ndarray:
        """
        Annotate ball position and trajectory.

        Args:
            frame: Input frame
            ball_position: Current (x, y) or None
            trajectory: Recent trajectory points

        Returns:
            Annotated frame
        """
        annotated = frame.copy()

        # Draw trajectory trail
        if self.config.show_ball_trajectory and trajectory is not None:
            annotated = self._draw_ball_trajectory(annotated, trajectory)

        # Draw current ball position
        if self.config.show_ball and ball_position is not None:
            annotated = self._draw_ball_position(annotated, ball_position)

        return annotated

    def _draw_ball_trajectory(self,
                             frame: np.ndarray,
                             trajectory: List[Optional[Tuple[int, int]]]) -> np.ndarray:
        """
        Draw ball trajectory trail with fading effect.

        Args:
            frame: Input frame
            trajectory: List of recent ball positions

        Returns:
            Frame with trajectory drawn
        """
        annotated = frame.copy()

        # Filter out None values
        valid_points = [p for p in trajectory if p is not None]

        if len(valid_points) < 2:
            return annotated

        # Draw trajectory with fading effect
        for i in range(len(valid_points) - 1):
            pt1 = tuple(map(int, valid_points[i]))
            pt2 = tuple(map(int, valid_points[i + 1]))

            # Calculate alpha for fading (recent points brighter)
            alpha = (i + 1) / len(valid_points)

            # Interpolate color based on alpha
            color = tuple(int(c * alpha) for c in self.config.ball_color)

            cv2.line(
                annotated,
                pt1,
                pt2,
                color,
                self.config.ball_trajectory_thickness
            )

        return annotated

    def _draw_ball_position(self,
                           frame: np.ndarray,
                           position: Tuple[int, int]) -> np.ndarray:
        """
        Draw current ball position with circle and highlight.

        Args:
            frame: Input frame
            position: Ball (x, y) position

        Returns:
            Frame with ball drawn
        """
        annotated = frame.copy()

        # Draw filled circle
        cv2.circle(
            annotated,
            position,
            self.config.ball_radius,
            self.config.ball_color,
            -1
        )

        # Draw outer ring for emphasis
        cv2.circle(
            annotated,
            position,
            self.config.ball_radius + 4,
            self.config.ball_color,
            2
        )

        return annotated

    def annotate_court_keypoints(self,
                                 frame: np.ndarray,
                                 keypoints: np.ndarray) -> np.ndarray:
        """
        Draw court calibration keypoints.

        Args:
            frame: Input frame
            keypoints: Array of keypoints (N, 2)

        Returns:
            Annotated frame
        """
        annotated = frame.copy()

        for i, pt in enumerate(keypoints):
            # Draw keypoint circle
            cv2.circle(
                annotated,
                tuple(pt.astype(int)),
                5,
                self.config.court_color,
                -1
            )

            # Draw keypoint number
            cv2.putText(
                annotated,
                str(i + 1),
                tuple((pt + 10).astype(int)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                self.config.court_color,
                2
            )

        return annotated

    def annotate_court_lines(self,
                            frame: np.ndarray,
                            keypoints: np.ndarray) -> np.ndarray:
        """
        Draw court boundary lines.

        Args:
            frame: Input frame
            keypoints: Array of keypoints (N, 2)

        Returns:
            Annotated frame
        """
        annotated = frame.copy()

        if len(keypoints) < 4:
            return annotated

        # Draw outer boundary (first 4 corners)
        corners = keypoints[:4].astype(int)
        cv2.polylines(
            annotated,
            [corners],
            True,
            self.config.court_color,
            self.config.court_line_thickness
        )

        # Draw center line if we have enough keypoints
        if len(keypoints) >= 10:
            # Center line: keypoints 8 and 9
            pt1 = tuple(keypoints[8].astype(int))
            pt2 = tuple(keypoints[9].astype(int))
            cv2.line(
                annotated,
                pt1,
                pt2,
                self.config.court_color,
                self.config.court_line_thickness
            )

        # Draw service lines if we have enough keypoints
        if len(keypoints) >= 8:
            # Top service line: keypoints 4 and 6
            pt1 = tuple(keypoints[4].astype(int))
            pt2 = tuple(keypoints[6].astype(int))
            cv2.line(
                annotated,
                pt1,
                pt2,
                self.config.court_color,
                self.config.court_line_thickness
            )

            # Bottom service line: keypoints 5 and 7
            pt1 = tuple(keypoints[5].astype(int))
            pt2 = tuple(keypoints[7].astype(int))
            cv2.line(
                annotated,
                pt1,
                pt2,
                self.config.court_color,
                self.config.court_line_thickness
            )

        return annotated

    def _draw_frame_number(self, frame: np.ndarray, frame_number: int) -> np.ndarray:
        """Draw frame number in top-left corner."""
        annotated = frame.copy()

        text = f"Frame: {frame_number}"

        # Draw semi-transparent background
        (text_width, text_height), _ = cv2.getTextSize(
            text,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            2
        )

        cv2.rectangle(
            annotated,
            (5, 5),
            (text_width + 15, text_height + 15),
            self.config.background_color,
            -1
        )

        # Draw text
        cv2.putText(
            annotated,
            text,
            (10, text_height + 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            self.config.text_color,
            2
        )

        return annotated

    def _draw_statistics(self, frame: np.ndarray, stats: Dict) -> np.ndarray:
        """Draw statistics overlay in top-right corner."""
        annotated = frame.copy()
        h, w = frame.shape[:2]

        # Prepare statistics text
        stats_lines = []
        if 'num_players' in stats:
            stats_lines.append(f"Players: {stats['num_players']}")
        if 'ball_detected' in stats:
            status = "Detected" if stats['ball_detected'] else "Missing"
            stats_lines.append(f"Ball: {status}")
        if 'fps' in stats:
            stats_lines.append(f"FPS: {stats['fps']:.1f}")

        if not stats_lines:
            return annotated

        # Calculate background size
        max_width = max(
            cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0][0]
            for line in stats_lines
        )

        text_height = 25
        bg_height = len(stats_lines) * text_height + 10

        # Draw semi-transparent background
        cv2.rectangle(
            annotated,
            (w - max_width - 20, 5),
            (w - 5, bg_height),
            self.config.background_color,
            -1
        )

        # Draw statistics text
        for i, line in enumerate(stats_lines):
            y_pos = 25 + i * text_height
            cv2.putText(
                annotated,
                line,
                (w - max_width - 15, y_pos),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                self.config.text_color,
                2
            )

        return annotated

    def create_side_by_side(self,
                           frame1: np.ndarray,
                           frame2: np.ndarray,
                           label1: str = "Original",
                           label2: str = "Annotated") -> np.ndarray:
        """
        Create side-by-side comparison visualization.

        Args:
            frame1: First frame
            frame2: Second frame
            label1: Label for first frame
            label2: Label for second frame

        Returns:
            Combined side-by-side frame
        """
        # Ensure frames have same height
        h1, w1 = frame1.shape[:2]
        h2, w2 = frame2.shape[:2]

        if h1 != h2:
            # Resize to match heights
            target_height = min(h1, h2)
            frame1 = cv2.resize(frame1, (int(w1 * target_height / h1), target_height))
            frame2 = cv2.resize(frame2, (int(w2 * target_height / h2), target_height))

        # Concatenate horizontally
        combined = np.hstack([frame1, frame2])

        # Add labels
        cv2.putText(
            combined,
            label1,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (255, 255, 255),
            2
        )

        cv2.putText(
            combined,
            label2,
            (frame1.shape[1] + 10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (255, 255, 255),
            2
        )

        return combined

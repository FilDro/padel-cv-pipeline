"""
2D overhead court visualization.

Provides a top-down view of the padel court with player and ball positions
mapped to real-world coordinates. Useful for tactical analysis and
movement visualization.
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass


@dataclass
class Court2DConfig:
    """Configuration for 2D court visualization."""

    # Canvas dimensions (pixels)
    canvas_width: int = 600
    canvas_height: int = 1200
    padding: int = 50

    # Colors (BGR format)
    background_color: Tuple[int, int, int] = (34, 34, 34)  # Dark gray
    court_line_color: Tuple[int, int, int] = (255, 255, 255)  # White
    player_color: Tuple[int, int, int] = (0, 255, 0)  # Green
    ball_color: Tuple[int, int, int] = (0, 255, 255)  # Yellow
    text_color: Tuple[int, int, int] = (255, 255, 255)  # White

    # Drawing parameters
    court_line_thickness: int = 2
    player_radius: int = 15
    ball_radius: int = 8
    trajectory_thickness: int = 2

    # Labels
    show_player_labels: bool = True
    show_zone_labels: bool = True
    show_dimensions: bool = True


class Court2DVisualizer:
    """
    2D overhead court visualization.

    Creates a top-down view of the padel court and maps player and ball
    positions from world coordinates to canvas coordinates for visualization.
    Rewritten from scratch, inspired by DS_Padel and padel_analytics approaches.

    Args:
        court_model: PadelCourtModel instance
        config: Court2DConfig or None for defaults

    Example:
        >>> from padel_cv.transform.court_model import PadelCourtModel
        >>> court_model = PadelCourtModel()
        >>> visualizer = Court2DVisualizer(court_model)
        >>> canvas = visualizer.create_canvas()
        >>> canvas = visualizer.draw_players(canvas, positions, ids)
        >>> canvas = visualizer.draw_ball(canvas, ball_position)
    """

    def __init__(self, court_model, config: Optional[Court2DConfig] = None):
        """
        Initialize 2D court visualizer.

        Args:
            court_model: PadelCourtModel instance
            config: Court2DConfig or None for defaults
        """
        self.court_model = court_model
        self.config = config if config else Court2DConfig()

        # Calculate scale factors (world meters to canvas pixels)
        usable_width = self.config.canvas_width - 2 * self.config.padding
        usable_height = self.config.canvas_height - 2 * self.config.padding

        self.scale_x = usable_width / court_model.dimensions.COURT_WIDTH
        self.scale_y = usable_height / court_model.dimensions.COURT_LENGTH

    def world_to_canvas(self, point: Tuple[float, float]) -> Tuple[int, int]:
        """
        Convert world coordinates to canvas pixel coordinates.

        Args:
            point: (x, y) in meters

        Returns:
            (x, y) in canvas pixels
        """
        x_canvas = int(point[0] * self.scale_x + self.config.padding)
        y_canvas = int(point[1] * self.scale_y + self.config.padding)

        return (x_canvas, y_canvas)

    def canvas_to_world(self, point: Tuple[int, int]) -> Tuple[float, float]:
        """
        Convert canvas pixel coordinates to world coordinates.

        Args:
            point: (x, y) in canvas pixels

        Returns:
            (x, y) in meters
        """
        x_world = (point[0] - self.config.padding) / self.scale_x
        y_world = (point[1] - self.config.padding) / self.scale_y

        return (x_world, y_world)

    def create_canvas(self) -> np.ndarray:
        """
        Create blank court canvas with court lines drawn.

        Returns:
            Canvas image with court markings
        """
        # Create blank canvas
        canvas = np.ones(
            (self.config.canvas_height, self.config.canvas_width, 3),
            dtype=np.uint8
        ) * np.array(self.config.background_color, dtype=np.uint8)

        # Draw court outline (outer boundary)
        top_left = self.world_to_canvas((0, 0))
        bottom_right = self.world_to_canvas(
            (self.court_model.dimensions.COURT_WIDTH,
             self.court_model.dimensions.COURT_LENGTH)
        )

        cv2.rectangle(
            canvas,
            top_left,
            bottom_right,
            self.config.court_line_color,
            self.config.court_line_thickness
        )

        # Draw center line
        center_top = self.world_to_canvas(
            (self.court_model.dimensions.COURT_WIDTH / 2, 0)
        )
        center_bottom = self.world_to_canvas(
            (self.court_model.dimensions.COURT_WIDTH / 2,
             self.court_model.dimensions.COURT_LENGTH)
        )

        cv2.line(
            canvas,
            center_top,
            center_bottom,
            self.config.court_line_color,
            self.config.court_line_thickness
        )

        # Draw service lines
        service_length = self.court_model.dimensions.SERVICE_BOX_LENGTH

        # Top service line
        service_top_left = self.world_to_canvas((0, service_length))
        service_top_right = self.world_to_canvas(
            (self.court_model.dimensions.COURT_WIDTH, service_length)
        )

        cv2.line(
            canvas,
            service_top_left,
            service_top_right,
            self.config.court_line_color,
            self.config.court_line_thickness
        )

        # Bottom service line
        service_bottom_left = self.world_to_canvas(
            (0, self.court_model.dimensions.COURT_LENGTH - service_length)
        )
        service_bottom_right = self.world_to_canvas(
            (self.court_model.dimensions.COURT_WIDTH,
             self.court_model.dimensions.COURT_LENGTH - service_length)
        )

        cv2.line(
            canvas,
            service_bottom_left,
            service_bottom_right,
            self.config.court_line_color,
            self.config.court_line_thickness
        )

        # Draw net (center line, thicker)
        net_y = self.court_model.dimensions.COURT_LENGTH / 2
        net_left = self.world_to_canvas((0, net_y))
        net_right = self.world_to_canvas(
            (self.court_model.dimensions.COURT_WIDTH, net_y)
        )

        cv2.line(
            canvas,
            net_left,
            net_right,
            self.config.court_line_color,
            self.config.court_line_thickness + 1
        )

        # Add zone labels if enabled
        if self.config.show_zone_labels:
            canvas = self._draw_zone_labels(canvas)

        # Add dimensions if enabled
        if self.config.show_dimensions:
            canvas = self._draw_dimensions(canvas)

        return canvas

    def draw_players(self,
                    canvas: np.ndarray,
                    player_positions: List[Tuple[float, float]],
                    tracker_ids: List[int],
                    player_trajectories: Optional[Dict[int, List[Tuple[float, float]]]] = None) -> np.ndarray:
        """
        Draw player positions on 2D court.

        Args:
            canvas: Court canvas
            player_positions: List of (x, y) in world coordinates (meters)
            tracker_ids: Player IDs corresponding to positions
            player_trajectories: Optional dict of {tracker_id: [(x, y), ...]}

        Returns:
            Updated canvas
        """
        annotated = canvas.copy()

        # Draw trajectories first (underneath players)
        if player_trajectories is not None:
            for tracker_id, trajectory in player_trajectories.items():
                annotated = self._draw_player_trajectory(
                    annotated,
                    trajectory,
                    tracker_id
                )

        # Draw player positions
        for pos, player_id in zip(player_positions, tracker_ids):
            # Convert to canvas coordinates
            canvas_pos = self.world_to_canvas(pos)

            # Draw player circle
            cv2.circle(
                annotated,
                canvas_pos,
                self.config.player_radius,
                self.config.player_color,
                -1
            )

            # Draw player ID label
            if self.config.show_player_labels:
                label = f"P{player_id}"
                text_size = cv2.getTextSize(
                    label,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    2
                )[0]

                text_pos = (
                    canvas_pos[0] - text_size[0] // 2,
                    canvas_pos[1] + 5
                )

                cv2.putText(
                    annotated,
                    label,
                    text_pos,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    self.config.text_color,
                    2
                )

        return annotated

    def draw_ball(self,
                 canvas: np.ndarray,
                 ball_position: Optional[Tuple[float, float]],
                 ball_trajectory: Optional[List[Tuple[float, float]]] = None) -> np.ndarray:
        """
        Draw ball position on 2D court.

        Args:
            canvas: Court canvas
            ball_position: Ball (x, y) in world coordinates or None
            ball_trajectory: Optional list of recent ball positions

        Returns:
            Updated canvas
        """
        annotated = canvas.copy()

        # Draw trajectory first
        if ball_trajectory is not None and len(ball_trajectory) > 1:
            annotated = self._draw_ball_trajectory(annotated, ball_trajectory)

        # Draw current ball position
        if ball_position is not None:
            canvas_pos = self.world_to_canvas(ball_position)

            cv2.circle(
                annotated,
                canvas_pos,
                self.config.ball_radius,
                self.config.ball_color,
                -1
            )

            # Draw outer ring
            cv2.circle(
                annotated,
                canvas_pos,
                self.config.ball_radius + 3,
                self.config.ball_color,
                2
            )

        return annotated

    def _draw_player_trajectory(self,
                               canvas: np.ndarray,
                               trajectory: List[Tuple[float, float]],
                               tracker_id: int) -> np.ndarray:
        """
        Draw player movement trajectory.

        Args:
            canvas: Court canvas
            trajectory: List of (x, y) world positions
            tracker_id: Player ID

        Returns:
            Updated canvas
        """
        annotated = canvas.copy()

        if len(trajectory) < 2:
            return annotated

        # Convert to canvas coordinates
        canvas_trajectory = [self.world_to_canvas(pos) for pos in trajectory]

        # Draw trajectory lines with fading
        for i in range(len(canvas_trajectory) - 1):
            pt1 = canvas_trajectory[i]
            pt2 = canvas_trajectory[i + 1]

            # Fade older positions
            alpha = (i + 1) / len(canvas_trajectory)
            color = tuple(int(c * alpha) for c in self.config.player_color)

            cv2.line(
                annotated,
                pt1,
                pt2,
                color,
                self.config.trajectory_thickness
            )

        return annotated

    def _draw_ball_trajectory(self,
                             canvas: np.ndarray,
                             trajectory: List[Tuple[float, float]]) -> np.ndarray:
        """
        Draw ball trajectory with fading effect.

        Args:
            canvas: Court canvas
            trajectory: List of (x, y) world positions

        Returns:
            Updated canvas
        """
        annotated = canvas.copy()

        # Convert to canvas coordinates
        canvas_trajectory = [self.world_to_canvas(pos) for pos in trajectory]

        # Draw trajectory lines
        for i in range(len(canvas_trajectory) - 1):
            pt1 = canvas_trajectory[i]
            pt2 = canvas_trajectory[i + 1]

            # Fade older positions
            alpha = (i + 1) / len(canvas_trajectory)
            color = tuple(int(c * alpha) for c in self.config.ball_color)

            cv2.line(
                annotated,
                pt1,
                pt2,
                color,
                self.config.trajectory_thickness
            )

        return annotated

    def _draw_zone_labels(self, canvas: np.ndarray) -> np.ndarray:
        """Draw court zone labels."""
        annotated = canvas.copy()

        # Define zone centers and labels
        zones = [
            ("Service", (self.court_model.dimensions.COURT_WIDTH / 2,
                        self.court_model.dimensions.SERVICE_BOX_LENGTH / 2)),
            ("Baseline", (self.court_model.dimensions.COURT_WIDTH / 2,
                         (self.court_model.dimensions.SERVICE_BOX_LENGTH +
                          self.court_model.dimensions.COURT_LENGTH / 2) / 2)),
        ]

        for label, world_pos in zones:
            canvas_pos = self.world_to_canvas(world_pos)

            # Draw semi-transparent background
            text_size = cv2.getTextSize(
                label,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                2
            )[0]

            cv2.rectangle(
                annotated,
                (canvas_pos[0] - text_size[0] // 2 - 5,
                 canvas_pos[1] - text_size[1] // 2 - 5),
                (canvas_pos[0] + text_size[0] // 2 + 5,
                 canvas_pos[1] + text_size[1] // 2 + 5),
                (50, 50, 50),
                -1
            )

            # Draw text
            cv2.putText(
                annotated,
                label,
                (canvas_pos[0] - text_size[0] // 2,
                 canvas_pos[1] + text_size[1] // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                self.config.text_color,
                2
            )

        return annotated

    def _draw_dimensions(self, canvas: np.ndarray) -> np.ndarray:
        """Draw court dimensions."""
        annotated = canvas.copy()

        # Width dimension (bottom)
        width_text = f"{self.court_model.dimensions.COURT_WIDTH}m"
        width_pos = self.world_to_canvas(
            (self.court_model.dimensions.COURT_WIDTH / 2,
             self.court_model.dimensions.COURT_LENGTH + 0.5)
        )

        cv2.putText(
            annotated,
            width_text,
            width_pos,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            self.config.text_color,
            2
        )

        # Length dimension (right side)
        length_text = f"{self.court_model.dimensions.COURT_LENGTH}m"
        length_pos = self.world_to_canvas(
            (self.court_model.dimensions.COURT_WIDTH + 0.5,
             self.court_model.dimensions.COURT_LENGTH / 2)
        )

        cv2.putText(
            annotated,
            length_text,
            length_pos,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            self.config.text_color,
            2
        )

        return annotated

    def draw_heatmap(self,
                    canvas: np.ndarray,
                    heatmap: np.ndarray,
                    alpha: float = 0.5) -> np.ndarray:
        """
        Overlay heatmap on court canvas.

        Args:
            canvas: Court canvas
            heatmap: 2D heatmap array
            alpha: Transparency (0=transparent, 1=opaque)

        Returns:
            Canvas with heatmap overlay
        """
        # Resize heatmap to canvas size (minus padding)
        usable_width = self.config.canvas_width - 2 * self.config.padding
        usable_height = self.config.canvas_height - 2 * self.config.padding

        heatmap_resized = cv2.resize(heatmap, (usable_width, usable_height))

        # Normalize to 0-255
        heatmap_normalized = (heatmap_resized / heatmap_resized.max() * 255).astype(np.uint8)

        # Apply colormap
        heatmap_colored = cv2.applyColorMap(heatmap_normalized, cv2.COLORMAP_JET)

        # Create overlay (add padding)
        overlay = canvas.copy()
        overlay[
            self.config.padding:self.config.padding + usable_height,
            self.config.padding:self.config.padding + usable_width
        ] = heatmap_colored

        # Blend with original canvas
        blended = cv2.addWeighted(canvas, 1 - alpha, overlay, alpha, 0)

        return blended

    def add_title(self, canvas: np.ndarray, title: str) -> np.ndarray:
        """
        Add title to canvas.

        Args:
            canvas: Court canvas
            title: Title text

        Returns:
            Canvas with title
        """
        annotated = canvas.copy()

        text_size = cv2.getTextSize(
            title,
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            2
        )[0]

        text_pos = (
            (self.config.canvas_width - text_size[0]) // 2,
            30
        )

        cv2.putText(
            annotated,
            title,
            text_pos,
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            self.config.text_color,
            2
        )

        return annotated

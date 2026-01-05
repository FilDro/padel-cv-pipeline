"""
Padel court model with standard dimensions and coordinates.

Defines the real-world coordinate system for a standard padel court
used in homography transformations.
"""

import numpy as np
from typing import List, Tuple
from dataclasses import dataclass


@dataclass
class CourtDimensions:
    """Standard padel court dimensions in meters."""

    # Official padel court dimensions (meters)
    COURT_WIDTH: float = 10.0
    COURT_LENGTH: float = 20.0

    # Service box dimensions
    SERVICE_BOX_WIDTH: float = 10.0
    SERVICE_BOX_LENGTH: float = 6.95

    # Net height
    NET_HEIGHT_CENTER: float = 0.88
    NET_HEIGHT_SIDES: float = 0.92

    # Wall heights (glass/mesh)
    BACK_WALL_HEIGHT: float = 4.0
    SIDE_WALL_HEIGHT: float = 3.0


class PadelCourtModel:
    """
    Padel court model with keypoint coordinates.

    Provides real-world coordinates (in meters) for the 12 standard court
    keypoints used in calibration and homography transformation.

    The coordinate system:
        - Origin (0, 0) at top-left corner
        - X-axis: across court width (0 to 10m)
        - Y-axis: along court length (0 to 20m)

    Keypoint mapping (indices 0-11):
        0: Top-left corner (0, 0)
        1: Top-right corner (10, 0)
        2: Bottom-left corner (0, 20)
        3: Bottom-right corner (10, 20)
        4: Left service T top (0, 6.95)
        5: Left service T bottom (0, 13.05)
        6: Right service T top (10, 6.95)
        7: Right service T bottom (10, 13.05)
        8: Center line top (5, 0)
        9: Center line bottom (5, 20)
        10: Left baseline mark (2.5, 10)
        11: Right baseline mark (7.5, 10)

    Example:
        >>> court = PadelCourtModel()
        >>> world_points = court.get_world_keypoints()
        >>> print(world_points.shape)
        (12, 2)
    """

    def __init__(self, dimensions: CourtDimensions = None):
        """
        Initialize padel court model.

        Args:
            dimensions: Court dimensions (uses defaults if None)
        """
        self.dimensions = dimensions if dimensions else CourtDimensions()

        # Define world coordinates for 12 keypoints (in meters)
        self._world_keypoints = self._create_world_keypoints()

    def _create_world_keypoints(self) -> np.ndarray:
        """
        Create world coordinate keypoints.

        Returns:
            Array of shape (12, 2) with (x, y) coordinates in meters
        """
        w = self.dimensions.COURT_WIDTH
        l = self.dimensions.COURT_LENGTH
        s = self.dimensions.SERVICE_BOX_LENGTH

        keypoints = np.array([
            # Corners (0-3)
            [0.0, 0.0],        # 0: Top-left corner
            [w, 0.0],          # 1: Top-right corner
            [0.0, l],          # 2: Bottom-left corner
            [w, l],            # 3: Bottom-right corner

            # Service T points (4-7)
            [0.0, s],          # 4: Left service T (top)
            [0.0, l - s],      # 5: Left service T (bottom)
            [w, s],            # 6: Right service T (top)
            [w, l - s],        # 7: Right service T (bottom)

            # Center line (8-9)
            [w/2, 0.0],        # 8: Center line top
            [w/2, l],          # 9: Center line bottom

            # Baseline marks (10-11) - midpoint of each half
            [w/4, l/2],        # 10: Left baseline mark
            [3*w/4, l/2]       # 11: Right baseline mark
        ], dtype=np.float32)

        return keypoints

    def get_world_keypoints(self) -> np.ndarray:
        """
        Get world coordinates of all 12 keypoints.

        Returns:
            Array of shape (12, 2) with (x, y) coordinates in meters
        """
        return self._world_keypoints.copy()

    def get_court_lines(self) -> List[Tuple[int, int]]:
        """
        Get line segments connecting keypoints for visualization.

        Returns:
            List of (start_idx, end_idx) tuples defining line segments
        """
        lines = [
            # Outer boundary
            (0, 1), (1, 3), (3, 2), (2, 0),

            # Center line
            (8, 9),

            # Service lines (horizontal)
            (4, 6),   # Top service line
            (5, 7),   # Bottom service line

            # Baseline marks (not actual lines, just for reference)
            # These would need additional points to draw actual lines
        ]

        return lines

    def get_corner_keypoints(self) -> np.ndarray:
        """
        Get the 4 corner keypoints (used for basic homography).

        Returns:
            Array of shape (4, 2) with corner coordinates
        """
        return self._world_keypoints[:4].copy()

    def point_in_court(self, point: Tuple[float, float]) -> bool:
        """
        Check if a point is within court boundaries.

        Args:
            point: (x, y) coordinates in meters

        Returns:
            True if point is inside court, False otherwise
        """
        x, y = point
        return (0 <= x <= self.dimensions.COURT_WIDTH and
                0 <= y <= self.dimensions.COURT_LENGTH)

    def get_zone(self, point: Tuple[float, float]) -> str:
        """
        Determine which zone of the court a point is in.

        Zones:
            - "top_service": Top service box
            - "bottom_service": Bottom service box
            - "top_baseline": Top baseline area
            - "bottom_baseline": Bottom baseline area
            - "out": Outside court

        Args:
            point: (x, y) coordinates in meters

        Returns:
            Zone name as string
        """
        if not self.point_in_court(point):
            return "out"

        x, y = point
        s = self.dimensions.SERVICE_BOX_LENGTH

        if y < s:
            return "top_service"
        elif s <= y < self.dimensions.COURT_LENGTH / 2:
            return "top_baseline"
        elif self.dimensions.COURT_LENGTH / 2 <= y < self.dimensions.COURT_LENGTH - s:
            return "bottom_baseline"
        else:
            return "bottom_service"

    def distance_to_net(self, point: Tuple[float, float]) -> float:
        """
        Calculate perpendicular distance from point to net (center line).

        Args:
            point: (x, y) coordinates in meters

        Returns:
            Distance in meters (negative if below net, positive if above)
        """
        _, y = point
        net_y = self.dimensions.COURT_LENGTH / 2
        return y - net_y

    def __repr__(self) -> str:
        """String representation of court model."""
        return (f"PadelCourtModel("
                f"width={self.dimensions.COURT_WIDTH}m, "
                f"length={self.dimensions.COURT_LENGTH}m, "
                f"keypoints=12)")


class Court2DCanvas:
    """
    2D canvas for visualizing court from overhead view.

    Creates a blank canvas with court lines drawn for visualization of
    player and ball positions in real-world coordinates.

    Args:
        court_model: PadelCourtModel instance
        canvas_size: (width, height) of canvas in pixels
        padding: Padding around court in pixels

    Example:
        >>> court = PadelCourtModel()
        >>> canvas = Court2DCanvas(court, canvas_size=(600, 1200))
        >>> img = canvas.create_blank_canvas()
        >>> # Draw players and ball on img
    """

    def __init__(self,
                 court_model: PadelCourtModel,
                 canvas_size: Tuple[int, int] = (600, 1200),
                 padding: int = 50):

        self.court_model = court_model
        self.canvas_width, self.canvas_height = canvas_size
        self.padding = padding

        # Calculate scale factors (world meters to canvas pixels)
        usable_width = self.canvas_width - 2 * padding
        usable_height = self.canvas_height - 2 * padding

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
        x_canvas = int(point[0] * self.scale_x + self.padding)
        y_canvas = int(point[1] * self.scale_y + self.padding)

        return (x_canvas, y_canvas)

    def canvas_to_world(self, point: Tuple[int, int]) -> Tuple[float, float]:
        """
        Convert canvas pixel coordinates to world coordinates.

        Args:
            point: (x, y) in canvas pixels

        Returns:
            (x, y) in meters
        """
        x_world = (point[0] - self.padding) / self.scale_x
        y_world = (point[1] - self.padding) / self.scale_y

        return (x_world, y_world)

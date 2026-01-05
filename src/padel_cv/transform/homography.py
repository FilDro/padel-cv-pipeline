"""
Homography transformation for court coordinate mapping.

Provides pixel-to-world coordinate transformation using homography matrices
computed from court keypoint correspondences. Enables mapping of player and
ball positions from camera view to real-world court coordinates.
"""

import cv2
import numpy as np
from typing import Tuple, List, Optional, Union
from pathlib import Path


class HomographyEngine:
    """
    Homography transformation engine for court coordinate mapping.

    Computes and applies homography transformations to map between pixel
    coordinates (camera view) and world coordinates (real court positions).
    Rewritten from scratch, inspired by padel_analytics approach.

    The homography matrix H maps points from image space to world space:
        [x_world]       [x_pixel]
        [y_world] = H * [y_pixel]
        [   1   ]       [   1   ]

    Args:
        court_model: PadelCourtModel instance defining world coordinates

    Example:
        >>> from padel_cv.transform.court_model import PadelCourtModel
        >>> court_model = PadelCourtModel()
        >>> homography = HomographyEngine(court_model)
        >>> homography.compute_homography(image_keypoints)
        >>> world_pos = homography.pixel_to_world((320, 240))
        >>> print(f"Position: {world_pos[0]:.2f}m, {world_pos[1]:.2f}m")
    """

    def __init__(self, court_model):
        """
        Initialize homography engine.

        Args:
            court_model: PadelCourtModel instance
        """
        self.court_model = court_model

        # Homography matrices (computed from calibration)
        self.H: Optional[np.ndarray] = None  # Image to world
        self.H_inv: Optional[np.ndarray] = None  # World to image

        # Calibration quality metrics
        self.reprojection_error: Optional[float] = None
        self.num_inliers: Optional[int] = None

    def compute_homography(self,
                          image_points: np.ndarray,
                          method: int = cv2.RANSAC,
                          ransac_threshold: float = 5.0) -> np.ndarray:
        """
        Compute homography matrix from image keypoints to world coordinates.

        Uses cv2.findHomography with RANSAC for robust estimation even with
        some inaccurate keypoint selections.

        Args:
            image_points: Array of shape (N, 2) with (x, y) pixel coordinates
                         where N >= 4 (typically 12 for full court calibration)
            method: OpenCV homography estimation method (RANSAC recommended)
            ransac_threshold: Maximum reprojection error for RANSAC inliers

        Returns:
            3x3 homography matrix H

        Raises:
            ValueError: If less than 4 points provided or homography fails
        """
        if len(image_points) < 4:
            raise ValueError("Need at least 4 point correspondences for homography")

        # Get corresponding world points from court model
        world_points = self.court_model.get_world_keypoints()

        # Ensure we use the same number of points
        num_points = min(len(image_points), len(world_points))
        src_pts = image_points[:num_points].astype(np.float32)
        dst_pts = world_points[:num_points].astype(np.float32)

        # Compute homography using RANSAC
        H, mask = cv2.findHomography(src_pts, dst_pts, method, ransac_threshold)

        if H is None:
            raise ValueError("Failed to compute homography matrix")

        self.H = H
        self.num_inliers = int(mask.sum()) if mask is not None else num_points

        # Compute inverse homography (world to image)
        H_inv, mask_inv = cv2.findHomography(dst_pts, src_pts, method, ransac_threshold)

        if H_inv is None:
            raise ValueError("Failed to compute inverse homography matrix")

        self.H_inv = H_inv

        # Calculate reprojection error
        self.reprojection_error = self._calculate_reprojection_error(src_pts, dst_pts)

        return self.H

    def _calculate_reprojection_error(self,
                                     image_points: np.ndarray,
                                     world_points: np.ndarray) -> float:
        """
        Calculate mean reprojection error for validation.

        Args:
            image_points: Original image points
            world_points: Corresponding world points

        Returns:
            Mean reprojection error in meters
        """
        if self.H is None:
            return float('inf')

        # Transform image points to world coordinates
        transformed = self.batch_pixel_to_world(image_points)

        # Calculate Euclidean distances
        errors = np.linalg.norm(transformed - world_points, axis=1)

        return float(errors.mean())

    def pixel_to_world(self, pixel_point: Union[Tuple[float, float], np.ndarray]) -> Tuple[float, float]:
        """
        Transform pixel coordinates to world (court) coordinates.

        Args:
            pixel_point: (x, y) in pixel space or array of shape (2,)

        Returns:
            (x, y) in world coordinates (meters)

        Raises:
            ValueError: If homography not computed yet
        """
        if self.H is None:
            raise ValueError("Homography not computed. Call compute_homography() first.")

        # Convert to homogeneous coordinates
        if isinstance(pixel_point, tuple):
            pt = np.array([pixel_point[0], pixel_point[1], 1.0], dtype=np.float32)
        else:
            pt = np.array([pixel_point[0], pixel_point[1], 1.0], dtype=np.float32)

        # Apply homography transformation
        world_pt = self.H @ pt

        # Normalize by homogeneous coordinate
        world_pt = world_pt / world_pt[2]

        return (float(world_pt[0]), float(world_pt[1]))

    def world_to_pixel(self, world_point: Union[Tuple[float, float], np.ndarray]) -> Tuple[float, float]:
        """
        Transform world coordinates back to pixel coordinates.

        Args:
            world_point: (x, y) in world coordinates (meters) or array of shape (2,)

        Returns:
            (x, y) in pixel space

        Raises:
            ValueError: If inverse homography not computed yet
        """
        if self.H_inv is None:
            raise ValueError("Inverse homography not computed. Call compute_homography() first.")

        # Convert to homogeneous coordinates
        if isinstance(world_point, tuple):
            pt = np.array([world_point[0], world_point[1], 1.0], dtype=np.float32)
        else:
            pt = np.array([world_point[0], world_point[1], 1.0], dtype=np.float32)

        # Apply inverse homography transformation
        pixel_pt = self.H_inv @ pt

        # Normalize by homogeneous coordinate
        pixel_pt = pixel_pt / pixel_pt[2]

        return (float(pixel_pt[0]), float(pixel_pt[1]))

    def batch_pixel_to_world(self, pixel_points: np.ndarray) -> np.ndarray:
        """
        Vectorized transformation of multiple pixel points to world coordinates.

        More efficient than calling pixel_to_world() in a loop.

        Args:
            pixel_points: Array of shape (N, 2) with pixel coordinates

        Returns:
            Array of shape (N, 2) with world coordinates

        Raises:
            ValueError: If homography not computed yet
        """
        if self.H is None:
            raise ValueError("Homography not computed. Call compute_homography() first.")

        # Add homogeneous coordinate
        ones = np.ones((pixel_points.shape[0], 1), dtype=np.float32)
        homogeneous = np.hstack([pixel_points, ones])

        # Apply transformation (transpose for matrix multiplication)
        world_pts = (self.H @ homogeneous.T).T

        # Normalize by homogeneous coordinate
        world_pts = world_pts[:, :2] / world_pts[:, 2:]

        return world_pts

    def batch_world_to_pixel(self, world_points: np.ndarray) -> np.ndarray:
        """
        Vectorized transformation of multiple world points to pixel coordinates.

        Args:
            world_points: Array of shape (N, 2) with world coordinates

        Returns:
            Array of shape (N, 2) with pixel coordinates

        Raises:
            ValueError: If inverse homography not computed yet
        """
        if self.H_inv is None:
            raise ValueError("Inverse homography not computed. Call compute_homography() first.")

        # Add homogeneous coordinate
        ones = np.ones((world_points.shape[0], 1), dtype=np.float32)
        homogeneous = np.hstack([world_points, ones])

        # Apply transformation
        pixel_pts = (self.H_inv @ homogeneous.T).T

        # Normalize by homogeneous coordinate
        pixel_pts = pixel_pts[:, :2] / pixel_pts[:, 2:]

        return pixel_pts

    def is_valid_world_point(self, world_point: Tuple[float, float]) -> bool:
        """
        Check if a world point is within court boundaries.

        Args:
            world_point: (x, y) in world coordinates

        Returns:
            True if point is inside court, False otherwise
        """
        return self.court_model.point_in_court(world_point)

    def get_calibration_quality(self) -> dict:
        """
        Get calibration quality metrics.

        Returns:
            Dictionary with reprojection error and inlier count
        """
        return {
            'reprojection_error': self.reprojection_error,
            'num_inliers': self.num_inliers,
            'is_computed': self.H is not None,
            'error_per_meter': self.reprojection_error / self.court_model.dimensions.COURT_LENGTH
                              if self.reprojection_error is not None else None
        }

    def save_homography(self, filepath: str):
        """
        Save homography matrix to file for reuse.

        Args:
            filepath: Path to save file (.npz format)
        """
        if self.H is None or self.H_inv is None:
            raise ValueError("No homography to save. Compute it first.")

        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        np.savez(
            filepath,
            H=self.H,
            H_inv=self.H_inv,
            reprojection_error=self.reprojection_error,
            num_inliers=self.num_inliers
        )

        print(f"Homography saved to {filepath}")

    def load_homography(self, filepath: str):
        """
        Load previously saved homography matrix.

        Args:
            filepath: Path to homography file (.npz format)

        Raises:
            FileNotFoundError: If file doesn't exist
        """
        filepath = Path(filepath)

        if not filepath.exists():
            raise FileNotFoundError(f"Homography file not found: {filepath}")

        data = np.load(filepath)

        self.H = data['H']
        self.H_inv = data['H_inv']
        self.reprojection_error = float(data['reprojection_error']) if 'reprojection_error' in data else None
        self.num_inliers = int(data['num_inliers']) if 'num_inliers' in data else None

        print(f"Homography loaded from {filepath}")

    def visualize_calibration(self, frame: np.ndarray, image_keypoints: np.ndarray) -> np.ndarray:
        """
        Visualize calibration by drawing court lines on frame.

        Args:
            frame: Input frame
            image_keypoints: Array of image keypoints used for calibration

        Returns:
            Annotated frame with projected court lines
        """
        if self.H_inv is None:
            raise ValueError("Homography not computed. Call compute_homography() first.")

        annotated = frame.copy()

        # Get court line segments from model
        line_segments = self.court_model.get_court_lines()

        # Get world keypoints
        world_keypoints = self.court_model.get_world_keypoints()

        # Project world keypoints to image
        projected_keypoints = self.batch_world_to_pixel(world_keypoints)

        # Draw projected court lines
        for start_idx, end_idx in line_segments:
            pt1 = tuple(projected_keypoints[start_idx].astype(int))
            pt2 = tuple(projected_keypoints[end_idx].astype(int))

            cv2.line(annotated, pt1, pt2, (0, 255, 0), 2)

        # Draw calibration keypoints
        for i, pt in enumerate(image_keypoints):
            cv2.circle(annotated, tuple(pt.astype(int)), 6, (255, 0, 0), -1)
            cv2.putText(
                annotated,
                str(i + 1),
                tuple((pt + 10).astype(int)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 0, 0),
                2
            )

        # Draw reprojection error text
        if self.reprojection_error is not None:
            error_text = f"Reprojection Error: {self.reprojection_error:.3f}m"
            cv2.putText(
                annotated,
                error_text,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

        return annotated

    def __repr__(self) -> str:
        """String representation of homography engine state."""
        if self.H is None:
            return "HomographyEngine(not_computed)"

        quality = self.get_calibration_quality()
        return (f"HomographyEngine("
                f"error={quality['reprojection_error']:.3f}m, "
                f"inliers={quality['num_inliers']})")

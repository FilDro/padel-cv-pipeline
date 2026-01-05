"""
Court detection and calibration.

Provides interactive UI for manual court keypoint selection needed for
homography transformation.
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional
from pathlib import Path


class CourtCalibrator:
    """
    Manual court keypoint selection via interactive UI.

    Allows user to click on 12 specific court keypoints which are used
    for homography transformation to map pixel coordinates to real-world
    court coordinates.

    Keypoint order:
        0: Top-left corner
        1: Top-right corner
        2: Bottom-left corner
        3: Bottom-right corner
        4: Left service T (top)
        5: Left service T (bottom)
        6: Right service T (top)
        7: Right service T (bottom)
        8: Center line top
        9: Center line bottom
        10: Left baseline mark
        11: Right baseline mark

    Example:
        >>> calibrator = CourtCalibrator()
        >>> keypoints = calibrator.calibrate(first_frame)
        >>> print(keypoints.shape)
        (12, 2)
    """

    def __init__(self):
        self.keypoints = []
        self.keypoint_names = [
            "Top-left corner",
            "Top-right corner",
            "Bottom-left corner",
            "Bottom-right corner",
            "Left service T (top)",
            "Left service T (bottom)",
            "Right service T (top)",
            "Right service T (bottom)",
            "Center line top",
            "Center line bottom",
            "Left baseline mark",
            "Right baseline mark"
        ]
        self.window_name = "Court Calibration"
        self.display_frame = None

    def _mouse_callback(self, event, x, y, flags, param):
        """
        Mouse callback for keypoint selection.

        Args:
            event: Mouse event type
            x, y: Mouse coordinates
            flags: Additional flags
            param: User data (display frame)
        """
        if event == cv2.EVENT_LBUTTONDOWN:
            if len(self.keypoints) < 12:
                # Add keypoint
                self.keypoints.append([x, y])

                # Draw point on display
                cv2.circle(self.display_frame, (x, y), 6, (0, 255, 0), -1)

                # Draw number
                cv2.putText(
                    self.display_frame,
                    str(len(self.keypoints)),
                    (x + 10, y + 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

                # Show current keypoint name
                if len(self.keypoints) <= len(self.keypoint_names):
                    print(f"✓ Point {len(self.keypoints)}: {self.keypoint_names[len(self.keypoints)-1]}")

                # Update display
                cv2.imshow(self.window_name, self.display_frame)

    def _draw_instructions(self, frame: np.ndarray) -> np.ndarray:
        """
        Draw instruction overlay on frame.

        Args:
            frame: Input frame

        Returns:
            Frame with instructions drawn
        """
        overlay = frame.copy()
        h, w = overlay.shape[:2]

        # Semi-transparent background for instructions
        cv2.rectangle(overlay, (10, 10), (w - 10, 280), (0, 0, 0), -1)
        frame_with_overlay = cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)

        # Title
        cv2.putText(
            frame_with_overlay,
            "COURT CALIBRATION - Click 12 Keypoints",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

        # Instructions
        instructions = [
            "Click keypoints in this order:",
            "1-4: Corners (TL, TR, BL, BR)",
            "5-6: Left service T (top, bottom)",
            "7-8: Right service T (top, bottom)",
            "9-10: Center line (top, bottom)",
            "11-12: Baseline marks (left, right)",
            "",
            "Press SPACE when done (12 points)",
            "Press R to reset, ESC to cancel"
        ]

        y_offset = 70
        for instruction in instructions:
            cv2.putText(
                frame_with_overlay,
                instruction,
                (20, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1
            )
            y_offset += 25

        return frame_with_overlay

    def _draw_court_diagram(self, frame: np.ndarray) -> np.ndarray:
        """
        Draw reference court diagram.

        Args:
            frame: Input frame

        Returns:
            Frame with diagram
        """
        h, w = frame.shape[:2]

        # Diagram position (bottom-right corner)
        diagram_w, diagram_h = 200, 400
        margin = 20
        x0 = w - diagram_w - margin
        y0 = h - diagram_h - margin

        # Draw background
        cv2.rectangle(frame, (x0, y0), (x0 + diagram_w, y0 + diagram_h), (0, 0, 0), -1)
        cv2.rectangle(frame, (x0, y0), (x0 + diagram_w, y0 + diagram_h), (255, 255, 255), 2)

        # Draw court outline
        court_margin = 20
        cx0 = x0 + court_margin
        cy0 = y0 + court_margin
        cx1 = x0 + diagram_w - court_margin
        cy1 = y0 + diagram_h - court_margin

        # Outer rectangle (corners 1-4)
        cv2.rectangle(frame, (cx0, cy0), (cx1, cy1), (255, 255, 255), 2)

        # Center line
        center_x = (cx0 + cx1) // 2
        cv2.line(frame, (center_x, cy0), (center_x, cy1), (255, 255, 255), 1)

        # Service lines
        service_y1 = cy0 + (cy1 - cy0) // 3
        service_y2 = cy1 - (cy1 - cy0) // 3
        cv2.line(frame, (cx0, service_y1), (cx1, service_y1), (255, 255, 255), 1)
        cv2.line(frame, (cx0, service_y2), (cx1, service_y2), (255, 255, 255), 1)

        # Label keypoints
        keypoint_positions = [
            (cx0, cy0, "1"),
            (cx1, cy0, "2"),
            (cx0, cy1, "3"),
            (cx1, cy1, "4"),
            (cx0, service_y1, "5"),
            (cx0, service_y2, "6"),
            (cx1, service_y1, "7"),
            (cx1, service_y2, "8"),
            (center_x, cy0, "9"),
            (center_x, cy1, "10"),
            (cx0 + 30, (cy0 + cy1) // 2, "11"),
            (cx1 - 30, (cy0 + cy1) // 2, "12")
        ]

        for x, y, label in keypoint_positions:
            cv2.circle(frame, (x, y), 3, (0, 255, 0), -1)
            cv2.putText(frame, label, (x + 5, y - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)

        return frame

    def calibrate(self, frame: np.ndarray) -> np.ndarray:
        """
        Interactive calibration to select 12 court keypoints.

        Args:
            frame: First frame of video to calibrate on

        Returns:
            Array of shape (12, 2) with (x, y) coordinates of keypoints

        Raises:
            ValueError: If calibration is cancelled or incomplete

        Example:
            >>> calibrator = CourtCalibrator()
            >>> keypoints = calibrator.calibrate(frame)
            >>> # User clicks 12 points on the displayed frame
            >>> print(f"Calibrated with {len(keypoints)} keypoints")
        """
        self.keypoints = []

        # Create display frame
        self.display_frame = frame.copy()
        self.display_frame = self._draw_instructions(self.display_frame)
        self.display_frame = self._draw_court_diagram(self.display_frame)

        # Create window
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.window_name, self._mouse_callback, self.display_frame)

        print("\n" + "=" * 60)
        print("COURT CALIBRATION")
        print("=" * 60)
        print("Click on the 12 court keypoints in order.")
        print("See the window for detailed instructions.")
        print("=" * 60 + "\n")

        cv2.imshow(self.window_name, self.display_frame)

        while True:
            key = cv2.waitKey(1) & 0xFF

            if key == 27:  # ESC - cancel
                print("Calibration cancelled")
                cv2.destroyAllWindows()
                raise ValueError("Calibration cancelled by user")

            elif key == ord('r') or key == ord('R'):  # Reset
                print("Resetting keypoints...")
                self.keypoints = []
                self.display_frame = frame.copy()
                self.display_frame = self._draw_instructions(self.display_frame)
                self.display_frame = self._draw_court_diagram(self.display_frame)
                cv2.imshow(self.window_name, self.display_frame)

            elif key == ord(' '):  # SPACE - confirm
                if len(self.keypoints) == 12:
                    print("\n✓ Calibration complete!")
                    cv2.destroyAllWindows()
                    return np.array(self.keypoints, dtype=np.float32)
                else:
                    print(f"✗ Need 12 keypoints, but only have {len(self.keypoints)}")

            # Auto-complete when 12 points selected
            if len(self.keypoints) == 12:
                print("\n✓ All 12 keypoints selected. Press SPACE to confirm.")

        cv2.destroyAllWindows()
        return np.array(self.keypoints, dtype=np.float32)

    def save_keypoints(self, keypoints: np.ndarray, filepath: str):
        """
        Save keypoints to file for reuse.

        Args:
            keypoints: Keypoint array (12, 2)
            filepath: Path to save file (.npy)
        """
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        np.save(filepath, keypoints)
        print(f"Keypoints saved to {filepath}")

    def load_keypoints(self, filepath: str) -> np.ndarray:
        """
        Load previously saved keypoints.

        Args:
            filepath: Path to keypoints file (.npy)

        Returns:
            Keypoint array (12, 2)

        Raises:
            FileNotFoundError: If file doesn't exist
        """
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"Keypoints file not found: {filepath}")

        keypoints = np.load(filepath)
        print(f"Keypoints loaded from {filepath}")
        return keypoints

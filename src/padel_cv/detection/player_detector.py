"""
Player detection using YOLOv8.

Provides wrapper around Ultralytics YOLO for detecting players (person class)
with batch processing support.
"""

from ultralytics import YOLO
import supervision as sv
import numpy as np
from typing import List, Optional
from pathlib import Path


class PlayerDetector:
    """
    YOLOv8-based player detection.

    Uses pretrained YOLO models from Ultralytics for person detection.
    Automatically filters for person class (class_id=0) and returns
    detections in supervision format for easy integration with tracking.

    Args:
        model_name: YOLO model variant ("yolov8n", "yolov8s", "yolov8m", "yolov8l", "yolov8x")
        confidence: Confidence threshold for detections (0-1)
        device: "cuda" or "cpu"

    Example:
        >>> detector = PlayerDetector("yolov8x", confidence=0.5)
        >>> detections = detector.detect_frame(frame)
        >>> print(f"Found {len(detections)} players")
    """

    def __init__(self,
                 model_name: str = "yolov8x",
                 confidence: float = 0.5,
                 device: str = "cuda"):

        self.model_name = model_name
        self.confidence = confidence
        self.device = device

        # Initialize YOLO model
        # Model will be downloaded automatically on first use
        try:
            self.model = YOLO(f"{model_name}.pt")
        except Exception as e:
            print(f"Error loading YOLO model {model_name}: {e}")
            print("Falling back to yolov8n...")
            self.model = YOLO("yolov8n.pt")

        # Move model to device
        self.model.to(device)

        # COCO class ID for person
        self.PERSON_CLASS_ID = 0

    def detect_frame(self, frame: np.ndarray) -> sv.Detections:
        """
        Detect players in a single frame.

        Args:
            frame: Input frame as numpy array (H, W, C) in BGR format

        Returns:
            supervision.Detections object with player bounding boxes

        Example:
            >>> detections = detector.detect_frame(frame)
            >>> for bbox in detections.xyxy:
            ...     x1, y1, x2, y2 = bbox
            ...     # Draw bounding box
        """
        # Run YOLOv8 inference
        results = self.model(
            frame,
            conf=self.confidence,
            classes=[self.PERSON_CLASS_ID],  # Filter for person class only
            verbose=False
        )[0]

        # Convert to supervision Detections
        detections = sv.Detections.from_ultralytics(results)

        return detections

    def detect_batch(self,
                    frames: List[np.ndarray],
                    batch_size: Optional[int] = None) -> List[sv.Detections]:
        """
        Detect players in batch of frames.

        Args:
            frames: List of frames as numpy arrays
            batch_size: Batch size for processing (None = process all at once)

        Returns:
            List of supervision.Detections objects, one per frame

        Example:
            >>> frames = [frame1, frame2, frame3]
            >>> detections_list = detector.detect_batch(frames)
            >>> for frame_detections in detections_list:
            ...     print(f"Found {len(frame_detections)} players")
        """
        # Run batch inference
        results = self.model(
            frames,
            conf=self.confidence,
            classes=[self.PERSON_CLASS_ID],
            verbose=False,
            batch=batch_size if batch_size else len(frames)
        )

        # Convert each result to supervision Detections
        detections_list = []
        for result in results:
            detections = sv.Detections.from_ultralytics(result)
            detections_list.append(detections)

        return detections_list

    def get_model_info(self) -> dict:
        """
        Get information about the loaded model.

        Returns:
            Dictionary with model name, parameters, and class info
        """
        return {
            'model_name': self.model_name,
            'confidence_threshold': self.confidence,
            'device': self.device,
            'target_class': 'person',
            'class_id': self.PERSON_CLASS_ID
        }


class PlayerDetectorWithFiltering(PlayerDetector):
    """
    Enhanced player detector with additional filtering options.

    Extends base PlayerDetector with size and position filtering to reduce
    false positives (e.g., spectators, referees outside court).

    Args:
        model_name: YOLO model variant
        confidence: Confidence threshold
        device: Device for inference
        min_bbox_area: Minimum bounding box area (pixels)
        max_bbox_area: Maximum bounding box area (pixels)
    """

    def __init__(self,
                 model_name: str = "yolov8x",
                 confidence: float = 0.5,
                 device: str = "cuda",
                 min_bbox_area: Optional[int] = None,
                 max_bbox_area: Optional[int] = None):

        super().__init__(model_name, confidence, device)

        self.min_bbox_area = min_bbox_area
        self.max_bbox_area = max_bbox_area

    def _filter_by_size(self, detections: sv.Detections) -> sv.Detections:
        """
        Filter detections by bounding box area.

        Args:
            detections: Input detections

        Returns:
            Filtered detections
        """
        if self.min_bbox_area is None and self.max_bbox_area is None:
            return detections

        # Calculate areas
        areas = (detections.xyxy[:, 2] - detections.xyxy[:, 0]) * \
                (detections.xyxy[:, 3] - detections.xyxy[:, 1])

        # Create mask
        mask = np.ones(len(detections), dtype=bool)

        if self.min_bbox_area is not None:
            mask &= (areas >= self.min_bbox_area)

        if self.max_bbox_area is not None:
            mask &= (areas <= self.max_bbox_area)

        return detections[mask]

    def detect_frame(self, frame: np.ndarray) -> sv.Detections:
        """
        Detect players with size filtering.

        Args:
            frame: Input frame

        Returns:
            Filtered detections
        """
        detections = super().detect_frame(frame)
        return self._filter_by_size(detections)

    def detect_batch(self,
                    frames: List[np.ndarray],
                    batch_size: Optional[int] = None) -> List[sv.Detections]:
        """
        Detect players in batch with size filtering.

        Args:
            frames: List of frames
            batch_size: Batch size

        Returns:
            List of filtered detections
        """
        detections_list = super().detect_batch(frames, batch_size)
        return [self._filter_by_size(det) for det in detections_list]

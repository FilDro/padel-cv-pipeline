"""
Video I/O utilities for reading and writing video files.

Provides VideoReader for frame iteration and VideoWriter for saving processed videos.
Uses supervision library for video metadata handling.
"""

import cv2
import supervision as sv
from pathlib import Path
from typing import Iterator, Optional, List
import numpy as np


class VideoReader:
    """
    Video reader with frame iteration support.

    Provides convenient interface for reading video frames with support for
    frame iteration, batch reading, and video metadata access.

    Example:
        >>> reader = VideoReader("match.mp4")
        >>> for frame in reader:
        ...     # Process frame
        ...     pass
        >>> frames = reader.read_frames(max_frames=100)
    """

    def __init__(self, video_path: str):
        """
        Initialize video reader.

        Args:
            video_path: Path to video file

        Raises:
            FileNotFoundError: If video file doesn't exist
            ValueError: If video cannot be opened
        """
        self.path = Path(video_path)

        if not self.path.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")

        self.cap = cv2.VideoCapture(str(video_path))

        if not self.cap.isOpened():
            raise ValueError(f"Cannot open video file: {video_path}")

        # Get video metadata using supervision
        self.video_info = sv.VideoInfo.from_video_path(str(video_path))

        self._frame_count = 0

    @property
    def fps(self) -> float:
        """Get video frames per second."""
        return self.video_info.fps

    @property
    def width(self) -> int:
        """Get video frame width."""
        return self.video_info.width

    @property
    def height(self) -> int:
        """Get video frame height."""
        return self.video_info.height

    @property
    def total_frames(self) -> int:
        """Get total number of frames in video."""
        return self.video_info.total_frames

    def __iter__(self) -> Iterator[np.ndarray]:
        """
        Iterate over video frames.

        Yields:
            Frame as numpy array (H, W, C) in BGR format
        """
        # Reset to beginning
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        self._frame_count = 0

        while True:
            ret, frame = self.cap.read()
            if not ret:
                break

            self._frame_count += 1
            yield frame

    def read_frame(self) -> Optional[np.ndarray]:
        """
        Read next single frame.

        Returns:
            Frame as numpy array or None if end of video
        """
        ret, frame = self.cap.read()
        if not ret:
            return None

        self._frame_count += 1
        return frame

    def read_frames(self,
                    max_frames: Optional[int] = None,
                    start_frame: int = 0) -> List[np.ndarray]:
        """
        Read multiple frames into memory.

        Args:
            max_frames: Maximum number of frames to read (None = all)
            start_frame: Frame index to start reading from

        Returns:
            List of frames as numpy arrays

        Warning:
            Reading all frames into memory can use significant RAM.
            For long videos, use frame iteration instead.
        """
        frames = []

        # Seek to start frame
        if start_frame > 0:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        for i, frame in enumerate(self):
            if max_frames and i >= max_frames:
                break
            frames.append(frame)

        return frames

    def get_frame_at(self, frame_idx: int) -> Optional[np.ndarray]:
        """
        Get specific frame by index.

        Args:
            frame_idx: Frame index (0-based)

        Returns:
            Frame at specified index or None if invalid index
        """
        if frame_idx < 0 or frame_idx >= self.total_frames:
            return None

        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = self.cap.read()

        return frame if ret else None

    def reset(self):
        """Reset video to first frame."""
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        self._frame_count = 0

    def __del__(self):
        """Release video capture on deletion."""
        if hasattr(self, 'cap'):
            self.cap.release()

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.cap.release()


class VideoWriter:
    """
    Video writer for saving processed video frames.

    Uses supervision VideoSink for efficient video writing with proper codec support.

    Example:
        >>> with VideoWriter("output.mp4", video_info) as writer:
        ...     for frame in frames:
        ...         writer.write_frame(frame)
    """

    def __init__(self,
                 output_path: str,
                 video_info: sv.VideoInfo,
                 codec: str = "mp4v"):
        """
        Initialize video writer.

        Args:
            output_path: Path for output video file
            video_info: Video metadata (from VideoReader or manual creation)
            codec: FourCC codec code (default: mp4v)
        """
        self.output_path = Path(output_path)
        self.video_info = video_info
        self.codec = codec

        # Ensure output directory exists
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

        # Initialize supervision VideoSink
        self.sink = sv.VideoSink(
            target_path=str(output_path),
            video_info=video_info
        )

        self._frame_count = 0
        self._is_opened = False

    def write_frame(self, frame: np.ndarray):
        """
        Write single frame to video.

        Args:
            frame: Frame as numpy array (H, W, C) in BGR format

        Raises:
            ValueError: If frame dimensions don't match video_info
        """
        if frame.shape[1] != self.video_info.width or \
           frame.shape[0] != self.video_info.height:
            raise ValueError(
                f"Frame dimensions {frame.shape[:2]} don't match "
                f"video info ({self.video_info.height}, {self.video_info.width})"
            )

        if not self._is_opened:
            self.sink.__enter__()
            self._is_opened = True

        self.sink.write_frame(frame)
        self._frame_count += 1

    def write_frames(self, frames: List[np.ndarray]):
        """
        Write multiple frames to video.

        Args:
            frames: List of frames to write
        """
        for frame in frames:
            self.write_frame(frame)

    def close(self):
        """Close video writer and finalize file."""
        if self._is_opened:
            self.sink.__exit__(None, None, None)
            self._is_opened = False

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()

    @property
    def frames_written(self) -> int:
        """Get number of frames written."""
        return self._frame_count


def create_video_info(width: int,
                      height: int,
                      fps: float = 30.0,
                      total_frames: Optional[int] = None) -> sv.VideoInfo:
    """
    Create VideoInfo object manually.

    Useful when creating output video with different properties than input.

    Args:
        width: Frame width in pixels
        height: Frame height in pixels
        fps: Frames per second
        total_frames: Total number of frames (optional)

    Returns:
        VideoInfo object for use with VideoWriter
    """
    return sv.VideoInfo(
        width=width,
        height=height,
        fps=fps,
        total_frames=total_frames or 0
    )

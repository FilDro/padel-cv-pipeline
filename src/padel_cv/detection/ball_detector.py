"""
Ball detection using TrackNet V2 architecture.

TrackNet V2 is a U-Net based CNN for ball tracking in sports videos.
Architecture rewritten from scratch, inspired by padel_analytics implementation.

Reference: TrackNet - A Deep Learning Network for Tracking High-speed Objects
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
from typing import List, Tuple, Optional
from pathlib import Path


class Conv2DBlock(nn.Module):
    """
    Conv2D + BatchNorm + ReLU block.

    Standard building block for TrackNet encoder/decoder.
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding='same', bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x


class DoubleConv(nn.Module):
    """
    Double convolution block: Conv2DBlock x 2.

    Used in early encoder and late decoder layers.
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv_1 = Conv2DBlock(in_channels, out_channels)
        self.conv_2 = Conv2DBlock(out_channels, out_channels)

    def forward(self, x):
        x = self.conv_1(x)
        x = self.conv_2(x)
        return x


class TripleConv(nn.Module):
    """
    Triple convolution block: Conv2DBlock x 3.

    Used in deeper encoder layers and bottleneck.
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv_1 = Conv2DBlock(in_channels, out_channels)
        self.conv_2 = Conv2DBlock(out_channels, out_channels)
        self.conv_3 = Conv2DBlock(out_channels, out_channels)

    def forward(self, x):
        x = self.conv_1(x)
        x = self.conv_2(x)
        x = self.conv_3(x)
        return x


class TrackNetV2(nn.Module):
    """
    TrackNet V2: U-Net based ball tracking network.

    Architecture:
        - Encoder: 3 levels with double/triple conv blocks and max pooling
        - Bottleneck: Triple conv block
        - Decoder: 3 levels with upsampling and skip connections
        - Output: Multi-frame heatmap predictions

    Args:
        in_channels: Input channels (e.g., 27 for 8 frames + background in concat mode)
        out_channels: Output channels (number of frames to predict, typically 8)

    Input shape: (batch, in_channels, 288, 512)
    Output shape: (batch, out_channels, 288, 512)
    """

    def __init__(self, in_channels: int = 27, out_channels: int = 8):
        super().__init__()

        # Encoder (downsampling path)
        self.down_block_1 = DoubleConv(in_channels, 64)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.down_block_2 = DoubleConv(64, 128)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.down_block_3 = TripleConv(128, 256)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Bottleneck
        self.bottleneck = TripleConv(256, 512)

        # Decoder (upsampling path)
        self.up1 = nn.Upsample(scale_factor=2, mode='nearest')
        self.up_block_1 = TripleConv(768, 256)  # 512 from up + 256 from skip

        self.up2 = nn.Upsample(scale_factor=2, mode='nearest')
        self.up_block_2 = DoubleConv(384, 128)  # 256 from up + 128 from skip

        self.up3 = nn.Upsample(scale_factor=2, mode='nearest')
        self.up_block_3 = DoubleConv(192, 64)   # 128 from up + 64 from skip

        # Output layer
        self.predictor = nn.Conv2d(64, out_channels, kernel_size=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through TrackNetV2.

        Args:
            x: Input tensor of shape (B, in_channels, H, W)

        Returns:
            Output heatmaps of shape (B, out_channels, H, W)
        """
        # Encoder path with skip connections
        x1 = self.down_block_1(x)        # (B, 64, 288, 512)
        x = self.pool1(x1)               # (B, 64, 144, 256)

        x2 = self.down_block_2(x)        # (B, 128, 144, 256)
        x = self.pool2(x2)               # (B, 128, 72, 128)

        x3 = self.down_block_3(x)        # (B, 256, 72, 128)
        x = self.pool3(x3)               # (B, 256, 36, 64)

        # Bottleneck
        x = self.bottleneck(x)           # (B, 512, 36, 64)

        # Decoder path with skip connections
        x = self.up1(x)                  # (B, 512, 72, 128)
        x = torch.cat([x, x3], dim=1)    # (B, 768, 72, 128)
        x = self.up_block_1(x)           # (B, 256, 72, 128)

        x = self.up2(x)                  # (B, 256, 144, 256)
        x = torch.cat([x, x2], dim=1)    # (B, 384, 144, 256)
        x = self.up_block_2(x)           # (B, 128, 144, 256)

        x = self.up3(x)                  # (B, 128, 288, 512)
        x = torch.cat([x, x1], dim=1)    # (B, 192, 288, 512)
        x = self.up_block_3(x)           # (B, 64, 288, 512)

        # Output
        x = self.predictor(x)            # (B, out_channels, 288, 512)
        x = self.sigmoid(x)              # (B, out_channels, 288, 512)

        return x


class BallDetector:
    """
    Ball detector wrapper for TrackNetV2 model.

    Handles model initialization, preprocessing, inference, and postprocessing.
    Uses 8-frame sequences with background subtraction for improved accuracy.

    Args:
        model_path: Path to trained model weights (.pth file)
        device: "cuda" or "cpu"
        confidence_threshold: Minimum confidence for ball detection
        seq_len: Number of frames in sequence (default: 8)
        bg_mode: Background mode - "concat" adds background as extra frames

    Example:
        >>> detector = BallDetector("models/tracknet_v2.pth")
        >>> # Prepare 8-frame sequence
        >>> frames = [frame0, frame1, ..., frame7]
        >>> position = detector.detect_sequence(frames)
    """

    def __init__(self,
                 model_path: str,
                 device: str = "cuda",
                 confidence_threshold: float = 0.5,
                 seq_len: int = 8,
                 bg_mode: str = "concat"):

        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.confidence_threshold = confidence_threshold
        self.seq_len = seq_len
        self.bg_mode = bg_mode
        self.input_size = (288, 512)  # Height, Width

        # Calculate input channels based on background mode
        if bg_mode == "concat":
            in_channels = seq_len * 3 + 3  # RGB frames + background
        elif bg_mode == "subtract":
            in_channels = seq_len  # Difference frames only
        elif bg_mode == "subtract_concat":
            in_channels = seq_len * 4  # RGB + difference
        else:
            in_channels = seq_len * 3  # RGB only

        # Build model
        self.model = TrackNetV2(in_channels=in_channels, out_channels=seq_len)

        # Load weights
        if Path(model_path).exists():
            checkpoint = torch.load(model_path, map_location=self.device)

            # Handle different checkpoint formats
            if isinstance(checkpoint, dict):
                if 'model' in checkpoint:
                    self.model.load_state_dict(checkpoint['model'])
                elif 'model_state_dict' in checkpoint:
                    self.model.load_state_dict(checkpoint['model_state_dict'])
                elif 'state_dict' in checkpoint:
                    self.model.load_state_dict(checkpoint['state_dict'])
                else:
                    self.model.load_state_dict(checkpoint)
            else:
                self.model.load_state_dict(checkpoint)

            print(f"Loaded TrackNetV2 weights from {model_path}")
        else:
            print(f"Warning: Model weights not found at {model_path}")
            print("Model initialized with random weights")

        self.model.to(self.device)
        self.model.eval()

        # Background image (computed from video)
        self.background: Optional[np.ndarray] = None

    def set_background(self, background: np.ndarray):
        """
        Set background image for background subtraction.

        Args:
            background: Background image (H, W, 3) in BGR format
        """
        self.background = background

    def compute_background(self, frames: List[np.ndarray], max_samples: int = 100) -> np.ndarray:
        """
        Compute median background from video frames.

        Args:
            frames: List of video frames
            max_samples: Maximum number of frames to use

        Returns:
            Background image
        """
        # Sample frames evenly
        step = max(1, len(frames) // max_samples)
        sampled_frames = frames[::step][:max_samples]

        # Resize frames
        resized = [cv2.resize(f, (self.input_size[1], self.input_size[0]))
                   for f in sampled_frames]

        # Compute median
        background = np.median(resized, axis=0).astype(np.uint8)
        self.background = background

        return background

    def preprocess_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Preprocess single frame for model input.

        Args:
            frame: BGR frame from OpenCV (H, W, 3)

        Returns:
            Preprocessed frame as numpy array (3, 288, 512)
        """
        # Resize to model input size
        resized = cv2.resize(frame, (self.input_size[1], self.input_size[0]))

        # Convert BGR to RGB
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

        # Normalize to [0, 1]
        normalized = rgb.astype(np.float32) / 255.0

        # Transpose to (C, H, W)
        transposed = np.transpose(normalized, (2, 0, 1))

        return transposed

    def preprocess_sequence(self, frames: List[np.ndarray]) -> torch.Tensor:
        """
        Preprocess sequence of frames for model input.

        Args:
            frames: List of 8 consecutive frames

        Returns:
            Tensor of shape (1, in_channels, 288, 512)
        """
        if len(frames) != self.seq_len:
            raise ValueError(f"Expected {self.seq_len} frames, got {len(frames)}")

        # Preprocess each frame
        processed_frames = [self.preprocess_frame(f) for f in frames]

        if self.bg_mode == "concat" and self.background is not None:
            # Add background as additional frames
            bg_processed = self.preprocess_frame(self.background)
            combined = np.concatenate(processed_frames + [bg_processed], axis=0)
        else:
            # Just concatenate frames
            combined = np.concatenate(processed_frames, axis=0)

        # Add batch dimension and convert to tensor
        batch_tensor = torch.FloatTensor(combined).unsqueeze(0).to(self.device)

        return batch_tensor

    def extract_ball_position(self,
                             heatmap: np.ndarray,
                             original_size: Tuple[int, int]) -> Optional[Tuple[int, int]]:
        """
        Extract ball position from heatmap.

        Args:
            heatmap: Heatmap array (H, W) with values in [0, 1]
            original_size: (width, height) of original frame

        Returns:
            (x, y) position in original frame coordinates, or None if confidence too low
        """
        # Find peak in heatmap
        max_val = heatmap.max()

        if max_val < self.confidence_threshold:
            return None

        # Get peak coordinates
        peak_idx = np.unravel_index(heatmap.argmax(), heatmap.shape)
        y_heatmap, x_heatmap = peak_idx

        # Scale back to original resolution
        scale_x = original_size[0] / self.input_size[1]
        scale_y = original_size[1] / self.input_size[0]

        x_original = int(x_heatmap * scale_x)
        y_original = int(y_heatmap * scale_y)

        return (x_original, y_original)

    def detect_sequence(self, frames: List[np.ndarray]) -> List[Optional[Tuple[int, int]]]:
        """
        Detect ball in sequence of frames.

        Args:
            frames: List of 8 consecutive frames (BGR numpy arrays)

        Returns:
            List of 8 (x, y) ball positions or None for each frame

        Example:
            >>> detector = BallDetector("models/tracknet_v2.pth")
            >>> frames = [frame0, frame1, ..., frame7]
            >>> positions = detector.detect_sequence(frames)
            >>> print(positions)
            [(120, 340), (125, 345), None, ...]
        """
        if len(frames) != self.seq_len:
            raise ValueError(f"Expected {self.seq_len} frames, got {len(frames)}")

        # Get original frame size
        original_size = (frames[0].shape[1], frames[0].shape[0])

        # Preprocess sequence
        batch_tensor = self.preprocess_sequence(frames)

        # Forward pass
        with torch.no_grad():
            heatmaps = self.model(batch_tensor)

        # Convert to numpy
        heatmaps_np = heatmaps.cpu().numpy()[0]  # Remove batch dimension

        # Extract positions for each frame
        positions = []
        for frame_idx in range(self.seq_len):
            heatmap = heatmaps_np[frame_idx, :, :]
            position = self.extract_ball_position(heatmap, original_size)
            positions.append(position)

        return positions

    def detect_frame(self,
                    frames_buffer: List[np.ndarray],
                    frame_idx: int = -1) -> Optional[Tuple[int, int]]:
        """
        Detect ball in single frame using sliding window.

        Args:
            frames_buffer: Buffer of at least 8 frames
            frame_idx: Index of frame to detect ball in (-1 for last frame)

        Returns:
            (x, y) ball position or None

        Example:
            >>> buffer = [f0, f1, f2, f3, f4, f5, f6, f7]
            >>> position = detector.detect_frame(buffer)  # Detects in f7
        """
        if len(frames_buffer) < self.seq_len:
            raise ValueError(f"Buffer must have at least {self.seq_len} frames")

        # Get last 8 frames
        sequence = frames_buffer[-self.seq_len:]

        # Detect in sequence
        positions = self.detect_sequence(sequence)

        # Return position for requested frame
        return positions[frame_idx]

    def detect_batch(self,
                    frame_triplets: List[Tuple[np.ndarray, np.ndarray, np.ndarray]]) -> List[Optional[Tuple[int, int]]]:
        """
        Detect ball in batch of frame triplets (compatibility method).

        For compatibility with pipeline expecting 3-frame input.
        Internally buffers frames to create 8-frame sequences.

        Args:
            frame_triplets: List of (prev_prev, prev, current) frame tuples

        Returns:
            List of (x, y) ball positions or None for each triplet

        Note:
            This is less accurate than detect_sequence() with 8 frames.
            First few detections may be less reliable.
        """
        if not frame_triplets:
            return []

        # Build frame buffer from triplets
        all_positions = []
        frame_buffer = []

        for prev_prev, prev, current in frame_triplets:
            # Add frames to buffer
            if len(frame_buffer) == 0:
                # First triplet - add all 3 frames
                frame_buffer.extend([prev_prev, prev, current])
            else:
                # Subsequent triplets - add only current
                frame_buffer.append(current)

            # Keep only last 8 frames
            if len(frame_buffer) > self.seq_len:
                frame_buffer = frame_buffer[-self.seq_len:]

            # Detect if we have enough frames
            if len(frame_buffer) >= self.seq_len:
                position = self.detect_frame(frame_buffer)
            else:
                position = None

            all_positions.append(position)

        return all_positions


# Backward compatibility exports
TrackNet = TrackNetV2  # Alias for compatibility

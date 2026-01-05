"""
Ball detection using TrackNetV4 architecture.

TrackNetV4 is a motion-aware CNN for ball tracking in sports videos.
Architecture inspired by the original TrackNetV4 paper, rewritten from scratch.

Reference: "TrackNetV4: Enhancing Fast Sports Object Tracking with Motion Attention Maps"
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
from typing import List, Tuple, Optional
from pathlib import Path


class DoubleConv(nn.Module):
    """
    Double convolution block: Conv -> ReLU -> Conv -> ReLU.

    Standard building block used throughout the encoder.
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)


class TripleConv(nn.Module):
    """
    Triple convolution block: Conv -> ReLU -> Conv -> ReLU -> Conv -> ReLU.

    Used in deeper layers for more complex feature extraction.
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.triple_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.triple_conv(x)


class MotionPromptLayer(nn.Module):
    """
    Motion prompt layer for generating attention maps.

    Computes motion between frames using power normalization to create
    attention maps that highlight regions with significant movement.

    Args:
        power: Power for normalization (default: 2.0)
    """

    def __init__(self, power: float = 2.0):
        super().__init__()
        self.power = power

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        """
        Generate motion attention map from 3-frame sequence.

        Args:
            frames: Input tensor of shape (B, 9, H, W) representing 3 RGB frames

        Returns:
            Attention map of shape (B, 1, H, W)
        """
        # Split into 3 frames (each 3 channels)
        frame1 = frames[:, 0:3, :, :]   # Previous-previous frame
        frame2 = frames[:, 3:6, :, :]   # Previous frame
        frame3 = frames[:, 6:9, :, :]   # Current frame

        # Calculate motion between consecutive frames
        motion_12 = torch.abs(frame2 - frame1)
        motion_23 = torch.abs(frame3 - frame2)

        # Average across RGB channels
        motion_12 = torch.mean(motion_12, dim=1, keepdim=True)
        motion_23 = torch.mean(motion_23, dim=1, keepdim=True)

        # Combine motions
        motion = motion_12 + motion_23

        # Power normalization
        motion_normalized = torch.pow(motion, self.power)

        # Normalize to [0, 1]
        motion_max = torch.amax(motion_normalized, dim=(2, 3), keepdim=True)
        motion_min = torch.amin(motion_normalized, dim=(2, 3), keepdim=True)

        attention = (motion_normalized - motion_min) / (motion_max - motion_min + 1e-8)

        return attention


class FusionLayerTypeA(nn.Module):
    """
    Fusion Layer Type A: Apply attention to frames 1 and 2.

    Enhances the first two frames with motion attention before concatenation.
    """

    def __init__(self):
        super().__init__()

    def forward(self, frames: torch.Tensor, attention: torch.Tensor) -> torch.Tensor:
        """
        Apply attention-based fusion.

        Args:
            frames: Input frames (B, 9, H, W)
            attention: Attention map (B, 1, H, W)

        Returns:
            Fused frames (B, 9, H, W)
        """
        # Split into 3 frames
        frame1 = frames[:, 0:3, :, :]
        frame2 = frames[:, 3:6, :, :]
        frame3 = frames[:, 6:9, :, :]

        # Apply attention to first two frames
        frame1_attended = frame1 * attention
        frame2_attended = frame2 * attention

        # Concatenate back
        fused = torch.cat([frame1_attended, frame2_attended, frame3], dim=1)

        return fused


class FusionLayerTypeB(nn.Module):
    """
    Fusion Layer Type B: Apply averaged attention to middle frame.

    Applies smoothed attention to the middle frame only.
    """

    def __init__(self):
        super().__init__()

    def forward(self, frames: torch.Tensor, attention: torch.Tensor) -> torch.Tensor:
        """
        Apply attention-based fusion.

        Args:
            frames: Input frames (B, 9, H, W)
            attention: Attention map (B, 1, H, W)

        Returns:
            Fused frames (B, 9, H, W)
        """
        # Split into 3 frames
        frame1 = frames[:, 0:3, :, :]
        frame2 = frames[:, 3:6, :, :]
        frame3 = frames[:, 6:9, :, :]

        # Average attention (smooth)
        attention_avg = F.avg_pool2d(attention, kernel_size=3, stride=1, padding=1)

        # Apply attention to middle frame only
        frame2_attended = frame2 * attention_avg

        # Concatenate back
        fused = torch.cat([frame1, frame2_attended, frame3], dim=1)

        return fused


class TrackNetV4(nn.Module):
    """
    TrackNetV4: 24-layer CNN with motion attention for ball tracking.

    Architecture:
        - Encoder: 4 levels with double/triple conv blocks
        - Motion attention: MotionPromptLayer + FusionLayer
        - Decoder: 4 levels with upsampling and skip connections
        - Output: 3-channel heatmap (prev, current, next frame predictions)

    Args:
        fusion_type: "TypeA" or "TypeB" for fusion strategy
        in_channels: Input channels (default: 9 for 3 RGB frames)
        out_channels: Output channels (default: 3 for heatmaps)
    """

    def __init__(self, fusion_type: str = "TypeA", in_channels: int = 9, out_channels: int = 3):
        super().__init__()

        if fusion_type not in ["TypeA", "TypeB"]:
            raise ValueError("fusion_type must be 'TypeA' or 'TypeB'")

        self.fusion_type = fusion_type

        # Motion attention components
        self.motion_prompt = MotionPromptLayer(power=2.0)

        if fusion_type == "TypeA":
            self.fusion = FusionLayerTypeA()
        else:
            self.fusion = FusionLayerTypeB()

        # Encoder (downsampling path)
        self.enc1 = DoubleConv(in_channels, 64)
        self.pool1 = nn.MaxPool2d(2)

        self.enc2 = DoubleConv(64, 128)
        self.pool2 = nn.MaxPool2d(2)

        self.enc3 = TripleConv(128, 256)
        self.pool3 = nn.MaxPool2d(2)

        self.enc4 = TripleConv(256, 512)
        self.pool4 = nn.MaxPool2d(2)

        # Bottleneck
        self.bottleneck = TripleConv(512, 1024)

        # Decoder (upsampling path)
        self.up4 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.dec4 = TripleConv(1024, 512)  # 512 from up + 512 from skip

        self.up3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec3 = TripleConv(512, 256)   # 256 from up + 256 from skip

        self.up2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(256, 128)   # 128 from up + 128 from skip

        self.up1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(128, 64)    # 64 from up + 64 from skip

        # Output layer
        self.out = nn.Conv2d(64, out_channels, kernel_size=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through TrackNetV4.

        Args:
            x: Input tensor of shape (B, 9, H, W) - 3 RGB frames concatenated

        Returns:
            Output heatmaps of shape (B, 3, H, W)
        """
        # Generate motion attention
        attention = self.motion_prompt(x)

        # Apply fusion
        x_fused = self.fusion(x, attention)

        # Encoder path with skip connections
        enc1 = self.enc1(x_fused)
        x = self.pool1(enc1)

        enc2 = self.enc2(x)
        x = self.pool2(enc2)

        enc3 = self.enc3(x)
        x = self.pool3(enc3)

        enc4 = self.enc4(x)
        x = self.pool4(enc4)

        # Bottleneck
        x = self.bottleneck(x)

        # Decoder path with skip connections
        x = self.up4(x)
        x = torch.cat([x, enc4], dim=1)
        x = self.dec4(x)

        x = self.up3(x)
        x = torch.cat([x, enc3], dim=1)
        x = self.dec3(x)

        x = self.up2(x)
        x = torch.cat([x, enc2], dim=1)
        x = self.dec2(x)

        x = self.up1(x)
        x = torch.cat([x, enc1], dim=1)
        x = self.dec1(x)

        # Output
        x = self.out(x)
        x = self.sigmoid(x)

        return x


class BallDetector:
    """
    Ball detector wrapper for TrackNetV4 model.

    Handles model initialization, preprocessing, inference, and postprocessing.

    Args:
        model_path: Path to trained model weights (.pth file)
        model_type: "TypeA" or "TypeB" for fusion type
        device: "cuda" or "cpu"
        confidence_threshold: Minimum confidence for ball detection

    Example:
        >>> detector = BallDetector("models/tracknetv4_typeA.pth")
        >>> positions = detector.detect_batch(frame_triplets)
    """

    def __init__(self,
                 model_path: str,
                 model_type: str = "TypeA",
                 device: str = "cuda",
                 confidence_threshold: float = 0.5):

        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.model_type = model_type
        self.confidence_threshold = confidence_threshold
        self.input_size = (288, 512)  # Height, Width

        # Build model
        self.model = TrackNetV4(fusion_type=model_type, in_channels=9, out_channels=3)

        # Load weights
        if Path(model_path).exists():
            checkpoint = torch.load(model_path, map_location=self.device)

            # Handle different checkpoint formats
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                self.model.load_state_dict(checkpoint['model_state_dict'])
            elif isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
                self.model.load_state_dict(checkpoint['state_dict'])
            else:
                self.model.load_state_dict(checkpoint)
        else:
            print(f"Warning: Model weights not found at {model_path}")
            print("Model initialized with random weights")

        self.model.to(self.device)
        self.model.eval()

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

    def preprocess_batch(self,
                        frame_triplets: List[Tuple[np.ndarray, np.ndarray, np.ndarray]]
                        ) -> torch.Tensor:
        """
        Preprocess batch of frame triplets.

        Args:
            frame_triplets: List of (prev_prev, prev, current) frame tuples

        Returns:
            Batch tensor of shape (B, 9, 288, 512)
        """
        batch = []

        for prev_prev, prev, current in frame_triplets:
            # Preprocess each frame
            pp = self.preprocess_frame(prev_prev)
            p = self.preprocess_frame(prev)
            c = self.preprocess_frame(current)

            # Concatenate along channel dimension: (9, 288, 512)
            combined = np.concatenate([pp, p, c], axis=0)
            batch.append(combined)

        # Convert to tensor
        batch_tensor = torch.FloatTensor(np.array(batch)).to(self.device)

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

    def detect_batch(self,
                    frame_triplets: List[Tuple[np.ndarray, np.ndarray, np.ndarray]]
                    ) -> List[Optional[Tuple[int, int]]]:
        """
        Detect ball in batch of frame triplets.

        Args:
            frame_triplets: List of (prev_prev, prev, current) frame tuples.
                           Each frame should be BGR numpy array.

        Returns:
            List of (x, y) ball positions or None for each triplet

        Example:
            >>> detector = BallDetector("models/tracknetv4_typeA.pth")
            >>> triplets = [(frame0, frame1, frame2), (frame1, frame2, frame3)]
            >>> positions = detector.detect_batch(triplets)
            >>> print(positions)
            [(120, 340), (125, 345)]
        """
        if not frame_triplets:
            return []

        # Get original frame size from first triplet
        original_size = (frame_triplets[0][2].shape[1], frame_triplets[0][2].shape[0])

        # Preprocess batch
        batch_tensor = self.preprocess_batch(frame_triplets)

        # Forward pass
        with torch.no_grad():
            heatmaps = self.model(batch_tensor)

        # Convert to numpy
        heatmaps_np = heatmaps.cpu().numpy()

        # Extract positions
        positions = []
        for i in range(len(frame_triplets)):
            # Use middle heatmap (index 1 of 3) for current frame
            heatmap = heatmaps_np[i, 1, :, :]

            position = self.extract_ball_position(heatmap, original_size)
            positions.append(position)

        return positions

    def detect_frame(self,
                    prev_prev_frame: np.ndarray,
                    prev_frame: np.ndarray,
                    current_frame: np.ndarray) -> Optional[Tuple[int, int]]:
        """
        Detect ball in single frame (convenience method).

        Args:
            prev_prev_frame: Frame at t-2
            prev_frame: Frame at t-1
            current_frame: Frame at t

        Returns:
            (x, y) ball position or None
        """
        positions = self.detect_batch([(prev_prev_frame, prev_frame, current_frame)])
        return positions[0] if positions else None

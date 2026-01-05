"""
Configuration system for the Padel CV Pipeline.

Provides dataclasses for configuration and YAML loading/saving functionality.
"""

import yaml
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Optional, Dict, Any, Tuple


@dataclass
class BallDetectionConfig:
    """Configuration for ball detection module."""

    model_path: str
    batch_size: int = 8
    confidence_threshold: float = 0.5
    seq_len: int = 8  # TrackNetV2 sequence length
    bg_mode: str = "concat"  # Background mode: concat, subtract, subtract_concat, or none
    input_size: Tuple[int, int] = (288, 512)  # (height, width)
    device: str = "cuda"


@dataclass
class PlayerDetectionConfig:
    """Configuration for player detection module."""

    model_name: str = "yolov8x"
    batch_size: int = 16
    confidence_threshold: float = 0.5
    device: str = "cuda"


@dataclass
class BallTrackingConfig:
    """Configuration for ball tracking module."""

    buffer_size: int = 30
    interpolate_max_gap: int = 10


@dataclass
class PlayerTrackingConfig:
    """Configuration for player tracking module."""

    track_activation_threshold: float = 0.25
    lost_track_buffer: int = 30
    minimum_matching_threshold: float = 0.8


@dataclass
class CourtConfig:
    """Configuration for court model and calibration."""

    width_meters: float = 10.0
    length_meters: float = 20.0
    service_box_length: float = 6.95
    keypoints_cache_path: Optional[str] = "./data/cache/court_keypoints.npy"
    auto_detect: bool = False  # Auto-detect court (not yet implemented)


@dataclass
class VisualizationConfig:
    """Configuration for visualization."""

    show_player_boxes: bool = True
    show_player_traces: bool = True
    show_player_labels: bool = True
    show_ball: bool = True
    show_ball_trajectory: bool = True
    show_court_keypoints: bool = False
    court_2d_canvas_size: Tuple[int, int] = (600, 1200)  # (width, height)
    trajectory_length: int = 10


@dataclass
class InputConfig:
    """Configuration for input video."""

    video_path: str
    max_frames: Optional[int] = None
    start_frame: int = 0


@dataclass
class OutputConfig:
    """Configuration for output files."""

    video_path: str
    csv_path: str
    court_2d_video: Optional[str] = None
    save_frames: bool = False
    frames_dir: Optional[str] = None


@dataclass
class ProcessingConfig:
    """Configuration for processing settings."""

    device: str = "cuda"
    cache_dir: str = "./data/cache"
    use_cache: bool = True
    verbose: bool = True


@dataclass
class PipelineConfig:
    """
    Main configuration for the Padel CV Pipeline.

    Contains all sub-configurations for different pipeline modules.
    """

    input: InputConfig
    output: OutputConfig
    ball_detection: BallDetectionConfig
    player_detection: PlayerDetectionConfig
    ball_tracking: BallTrackingConfig
    player_tracking: PlayerTrackingConfig
    court: CourtConfig
    visualization: VisualizationConfig
    processing: ProcessingConfig

    @classmethod
    def from_yaml(cls, yaml_path: str) -> "PipelineConfig":
        """
        Load configuration from YAML file.

        Args:
            yaml_path: Path to YAML configuration file

        Returns:
            PipelineConfig object

        Raises:
            FileNotFoundError: If YAML file doesn't exist
            ValueError: If YAML is invalid or missing required fields

        Example:
            >>> config = PipelineConfig.from_yaml("config/pipeline.yaml")
            >>> print(config.input.video_path)
        """
        yaml_path = Path(yaml_path)

        if not yaml_path.exists():
            raise FileNotFoundError(f"Config file not found: {yaml_path}")

        with open(yaml_path, 'r') as f:
            config_dict = yaml.safe_load(f)

        # Parse sub-configurations
        try:
            return cls(
                input=InputConfig(**config_dict.get('input', {})),
                output=OutputConfig(**config_dict.get('output', {})),
                ball_detection=BallDetectionConfig(**config_dict.get('ball_detection', {})),
                player_detection=PlayerDetectionConfig(**config_dict.get('player_detection', {})),
                ball_tracking=BallTrackingConfig(**config_dict.get('ball_tracking', {})),
                player_tracking=PlayerTrackingConfig(**config_dict.get('player_tracking', {})),
                court=CourtConfig(**config_dict.get('court', {})),
                visualization=VisualizationConfig(**config_dict.get('visualization', {})),
                processing=ProcessingConfig(**config_dict.get('processing', {}))
            )
        except TypeError as e:
            raise ValueError(f"Invalid configuration format: {e}")

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "PipelineConfig":
        """
        Create configuration from dictionary.

        Args:
            config_dict: Configuration dictionary

        Returns:
            PipelineConfig object
        """
        return cls.from_yaml_dict(config_dict)

    def to_yaml(self, yaml_path: str):
        """
        Save configuration to YAML file.

        Args:
            yaml_path: Path to output YAML file
        """
        yaml_path = Path(yaml_path)
        yaml_path.parent.mkdir(parents=True, exist_ok=True)

        config_dict = {
            'input': asdict(self.input),
            'output': asdict(self.output),
            'ball_detection': asdict(self.ball_detection),
            'player_detection': asdict(self.player_detection),
            'ball_tracking': asdict(self.ball_tracking),
            'player_tracking': asdict(self.player_tracking),
            'court': asdict(self.court),
            'visualization': asdict(self.visualization),
            'processing': asdict(self.processing)
        }

        with open(yaml_path, 'w') as f:
            yaml.dump(config_dict, f, default_flow_style=False, sort_keys=False)

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert configuration to dictionary.

        Returns:
            Configuration as nested dictionary
        """
        return {
            'input': asdict(self.input),
            'output': asdict(self.output),
            'ball_detection': asdict(self.ball_detection),
            'player_detection': asdict(self.player_detection),
            'ball_tracking': asdict(self.ball_tracking),
            'player_tracking': asdict(self.player_tracking),
            'court': asdict(self.court),
            'visualization': asdict(self.visualization),
            'processing': asdict(self.processing)
        }

    def validate(self) -> bool:
        """
        Validate configuration values.

        Returns:
            True if valid

        Raises:
            ValueError: If configuration is invalid
        """
        # Check required paths exist
        if not Path(self.input.video_path).exists():
            raise ValueError(f"Input video not found: {self.input.video_path}")

        if not Path(self.ball_detection.model_path).exists():
            raise ValueError(f"Ball detection model not found: {self.ball_detection.model_path}")

        # Check valid ranges
        if self.ball_detection.confidence_threshold < 0 or self.ball_detection.confidence_threshold > 1:
            raise ValueError("Ball detection confidence_threshold must be between 0 and 1")

        if self.player_detection.confidence_threshold < 0 or self.player_detection.confidence_threshold > 1:
            raise ValueError("Player detection confidence_threshold must be between 0 and 1")

        if self.ball_detection.batch_size < 1:
            raise ValueError("Batch size must be >= 1")

        if self.player_detection.batch_size < 1:
            raise ValueError("Batch size must be >= 1")

        # Check device
        if self.processing.device not in ["cuda", "cpu"]:
            raise ValueError("Device must be 'cuda' or 'cpu'")

        # Check bg_mode
        if self.ball_detection.bg_mode not in ["concat", "subtract", "subtract_concat", "none"]:
            raise ValueError("Ball detection bg_mode must be one of: concat, subtract, subtract_concat, none")

        return True


def create_default_config(input_video: str,
                          output_video: str,
                          ball_model_path: str) -> PipelineConfig:
    """
    Create default configuration with minimal required parameters.

    Args:
        input_video: Path to input video
        output_video: Path to output video
        ball_model_path: Path to ball detection model

    Returns:
        PipelineConfig with default values

    Example:
        >>> config = create_default_config(
        ...     "data/input/match.mp4",
        ...     "data/output/result.mp4",
        ...     "models/tracknetv4_typeA.pth"
        ... )
    """
    return PipelineConfig(
        input=InputConfig(video_path=input_video),
        output=OutputConfig(
            video_path=output_video,
            csv_path=output_video.replace('.mp4', '.csv')
        ),
        ball_detection=BallDetectionConfig(model_path=ball_model_path),
        player_detection=PlayerDetectionConfig(),
        ball_tracking=BallTrackingConfig(),
        player_tracking=PlayerTrackingConfig(),
        court=CourtConfig(),
        visualization=VisualizationConfig(),
        processing=ProcessingConfig()
    )

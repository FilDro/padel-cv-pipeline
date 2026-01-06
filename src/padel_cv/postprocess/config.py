"""
Configuration dataclasses for post-processing optimization.
"""

from dataclasses import dataclass, field
from typing import Optional
import yaml
from pathlib import Path


@dataclass
class InputConfig:
    """Input configuration"""
    csv_path: str = "./data/output/tracking_data.csv"


@dataclass
class OutputConfig:
    """Output configuration"""
    csv_path: str = "./data/output/tracking_data_optimized.csv"
    report_path: str = "./data/output/optimization_report.md"
    visualizations_dir: str = "./data/output/visualizations/optimized/"
    preserve_original: bool = True


@dataclass
class ConsolidationConfig:
    """Track consolidation parameters"""
    # Spatial clustering
    quadrant_split_x: float = 5.0  # meters (left/right split)
    quadrant_split_y: float = 10.0  # meters (top/bottom split)
    quadrant_tolerance: float = 0.5  # meters (boundary buffer)

    # Temporal gap analysis
    max_time_gap_frames: int = 30  # ~1 second at 30fps
    max_spatial_gap_meters: float = 3.0

    # Velocity continuity
    check_velocity_continuity: bool = True
    max_velocity_change_mps: float = 5.0

    # Filtering
    min_track_duration_frames: int = 10
    expected_player_count: int = 4


@dataclass
class MovingAverageConfig:
    """Moving average smoothing parameters"""
    window_size: int = 5


@dataclass
class GaussianConfig:
    """Gaussian smoothing parameters"""
    sigma: float = 2.0


@dataclass
class KalmanConfig:
    """Kalman filter smoothing parameters"""
    process_noise: float = 0.1
    measurement_noise: float = 0.5


@dataclass
class SmoothingConfig:
    """Trajectory smoothing configuration"""
    enabled: bool = True
    method: str = "moving_average"  # or "gaussian", "kalman"
    moving_average: MovingAverageConfig = field(default_factory=MovingAverageConfig)
    gaussian: GaussianConfig = field(default_factory=GaussianConfig)
    kalman: KalmanConfig = field(default_factory=KalmanConfig)

    def get_method_params(self) -> dict:
        """Get parameters for selected smoothing method"""
        if self.method == "moving_average":
            return {"window_size": self.moving_average.window_size}
        elif self.method == "gaussian":
            return {"sigma": self.gaussian.sigma}
        elif self.method == "kalman":
            return {
                "process_noise": self.kalman.process_noise,
                "measurement_noise": self.kalman.measurement_noise
            }
        return {}


@dataclass
class InterpolationConfig:
    """Gap interpolation configuration"""
    enabled: bool = True
    max_gap_frames: int = 10
    method: str = "linear"  # or "quadratic", "cubic"


@dataclass
class OutlierDetectionConfig:
    """Outlier detection configuration"""
    enabled: bool = True
    max_velocity_mps: float = 10.0
    max_acceleration_mps2: float = 20.0
    enforce_court_boundaries: bool = True
    boundary_tolerance_meters: float = 1.0


@dataclass
class ValidationConfig:
    """Validation configuration"""
    check_player_count: bool = True
    check_teleportation: bool = True
    max_frame_displacement_meters: float = 2.0
    min_track_coverage_percent: float = 70.0
    generate_comparison_plots: bool = True
    generate_heatmaps: bool = True


@dataclass
class OptimizationConfig:
    """Main optimization configuration"""
    input: InputConfig = field(default_factory=InputConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    consolidation: ConsolidationConfig = field(default_factory=ConsolidationConfig)
    smoothing: SmoothingConfig = field(default_factory=SmoothingConfig)
    interpolation: InterpolationConfig = field(default_factory=InterpolationConfig)
    outlier_detection: OutlierDetectionConfig = field(default_factory=OutlierDetectionConfig)
    validation: ValidationConfig = field(default_factory=ValidationConfig)

    @classmethod
    def from_yaml(cls, path: str) -> 'OptimizationConfig':
        """Load configuration from YAML file"""
        with open(path, 'r') as f:
            config_dict = yaml.safe_load(f)

        return cls(
            input=InputConfig(**config_dict.get('input', {})),
            output=OutputConfig(**config_dict.get('output', {})),
            consolidation=ConsolidationConfig(**config_dict.get('consolidation', {})),
            smoothing=cls._parse_smoothing(config_dict.get('smoothing', {})),
            interpolation=InterpolationConfig(**config_dict.get('interpolation', {})),
            outlier_detection=OutlierDetectionConfig(**config_dict.get('outlier_detection', {})),
            validation=ValidationConfig(**config_dict.get('validation', {}))
        )

    @staticmethod
    def _parse_smoothing(smoothing_dict: dict) -> SmoothingConfig:
        """Parse smoothing configuration with nested configs"""
        return SmoothingConfig(
            enabled=smoothing_dict.get('enabled', True),
            method=smoothing_dict.get('method', 'moving_average'),
            moving_average=MovingAverageConfig(**smoothing_dict.get('moving_average', {})),
            gaussian=GaussianConfig(**smoothing_dict.get('gaussian', {})),
            kalman=KalmanConfig(**smoothing_dict.get('kalman', {}))
        )

    @classmethod
    def default(cls) -> 'OptimizationConfig':
        """Create default configuration"""
        return cls()

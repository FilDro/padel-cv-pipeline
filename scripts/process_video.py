#!/usr/bin/env python3
"""
CLI entry point for Padel CV Pipeline video processing.

Usage:
    python scripts/process_video.py --config config/pipeline.yaml
    python scripts/process_video.py --input video.mp4 --output annotated.mp4
    python scripts/process_video.py --help
"""

import argparse
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from padel_cv.pipeline import PadelPipeline
from padel_cv.utils.config import PipelineConfig


def main():
    """Main entry point for CLI."""
    parser = argparse.ArgumentParser(
        description="Padel CV Pipeline - Phase 1 MVP",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process video using config file
  python scripts/process_video.py --config config/pipeline.yaml

  # Process video with custom input/output paths
  python scripts/process_video.py --input match.mp4 --output annotated.mp4

  # Process only first 100 frames for testing
  python scripts/process_video.py --input match.mp4 --max-frames 100

  # Use specific device
  python scripts/process_video.py --input match.mp4 --device cpu
        """
    )

    # Configuration arguments
    parser.add_argument(
        "--config",
        type=str,
        default="config/pipeline.yaml",
        help="Path to pipeline configuration YAML file (default: config/pipeline.yaml)"
    )

    # Override arguments
    parser.add_argument(
        "--input",
        type=str,
        help="Input video path (overrides config)"
    )

    parser.add_argument(
        "--output",
        type=str,
        help="Output video path (overrides config)"
    )

    parser.add_argument(
        "--csv",
        type=str,
        help="Output CSV path for tracking data (overrides config)"
    )

    parser.add_argument(
        "--max-frames",
        type=int,
        help="Maximum number of frames to process (overrides config)"
    )

    parser.add_argument(
        "--device",
        type=str,
        choices=["cuda", "cpu"],
        help="Processing device (overrides config)"
    )

    # Model arguments
    parser.add_argument(
        "--ball-model",
        type=str,
        help="Path to ball detection model (overrides config)"
    )

    parser.add_argument(
        "--player-model",
        type=str,
        help="Player detection model name (overrides config)"
    )

    # Visualization arguments
    parser.add_argument(
        "--no-court-2d",
        action="store_true",
        help="Disable 2D court visualization output"
    )

    parser.add_argument(
        "--show-keypoints",
        action="store_true",
        help="Show court keypoints on annotated frames"
    )

    # Calibration arguments
    parser.add_argument(
        "--recalibrate",
        action="store_true",
        help="Force manual court recalibration (ignore cached keypoints)"
    )

    args = parser.parse_args()

    # Load configuration
    config_path = Path(args.config)

    if not config_path.exists():
        print(f"Error: Configuration file not found: {config_path}")
        print("Creating default configuration template...")
        create_default_config(config_path)
        print(f"Please edit {config_path} and run again.")
        return 1

    try:
        config = PipelineConfig.from_yaml(str(config_path))
    except Exception as e:
        print(f"Error loading configuration: {e}")
        return 1

    # Apply command-line overrides
    if args.input:
        config.input.video_path = args.input

    if args.output:
        config.output.video_path = args.output

    if args.csv:
        config.output.csv_path = args.csv

    if args.max_frames is not None:
        config.input.max_frames = args.max_frames

    if args.device:
        config.processing.device = args.device

    if args.ball_model:
        config.ball_detection.model_path = args.ball_model

    if args.player_model:
        config.player_detection.model_name = args.player_model

    if args.no_court_2d:
        config.output.court_2d_video = None

    if args.show_keypoints:
        config.visualization.show_court_keypoints = True

    if args.recalibrate:
        # Clear cached keypoints
        cache_dir = Path(config.processing.cache_dir)
        keypoints_path = cache_dir / "court_keypoints.npy"
        if keypoints_path.exists():
            keypoints_path.unlink()
            print(f"Cleared cached keypoints from {keypoints_path}")

    # Validate configuration
    if not config.validate():
        print("Error: Invalid configuration")
        return 1

    # Verify input video exists
    if not Path(config.input.video_path).exists():
        print(f"Error: Input video not found: {config.input.video_path}")
        return 1

    # Run pipeline
    try:
        pipeline = PadelPipeline(config)
        pipeline.run()
        return 0

    except KeyboardInterrupt:
        print("\n\nPipeline interrupted by user")
        return 130

    except Exception as e:
        print(f"\nError during pipeline execution: {e}")
        import traceback
        traceback.print_exc()
        return 1


def create_default_config(config_path: Path):
    """
    Create a default configuration file template.

    Args:
        config_path: Path where to save the config
    """
    config_path.parent.mkdir(parents=True, exist_ok=True)

    default_config = """# Padel CV Pipeline Configuration
# Phase 1 MVP

input:
  video_path: ./data/input/match.mp4
  max_frames: null  # Process all frames (or set number for testing)

output:
  video_path: ./data/output/annotated_match.mp4
  csv_path: ./data/output/tracking_data.csv
  court_2d_video: ./data/output/court_2d.mp4

processing:
  device: cuda  # cuda or cpu
  cache_dir: ./data/cache
  save_court_keypoints: true

ball_detection:
  model_path: ./models/tracknetv4_typeA.pth
  model_type: TypeA  # TypeA or TypeB
  batch_size: 8
  confidence_threshold: 0.5
  input_size: [288, 512]

player_detection:
  model_name: yolov8x  # yolov8n/s/m/l/x
  confidence_threshold: 0.5
  batch_size: 16

tracking:
  ball:
    buffer_size: 30
    interpolate_max_gap: 10
    min_history: 3

  player:
    track_activation_threshold: 0.25
    lost_track_buffer: 30
    minimum_matching_threshold: 0.8
    minimum_consecutive_frames: 3

court:
  width_meters: 10.0
  length_meters: 20.0
  service_box_length: 6.95

visualization:
  show_player_boxes: true
  show_player_labels: true
  show_player_traces: true
  show_ball: true
  show_ball_trajectory: true
  show_court_keypoints: false
  ball_trajectory_length: 15
  court_2d_canvas_size: [600, 1200]
"""

    with open(config_path, 'w') as f:
        f.write(default_config)

    print(f"Created default configuration at {config_path}")


if __name__ == "__main__":
    sys.exit(main())

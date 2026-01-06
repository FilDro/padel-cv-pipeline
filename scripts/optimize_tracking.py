#!/usr/bin/env python3
"""
CLI tool for post-processing optimization of player tracking data.

This tool consolidates fragmented track IDs, smooths trajectories,
and validates tracking quality - all without requiring video re-inference.

Usage:
    python scripts/optimize_tracking.py --config config/optimization.yaml
    python scripts/optimize_tracking.py --config config/optimization.yaml --max-time-gap 45
    python scripts/optimize_tracking.py --config config/optimization.yaml --dry-run
"""

import argparse
import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from padel_cv.postprocess.config import OptimizationConfig
from padel_cv.postprocess.track_optimizer import TrackOptimizer


def parse_args():
    """Parse command-line arguments"""
    parser = argparse.ArgumentParser(
        description="Post-processing optimization for padel player tracking",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage with default config
  python scripts/optimize_tracking.py --config config/optimization.yaml

  # Override consolidation parameters
  python scripts/optimize_tracking.py --config config/optimization.yaml \\
      --max-time-gap 45 --max-spatial-gap 4.0

  # Disable optional processing
  python scripts/optimize_tracking.py --config config/optimization.yaml \\
      --no-smoothing --no-interpolation

  # Dry run (preview consolidation without saving)
  python scripts/optimize_tracking.py --config config/optimization.yaml --dry-run

  # Generate report only
  python scripts/optimize_tracking.py --config config/optimization.yaml --report-only
        """
    )

    # Required arguments
    parser.add_argument(
        '--config',
        type=str,
        required=True,
        help='Path to YAML configuration file'
    )

    # Optional parameter overrides
    parser.add_argument(
        '--max-time-gap',
        type=int,
        help='Override max_time_gap_frames from config'
    )
    parser.add_argument(
        '--max-spatial-gap',
        type=float,
        help='Override max_spatial_gap_meters from config'
    )
    parser.add_argument(
        '--smoothing-method',
        type=str,
        choices=['moving_average', 'gaussian', 'kalman'],
        help='Override smoothing method'
    )

    # Disable flags
    parser.add_argument(
        '--no-smoothing',
        action='store_true',
        help='Disable trajectory smoothing'
    )
    parser.add_argument(
        '--no-interpolation',
        action='store_true',
        help='Disable gap interpolation'
    )
    parser.add_argument(
        '--no-outlier-detection',
        action='store_true',
        help='Disable outlier detection'
    )

    # Operation modes
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Preview consolidation without saving'
    )
    parser.add_argument(
        '--report-only',
        action='store_true',
        help='Generate comparison report from existing optimized CSV'
    )

    # Output options
    parser.add_argument(
        '--output',
        type=str,
        help='Custom output CSV path (overrides config)'
    )
    parser.add_argument(
        '--verbose',
        '-v',
        action='store_true',
        help='Detailed logging'
    )

    return parser.parse_args()


def main():
    """Main entry point"""
    args = parse_args()

    # Load configuration
    print(f"Loading configuration from {args.config}...")
    config = OptimizationConfig.from_yaml(args.config)

    # Apply command-line overrides
    if args.max_time_gap is not None:
        config.consolidation.max_time_gap_frames = args.max_time_gap
        print(f"  Override: max_time_gap_frames = {args.max_time_gap}")

    if args.max_spatial_gap is not None:
        config.consolidation.max_spatial_gap_meters = args.max_spatial_gap
        print(f"  Override: max_spatial_gap_meters = {args.max_spatial_gap}")

    if args.smoothing_method is not None:
        config.smoothing.method = args.smoothing_method
        print(f"  Override: smoothing method = {args.smoothing_method}")

    if args.no_smoothing:
        config.smoothing.enabled = False
        print("  Override: smoothing disabled")

    if args.no_interpolation:
        config.interpolation.enabled = False
        print("  Override: interpolation disabled")

    if args.no_outlier_detection:
        config.outlier_detection.enabled = False
        print("  Override: outlier detection disabled")

    if args.output:
        config.output.csv_path = args.output
        print(f"  Override: output path = {args.output}")

    # Initialize optimizer
    optimizer = TrackOptimizer(config)

    # Execute based on mode
    if args.dry_run:
        print("\n=== DRY RUN MODE ===\n")
        consolidation_map = optimizer.preview_consolidation()

        print("Consolidation Preview:")
        print(f"  Total unique IDs: {len(consolidation_map)}")
        print(f"  Consolidated to: {len(set(consolidation_map.values()))} players\n")

        print("Mapping:")
        for old_id, new_id in sorted(consolidation_map.items()):
            if old_id == new_id:
                print(f"  ID {old_id} → ID {new_id} (no change)")
            else:
                print(f"  ID {old_id} → ID {new_id} (merged)")

        print("\nTo apply this consolidation, run without --dry-run")
        return 0

    elif args.report_only:
        print("\n=== REPORT ONLY MODE ===\n")
        optimizer.generate_report_only()
        return 0

    else:
        print("\n=== RUNNING OPTIMIZATION ===\n")
        result = optimizer.run()

        print("\n=== OPTIMIZATION COMPLETE ===")
        print(f"  Optimized CSV: {config.output.csv_path}")
        print(f"  Report: {config.output.report_path}")
        if config.validation.generate_comparison_plots:
            print(f"  Visualizations: {config.output.visualizations_dir}")

        return 0


if __name__ == "__main__":
    sys.exit(main())

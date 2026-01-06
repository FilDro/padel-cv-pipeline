#!/usr/bin/env python3
"""
Create annotated video using optimized tracking data.

This script reads the optimized CSV (with consolidated player IDs) and
generates a video with bounding box overlays, without re-running detection.

Usage:
    python scripts/create_overlay_video.py --csv data/output/tracking_data_optimized.csv
    python scripts/create_overlay_video.py --csv data/output/tracking_data_optimized.csv --input video.mp4
"""

import argparse
import sys
from pathlib import Path
import pandas as pd
import cv2
import numpy as np
from tqdm import tqdm

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))


def load_or_compute_homography(cache_dir: str = './data/cache'):
    """
    Load cached homography matrix or compute from court keypoints.

    Returns:
        H_inv: Inverse homography matrix (world → pixel)
    """
    from padel_cv.transform.court_model import PadelCourtModel
    from padel_cv.transform.homography import HomographyEngine

    # Try loading cached homography first
    homography_path = Path(cache_dir) / 'homography_matrix.npy'

    if homography_path.exists():
        print("  Loading cached homography matrix...")
        H = np.load(homography_path)
        return np.linalg.inv(H)  # Return world → pixel

    # Otherwise, compute from court keypoints
    keypoints_path = Path(cache_dir) / 'court_keypoints.npy'

    if not keypoints_path.exists():
        raise FileNotFoundError(
            f"Neither homography matrix nor court keypoints found in {cache_dir}. "
            f"Please run the pipeline first to generate court calibration."
        )

    print("  Computing homography from court keypoints...")
    court_keypoints = np.load(keypoints_path)

    # Initialize homography engine
    court_model = PadelCourtModel()
    homography_engine = HomographyEngine(court_model)

    # Compute homography (pixel → world)
    H = homography_engine.compute_homography(court_keypoints)

    # Save for future use
    np.save(homography_path, H)
    print(f"  Saved homography matrix to {homography_path}")

    # Return inverse (world → pixel)
    return np.linalg.inv(H)


def world_to_pixel(x_world, y_world, H_world_to_pixel):
    """
    Convert world coordinates to pixel coordinates.

    Args:
        x_world: X coordinate in meters
        y_world: Y coordinate in meters
        H_world_to_pixel: Homography matrix (world → pixel)

    Returns:
        Tuple of (x_pixel, y_pixel)
    """
    # Convert world point to homogeneous coordinates
    world_point = np.array([x_world, y_world, 1.0])

    # Transform to pixel coordinates
    pixel_point = H_world_to_pixel @ world_point
    pixel_point /= pixel_point[2]  # Normalize

    return int(pixel_point[0]), int(pixel_point[1])


def extract_player_ids(df):
    """Extract unique player IDs from DataFrame columns."""
    player_cols = [col for col in df.columns if col.startswith('player_') and col.endswith('_x_world')]
    return sorted([int(col.split('_')[1]) for col in player_cols])


def create_annotated_video(
    input_video: str,
    output_video: str,
    csv_path: str,
    homography_path: str = './data/cache/homography_matrix.npy',
    bbox_width: int = 80,
    bbox_height: int = 120,
    show_labels: bool = True,
    show_ball: bool = True
):
    """
    Create video with bounding box overlays from optimized tracking CSV.

    Args:
        input_video: Path to input video file
        output_video: Path to output annotated video
        csv_path: Path to tracking CSV (optimized or original)
        homography_path: Path to cached homography matrix
        bbox_width: Bounding box width in pixels
        bbox_height: Bounding box height in pixels
        show_labels: Whether to show player ID labels
        show_ball: Whether to show ball position
    """
    # Load tracking data
    print(f"Loading tracking data from {csv_path}...")
    df = pd.read_csv(csv_path)
    player_ids = extract_player_ids(df)
    print(f"  Found {len(player_ids)} players: {player_ids}")

    # Load or compute homography matrix
    print(f"Loading homography matrix...")
    cache_dir = str(Path(homography_path).parent)
    H_world_to_pixel = load_or_compute_homography(cache_dir)

    # Open video
    print(f"Opening input video: {input_video}...")
    cap = cv2.VideoCapture(input_video)

    if not cap.isOpened():
        raise ValueError(f"Could not open video: {input_video}")

    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"  Video: {width}x{height} @ {fps} fps, {total_frames} frames")

    # Create output video writer
    print(f"Creating output video: {output_video}...")
    Path(output_video).parent.mkdir(parents=True, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_video, fourcc, fps, (width, height))

    if not out.isOpened():
        raise ValueError(f"Could not create output video: {output_video}")

    # Define colors for each player (BGR format)
    colors = [
        (0, 0, 255),    # Red
        (255, 0, 0),    # Blue
        (0, 255, 0),    # Green
        (0, 165, 255),  # Orange
        (255, 0, 255),  # Magenta
        (0, 255, 255),  # Yellow
    ]

    # Process frames
    print("\nProcessing frames...")
    frame_idx = 0

    with tqdm(total=len(df), desc="Annotating frames") as pbar:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Get corresponding row from CSV (frame numbers start at 2 in your CSV)
            csv_row = df[df['frame'] == frame_idx + 2]

            if len(csv_row) > 0:
                row = csv_row.iloc[0]

                # Draw players
                for idx, player_id in enumerate(player_ids):
                    x_col = f'player_{player_id}_x_world'
                    y_col = f'player_{player_id}_y_world'

                    if pd.notna(row[x_col]) and pd.notna(row[y_col]):
                        # Convert world coords to pixel coords
                        x_pixel, y_pixel = world_to_pixel(
                            row[x_col],
                            row[y_col],
                            H_world_to_pixel
                        )

                        # Calculate bounding box (player position is at feet, so adjust upward)
                        # Bottom center of box at player position (feet)
                        x1 = x_pixel - bbox_width // 2
                        y1 = y_pixel - bbox_height  # Box extends upward from feet
                        x2 = x_pixel + bbox_width // 2
                        y2 = y_pixel  # Bottom of box at feet position

                        # Draw bounding box
                        color = colors[idx % len(colors)]
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)

                        # Draw label
                        if show_labels:
                            label = f"Player {player_id}"
                            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]

                            # Draw label background (above the box)
                            cv2.rectangle(
                                frame,
                                (x1, y1 - label_size[1] - 10),
                                (x1 + label_size[0] + 10, y1),
                                color,
                                -1
                            )

                            # Draw label text
                            cv2.putText(
                                frame,
                                label,
                                (x1 + 5, y1 - 5),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.6,
                                (255, 255, 255),
                                2
                            )

                # Draw ball
                if show_ball and pd.notna(row['ball_x_pixel']) and pd.notna(row['ball_y_pixel']):
                    ball_x = int(row['ball_x_pixel'])
                    ball_y = int(row['ball_y_pixel'])
                    cv2.circle(frame, (ball_x, ball_y), 8, (0, 255, 255), -1)  # Yellow filled circle
                    cv2.circle(frame, (ball_x, ball_y), 8, (0, 0, 0), 2)  # Black outline

            # Write frame
            out.write(frame)
            frame_idx += 1
            pbar.update(1)

    # Cleanup
    cap.release()
    out.release()

    print(f"\n✓ Annotated video saved to: {output_video}")
    print(f"  Total frames processed: {frame_idx}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Create annotated video from optimized tracking data",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage with optimized CSV
  python scripts/create_overlay_video.py --csv data/output/tracking_data_optimized.csv

  # Custom input/output paths
  python scripts/create_overlay_video.py \\
      --csv data/output/tracking_data_optimized.csv \\
      --input data/input/match.mp4 \\
      --output data/output/annotated_optimized.mp4

  # Disable ball overlay
  python scripts/create_overlay_video.py \\
      --csv data/output/tracking_data_optimized.csv \\
      --no-ball
        """
    )

    parser.add_argument(
        '--csv',
        type=str,
        required=True,
        help='Path to tracking CSV file (optimized or original)'
    )

    parser.add_argument(
        '--input',
        type=str,
        default='./data/input/match.mp4',
        help='Input video path (default: ./data/input/match.mp4)'
    )

    parser.add_argument(
        '--output',
        type=str,
        default='./data/output/annotated_optimized.mp4',
        help='Output video path (default: ./data/output/annotated_optimized.mp4)'
    )

    parser.add_argument(
        '--homography',
        type=str,
        default='./data/cache/homography_matrix.npy',
        help='Path to homography matrix (default: ./data/cache/homography_matrix.npy)'
    )

    parser.add_argument(
        '--bbox-width',
        type=int,
        default=100,
        help='Bounding box width in pixels (default: 100)'
    )

    parser.add_argument(
        '--bbox-height',
        type=int,
        default=180,
        help='Bounding box height in pixels (default: 180)'
    )

    parser.add_argument(
        '--no-labels',
        action='store_true',
        help='Disable player ID labels'
    )

    parser.add_argument(
        '--no-ball',
        action='store_true',
        help='Disable ball overlay'
    )

    args = parser.parse_args()

    # Verify files exist
    if not Path(args.csv).exists():
        print(f"Error: CSV file not found: {args.csv}")
        return 1

    if not Path(args.input).exists():
        print(f"Error: Input video not found: {args.input}")
        return 1

    # Check if either homography or keypoints exist
    cache_dir = Path(args.homography).parent
    homography_exists = Path(args.homography).exists()
    keypoints_exist = (cache_dir / 'court_keypoints.npy').exists()

    if not homography_exists and not keypoints_exist:
        print(f"Error: Neither homography matrix nor court keypoints found in {cache_dir}")
        print("Please run the pipeline first to generate court calibration.")
        return 1

    # Create annotated video
    try:
        create_annotated_video(
            input_video=args.input,
            output_video=args.output,
            csv_path=args.csv,
            homography_path=args.homography,
            bbox_width=args.bbox_width,
            bbox_height=args.bbox_height,
            show_labels=not args.no_labels,
            show_ball=not args.no_ball
        )
        return 0

    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    sys.exit(main())

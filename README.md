# Padel CV Analytics Pipeline - Phase 1 MVP

Computer vision pipeline for automated padel match analysis using ball tracking, player detection, and court mapping.

## Features

- **Ball Detection**: TrackNetV4 motion-aware ball tracking
- **Player Detection**: YOLOv8 for multi-player detection
- **Player Tracking**: ByteTrack for persistent ID assignment across frames
- **Court Calibration**: Manual 12-point keypoint selection with homography transform
- **Coordinate Mapping**: Transform pixel coordinates to real-world court coordinates (meters)
- **Visualization**: Real-time overlay of detections, tracking, and 2D court projection
- **Data Export**: CSV output with frame-by-frame positions and velocities

## Project Structure

```
padel_cv_pipeline/
├── src/padel_cv/          # Main source code
│   ├── detection/         # Ball, player, court detection modules
│   ├── tracking/          # Ball and player tracking
│   ├── transform/         # Homography and coordinate transformation
│   ├── visualization/     # Frame annotation and 2D court rendering
│   ├── utils/             # Video I/O, geometry, config utilities
│   └── pipeline.py        # Main pipeline orchestrator
├── config/                # YAML configuration files
├── models/                # Model weights (download separately)
├── data/                  # Input videos, outputs, cache
├── tests/                 # Unit and integration tests
├── scripts/               # CLI scripts
└── notebooks/             # Jupyter notebooks for experimentation
```

## Installation

### Option 1: Using Conda (Recommended)

```bash
# Clone repository
cd /Users/filip/Desktop/Padel
cd padel_cv_pipeline

# Create conda environment
conda env create -f environment.yml
conda activate padel_cv
```

### Option 2: Using pip

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Download Model Weights

See `models/README.md` for instructions on downloading TrackNetV4 and YOLOv8 weights.

## Quick Start

```bash
# Activate environment
conda activate padel_cv

# Process a video
python scripts/process_video.py \
    --input data/input/match.mp4 \
    --output data/output/annotated.mp4

# Or use config file
python scripts/process_video.py --config config/pipeline.yaml
```

## Configuration

Edit `config/pipeline.yaml` to customize:
- Input/output paths
- Model parameters
- Detection thresholds
- Visualization options

Example configuration:
```yaml
input:
  video_path: ./data/input/match.mp4

output:
  video_path: ./data/output/annotated_match.mp4
  csv_path: ./data/output/tracking_data.csv

ball_detection:
  model_path: ./models/tracknetv4_typeA.pth
  confidence_threshold: 0.5

player_detection:
  model_name: "yolov8x"
  confidence_threshold: 0.5
```

## Usage

### Court Calibration

On first run, you'll be prompted to click 12 court keypoints in order:
1. Top-left corner
2. Top-right corner
3. Bottom-left corner
4. Bottom-right corner
5-8. Service T points
9-10. Center line top/bottom
11-12. Baseline marks

The homography matrix will be computed and cached for future use.

### Output Files

- **Annotated Video**: Input video with bounding boxes, tracking IDs, ball trajectory
- **CSV Data**: Frame-by-frame positions in both pixel and world coordinates
- **2D Court Video**: Overhead court visualization with player and ball positions

## Development

### Running Tests

```bash
pytest tests/ -v --cov=src/padel_cv
```

### Project Status

Phase 1 MVP (In Development)
- [x] Project structure and setup
- [ ] Video I/O and utilities
- [ ] Ball detection (TrackNetV4)
- [ ] Player detection (YOLOv8)
- [ ] Tracking modules
- [ ] Homography transform
- [ ] Visualization
- [ ] Pipeline integration
- [ ] Documentation and testing

## Architecture

Based on the architecture specification in `/Users/filip/Desktop/Padel/padel_cv_architecture.md`.

Phase 1 implements:
1. Video Ingestion (file-based)
2. Detection Layer (Ball, Player, Court)
3. Tracking Layer (ByteTrack)
4. Coordinate Transform (Homography)
5. Visualization (Annotations + 2D court)
6. Data Export (CSV)

Future phases will add:
- Pose estimation and metrics
- Shot classification
- Rally state machine
- TimescaleDB integration
- REST API with WebSocket

## Dependencies

- **PyTorch**: Deep learning framework
- **Ultralytics**: YOLOv8 implementation
- **Supervision**: Tracking and visualization utilities
- **OpenCV**: Video processing
- **NumPy/SciPy**: Scientific computing

## License

TBD

## Contributing

This project is in active development. See implementation plan in `/Users/filip/.claude/plans/lovely-crafting-locket.md`.

## Credits

Architecture inspired by:
- TrackNetV4 for ball detection approach
- padel_analytics for pipeline patterns
- supervision library for tracking utilities

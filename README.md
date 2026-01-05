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

## API Usage

### Using as Python Library

```python
from padel_cv import PadelPipeline, PipelineConfig

# Load configuration
config = PipelineConfig.from_yaml("config/pipeline.yaml")

# Run complete pipeline
pipeline = PadelPipeline(config)
pipeline.run()
```

### Using Individual Components

```python
# Ball detection
from padel_cv import BallDetector

ball_detector = BallDetector(
    model_path="models/tracknetv4_typeA.pth",
    model_type="TypeA",
    confidence_threshold=0.5
)
ball_position = ball_detector.detect_frame(prev_prev, prev, current)

# Player detection
from padel_cv import PlayerDetector

player_detector = PlayerDetector(
    model_name="yolov8x",
    confidence=0.5
)
detections = player_detector.detect_frame(frame)

# Player tracking
from padel_cv import PlayerTracker

tracker = PlayerTracker()
tracker.set_court_zone(court_keypoints)
tracked = tracker.update(detections)

# Homography transform
from padel_cv import HomographyEngine, PadelCourtModel

court_model = PadelCourtModel()
homography = HomographyEngine(court_model)
homography.compute_homography(image_keypoints)

world_pos = homography.pixel_to_world((x_pixel, y_pixel))
```

## Development

### Running Tests

```bash
pytest tests/ -v --cov=src/padel_cv
```

### Project Status

**Phase 1 MVP - COMPLETE**
- [x] Project structure and setup
- [x] Video I/O and utilities
- [x] Ball detection (TrackNetV4)
- [x] Player detection (YOLOv8)
- [x] Tracking modules (Ball + Player)
- [x] Homography transform
- [x] Visualization (Frame annotation + 2D court)
- [x] Pipeline integration
- [x] CLI and configuration system
- [x] Documentation

**Ready for testing and deployment!**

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

## Performance

### Expected Frame Rates (1080p video)

| Hardware | YOLOv8 Model | FPS |
|----------|--------------|-----|
| RTX 4090 | yolov8x | 40-50 |
| RTX 3060 | yolov8x | 15-20 |
| RTX 3060 | yolov8m | 25-30 |
| CPU (i7) | yolov8n | 2-3 |

### Optimization Tips

1. **Use GPU**: Ensure CUDA is properly installed
2. **Adjust batch size**: Increase for faster processing (if VRAM allows)
3. **Smaller model**: Use yolov8m or yolov8l instead of yolov8x for speed
4. **Reduce resolution**: Process at 720p if 1080p is too slow

## Troubleshooting

### CUDA Out of Memory
- Reduce batch size in configuration
- Use smaller YOLO model (yolov8m or yolov8l)
- Process fewer frames at once

### Low Detection Accuracy
- Increase confidence thresholds
- Use yolov8x for better player detection
- Fine-tune TrackNetV4 on padel-specific data
- Ensure proper court calibration

### Calibration Issues
- Click keypoints carefully in the correct order
- Ensure all 12 points are visible in frame
- Use --recalibrate flag to redo calibration
- Check reprojection error (should be < 0.5m)

## Dependencies

- **PyTorch**: Deep learning framework
- **Ultralytics**: YOLOv8 implementation
- **Supervision**: Tracking and visualization utilities
- **OpenCV**: Video processing
- **NumPy/SciPy**: Scientific computing
- **pandas**: Data export
- **tqdm**: Progress bars
- **pyyaml**: Configuration files

## License

TBD

## Contributing

This project is in active development. See implementation plan in `/Users/filip/.claude/plans/lovely-crafting-locket.md`.

## Credits

Architecture inspired by:
- TrackNetV4 for ball detection approach
- padel_analytics for pipeline patterns
- supervision library for tracking utilities

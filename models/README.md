# Model Weights

This directory contains the pre-trained model weights for the Padel CV Pipeline.

## Required Models

### 1. TrackNetV2 Ball Detection ✅ AVAILABLE

TrackNetV2 is used for precise ball tracking in video frames. **Pretrained weights are available from padel_analytics!**

**Download: Google Drive (Recommended)**
1. Visit: https://drive.google.com/drive/folders/1joO7w1Am7B418SIqGBq90YipQl81FMzh?usp=drive_link
2. Download the TrackNet model checkpoint (.pth file)
3. Place in this directory as: `models/tracknet_v2.pth`

**Model Details:**
- Architecture: U-Net based encoder-decoder
- Input: 8 consecutive frames (24 channels) + background (3 channels) = 27 channels
- Output: 8 heatmaps (288×512)
- Proven on padel videos from padel_analytics project
- No motion attention (simpler than TrackNetV4)

**Alternative: Train Your Own TrackNetV2**

If you want to fine-tune on your own padel videos:
1. Collect padel match videos
2. Annotate ball positions frame by frame
3. Follow TrackNetV2 training procedure from padel_analytics
4. Save weights to `models/tracknet_v2_custom.pth`

### 2. YOLOv8 Player Detection

YOLOv8 weights are downloaded automatically by the ultralytics library on first use.

**Available Models:**
- `yolov8n.pt` - Nano (fastest, least accurate)
- `yolov8s.pt` - Small
- `yolov8m.pt` - Medium (balanced)
- `yolov8l.pt` - Large
- `yolov8x.pt` - Extra Large (most accurate, recommended)

**No manual download needed.** The ultralytics library will automatically download the specified model when you run the pipeline.

To use a specific model, set it in `config/models.yaml`:
```yaml
player_detection:
  model_name: "yolov8x"  # Change to yolov8n, yolov8s, etc.
```

**Note:** First run will take longer as the model downloads (~100MB for yolov8x).

## Model Storage

Place your downloaded weights in this directory:

```
models/
├── README.md          (this file)
└── tracknet_v2.pth    (download from Google Drive)
```

YOLOv8 weights will be cached in `~/.cache/torch/hub/checkpoints/` by the ultralytics library.

## Verifying Models

After downloading TrackNetV2 weights, verify the file:

```bash
# Check file exists and size
ls -lh models/tracknet_v2.pth

# Expected size: ~50-100 MB for TrackNetV2
```

## Training Your Own Models

### TrackNetV2 for Padel

If you want to train TrackNetV2 specifically for your padel videos:

1. **Collect Data**: Record padel matches from fixed camera angle
2. **Annotate**: Label ball positions in frames (requires 8-frame sequences)
3. **Prepare Dataset**: Follow padel_analytics dataset format
4. **Train**: Use padel_analytics training scripts
5. **Export**: Save best checkpoint to this directory

See padel_analytics repository for detailed training instructions.

### Fine-tuning YOLOv8 (Optional)

If default YOLOv8 person detection isn't accurate enough:

1. Collect padel player images with bounding boxes
2. Fine-tune YOLOv8 on your dataset:
   ```python
   from ultralytics import YOLO
   model = YOLO('yolov8x.pt')
   model.train(data='padel_players.yaml', epochs=50)
   ```
3. Use fine-tuned weights in config

## Troubleshooting

**Issue: "Model file not found"**
- Ensure TrackNetV4 weights are in `models/` directory
- Check filename matches config (tracknetv4_typeA.pth or tracknetv4_typeB.pth)

**Issue: "YOLOv8 download fails"**
- Check internet connection
- Manually download from https://github.com/ultralytics/assets/releases
- Place in ultralytics cache directory

**Issue: "CUDA out of memory"**
- Reduce batch sizes in config/models.yaml
- Use smaller YOLOv8 model (yolov8m or yolov8s)
- Process video at lower resolution

## License Notes

- **TrackNetV4**: Check original repository for license terms
- **YOLOv8**: AGPL-3.0 (GPL-3.0 for commercial use requires license)

Ensure compliance with model licenses for your use case.

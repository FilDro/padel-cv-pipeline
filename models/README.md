# Model Weights

This directory contains the pre-trained model weights for the Padel CV Pipeline.

## Required Models

### 1. TrackNetV4 Ball Detection

TrackNetV4 is used for precise ball tracking in video frames.

**Download Options:**

**Option A: Official TrackNetV4 Pre-trained Weights**
1. Visit the official TrackNetV4 repository: https://github.com/TrackNetV4/TrackNetV4
2. Check `docs/RESULT.md` for download links to pre-trained weights
3. Download Type A or Type B model checkpoint
4. Place the file in this directory:
   - `models/tracknetv4_typeA.pth` (recommended)
   - or `models/tracknetv4_typeB.pth`

**Note:** TrackNetV4 is very new (ICASSP 2025). If weights are not yet publicly available, see alternatives below.

**Option B: Use TrackNetV2/V3 Weights (Temporary Alternative)**

If TrackNetV4 weights are not available yet, you can use earlier versions:

1. **TrackNetV3**: https://github.com/alenzenx/TrackNetV3
   - Works with badminton/tennis, may work for padel
   - Download pretrained weights from releases

2. **TrackNetV2**: Various implementations available
   - Search for pretrained tennis ball tracking weights
   - May require model architecture adjustments

**Note:** Our implementation is TrackNetV4-specific. Using V2/V3 weights would require modifying `src/padel_cv/detection/ball_detector.py` to match their architecture.

**Option C: Contact TrackNetV4 Authors**

TrackNetV4 is a 2024 research project (ICASSP 2025):
- Paper: https://arxiv.org/abs/2409.14543
- Project page: https://tracknetv4.github.io/
- Try opening a GitHub issue requesting pretrained weights
- Or contact authors directly through the paper

**Option D: Train from Scratch**
1. Prepare a dataset of padel videos with ball annotations
2. Follow TrackNetV4 training instructions from the official repo
3. Save trained weights to `models/tracknetv4_typeA.pth`

**Option E: Request Dataset Access and Train**
1. Request access to the TrackNetV4 dataset via their OneDrive form
2. Train the model using the provided training scripts
3. This gives you the most accurate model for your specific use case

**Model Details:**
- Architecture: 24-layer CNN with motion attention
- Input: 3 consecutive frames (9 channels, 288×512)
- Output: Heatmap predictions (3 channels, 288×512)
- Type A: Motion attention applied to frames 1 and 2
- Type B: Averaged attention applied to middle frame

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
├── README.md              (this file)
├── tracknetv4_typeA.pth   (download manually)
└── tracknetv4_typeB.pth   (optional alternative)
```

YOLOv8 weights will be cached in `~/.cache/torch/hub/checkpoints/` by the ultralytics library.

## Verifying Models

After downloading TrackNetV4 weights, verify the file:

```bash
# Check file exists and size
ls -lh models/tracknetv4_typeA.pth

# Expected size: ~10-50 MB depending on architecture
```

## Training Your Own Models

### TrackNetV4 for Padel

If you want to train TrackNetV4 specifically for padel videos:

1. **Collect Data**: Record padel matches from fixed camera angle
2. **Annotate**: Label ball positions in frames (requires 3-frame sequences)
3. **Prepare Dataset**: Follow TrackNetV4 dataset format
4. **Train**: Use TrackNetV4 training script
5. **Export**: Save best checkpoint to this directory

See TrackNetV4 repository for detailed training instructions.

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

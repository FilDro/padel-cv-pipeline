#!/usr/bin/env python3
"""
Setup helper script for Padel CV Pipeline.

Checks installation requirements and guides through setup process.
"""

import sys
import subprocess
from pathlib import Path


def check_python_version():
    """Check Python version."""
    print("Checking Python version...")
    version = sys.version_info
    if version.major == 3 and version.minor >= 8:
        print(f"  ✓ Python {version.major}.{version.minor}.{version.micro}")
        return True
    else:
        print(f"  ✗ Python {version.major}.{version.minor}.{version.micro} (need 3.8+)")
        return False


def check_conda():
    """Check if conda is available."""
    print("\nChecking conda installation...")
    try:
        result = subprocess.run(
            ["conda", "--version"],
            capture_output=True,
            text=True,
            check=True
        )
        print(f"  ✓ {result.stdout.strip()}")
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("  ✗ Conda not found (optional, can use pip)")
        return False


def check_cuda():
    """Check if CUDA is available."""
    print("\nChecking CUDA availability...")
    try:
        import torch
        if torch.cuda.is_available():
            print(f"  ✓ CUDA available")
            print(f"    GPU: {torch.cuda.get_device_name(0)}")
            print(f"    CUDA version: {torch.version.cuda}")
            return True
        else:
            print("  ℹ CUDA not available (will use CPU)")
            return False
    except ImportError:
        print("  ℹ PyTorch not installed yet")
        return None


def check_model_weights():
    """Check if model weights exist."""
    print("\nChecking model weights...")

    models_dir = Path("models")
    tracknet_a = models_dir / "tracknetv4_typeA.pth"
    tracknet_b = models_dir / "tracknetv4_typeB.pth"

    found = []
    missing = []

    if tracknet_a.exists():
        size_mb = tracknet_a.stat().st_size / (1024 * 1024)
        print(f"  ✓ TrackNetV4 Type A found ({size_mb:.1f} MB)")
        found.append("TypeA")
    else:
        print("  ✗ TrackNetV4 Type A missing")
        missing.append("TypeA")

    if tracknet_b.exists():
        size_mb = tracknet_b.stat().st_size / (1024 * 1024)
        print(f"  ✓ TrackNetV4 Type B found ({size_mb:.1f} MB)")
        found.append("TypeB")
    else:
        print("  ℹ TrackNetV4 Type B missing (optional)")

    print("\n  Note: YOLOv8 weights download automatically on first use")

    return len(missing) == 0, missing


def print_download_instructions():
    """Print instructions for downloading model weights."""
    print("\n" + "=" * 70)
    print("TRACKNETV4 MODEL WEIGHTS NEEDED")
    print("=" * 70)
    print("\nOption 1: Download from TrackNetV4 repository")
    print("  1. Visit: https://github.com/alenzenx/TrackNetV4")
    print("  2. Look for pretrained weights or releases")
    print("  3. Download tracknetv4_typeA.pth")
    print("  4. Place in: models/tracknetv4_typeA.pth")
    print("\nOption 2: Train your own model")
    print("  1. Follow TrackNetV4 training instructions")
    print("  2. Use padel-specific ball dataset if available")
    print("  3. Save weights as: models/tracknetv4_typeA.pth")
    print("\nOption 3: Use pretrained tennis model (may work)")
    print("  - TrackNetV4 trained on tennis may work for padel")
    print("  - Ball characteristics are similar")
    print("=" * 70)


def check_directories():
    """Check if required directories exist."""
    print("\nChecking directory structure...")

    required_dirs = [
        "data/input",
        "data/output",
        "data/cache",
        "models",
        "config"
    ]

    all_exist = True
    for dir_path in required_dirs:
        path = Path(dir_path)
        if path.exists():
            print(f"  ✓ {dir_path}")
        else:
            print(f"  ✗ {dir_path} missing")
            all_exist = False

    return all_exist


def check_config():
    """Check if configuration files exist."""
    print("\nChecking configuration files...")

    config_files = [
        "config/pipeline.yaml",
        "config/models.yaml"
    ]

    all_exist = True
    for config_file in config_files:
        path = Path(config_file)
        if path.exists():
            print(f"  ✓ {config_file}")
        else:
            print(f"  ✗ {config_file} missing")
            all_exist = False

    return all_exist


def main():
    """Run setup checks."""
    print("=" * 70)
    print("PADEL CV PIPELINE - SETUP CHECK")
    print("=" * 70)

    # Check Python
    python_ok = check_python_version()

    # Check conda
    conda_available = check_conda()

    # Check directories
    dirs_ok = check_directories()

    # Check config
    config_ok = check_config()

    # Check CUDA (if PyTorch installed)
    cuda_status = check_cuda()

    # Check model weights
    weights_ok, missing = check_model_weights()

    # Summary
    print("\n" + "=" * 70)
    print("SETUP SUMMARY")
    print("=" * 70)

    if not python_ok:
        print("❌ Python version too old. Need Python 3.8+")
        return 1

    if not dirs_ok:
        print("❌ Directory structure incomplete")
        return 1

    if not config_ok:
        print("❌ Configuration files missing")
        return 1

    if not weights_ok:
        print("❌ TrackNetV4 model weights missing")
        print_download_instructions()
        print("\nNext steps:")
        print("  1. Download TrackNetV4 weights (see instructions above)")
        print("  2. Run this script again to verify")
        return 1

    # All checks passed
    print("✅ All setup checks passed!")
    print("\nYou're ready to process videos!")
    print("\nQuick start:")
    print("  1. Place your video in: data/input/match.mp4")
    print("  2. Run: python scripts/process_video.py --config config/pipeline.yaml")
    print("\nOr for testing (first 100 frames):")
    print("  python scripts/process_video.py --input data/input/match.mp4 --max-frames 100")
    print("\nFor help:")
    print("  python scripts/process_video.py --help")

    return 0


if __name__ == "__main__":
    sys.exit(main())

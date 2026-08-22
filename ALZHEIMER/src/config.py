"""
Central configuration for the Alzheimer MRI Analysis module.

All paths, model parameters, and pipeline settings are defined here.
Values are derived from the verified MONAI bundle metadata.json and inference.json.
"""

import os
from pathlib import Path

# ============================================================
# Project paths
# ============================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "OASIS_UNEST_DATA"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
WEIGHTS_DIR = PROJECT_ROOT / "weights"
CACHE_DIR = PROJECT_ROOT / ".cache"

# ============================================================
# Model configuration — verified from MONAI bundle
# ============================================================
BUNDLE_DIR = WEIGHTS_DIR / "wholeBrainSeg_Large_UNEST_segmentation"
MODEL_PATH = BUNDLE_DIR / "models" / "model.pt"
MODEL_NAME = "wholeBrainSeg_Large_UNEST_segmentation"
MODEL_VERSION = "0.2.7"

# Architecture parameters (from inference.json)
MODEL_PARAMS = {
    "in_channels": 1,
    "out_channels": 133,
    "patch_size": 4,
    "depths": [2, 2, 8],
    "embed_dim": [128, 256, 512],
    "num_heads": [4, 8, 16],
}

# Sliding window inference (from inference.json)
SLIDING_WINDOW = {
    "roi_size": [96, 96, 96],
    "sw_batch_size": 4,         # Will auto-reduce if GPU OOM
    "overlap": 0.7,
}

# Preprocessing (from inference.json)
# NormalizeIntensityd(nonzero=True, channel_wise=True)
PREPROCESSING = {
    "normalize_nonzero": True,
    "normalize_channel_wise": True,
    "value_range": [0.0, 1.0],
}

# ============================================================
# MNI305 registration
# ============================================================
MNI305_TEMPLATE_DIR = CACHE_DIR / "templates"
MNI305_TEMPLATE_PATH = MNI305_TEMPLATE_DIR / "mni305_t1w_1mm.nii.gz"

# Registration parameters
REGISTRATION = {
    "type": "Affine",         # As per UNesT documentation
    "metric": "MI",           # Mutual information
    "interpolation": "linear",
    "label_interpolation": "genericLabel",  # For segmentation masks
}

# ============================================================
# Longitudinal registration
# ============================================================
LONGITUDINAL_REGISTRATION = {
    "stages": ["Rigid", "Affine"],
    "metric": "MI",
    "interpolation": "linear",
    "label_interpolation": "nearestNeighbor",
}

# ============================================================
# GPU / performance
# ============================================================
GPU_MEMORY_LIMIT_MB = 4096  # Quadro T2000
SW_BATCH_FALLBACK = [4, 2, 1]  # Try these sw_batch_size values in order

# ============================================================
# Supported file extensions
# ============================================================
SUPPORTED_EXTENSIONS = {
    ".nii",
    ".nii.gz",
    ".nifti.hdr",  # Analyze format (paired with .nifti.img)
    ".hdr",        # Standard Analyze
    ".img",        # Standard Analyze
}

# ============================================================
# Output settings
# ============================================================
SEGMENTATION_FILENAME = "segmentation.nii.gz"
SEGMENTATION_META_FILENAME = "segmentation_metadata.json"
PATIENT_HISTORY_FILENAME = "patient_history.json"
PROGRESSION_FILENAME = "progression.json"
VISUALIZATION_FILENAME = "visualization.png"


def ensure_dirs():
    """Create required output/cache directories."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    MNI305_TEMPLATE_DIR.mkdir(parents=True, exist_ok=True)

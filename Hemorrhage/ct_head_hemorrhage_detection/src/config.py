"""Central configuration for CT Head Hemorrhage Detection."""

from __future__ import annotations

import os
from pathlib import Path
import torch

# Base directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT

# Dataset path discovery: check both possible standard locations
_candidates = [
    Path(r"D:\Assignments\visoin_Elmolok\Hemorrhage\CT_ICH_DATA\CT_ICH_SELECTED"),
    Path(r"D:\Assignments\visoin_Elmolok\Hemorrhage\CT_ICH_SELECTED"),
    PROJECT_ROOT.parent / "CT_ICH_SELECTED",
    PROJECT_ROOT.parent / "CT_ICH_DATA" / "CT_ICH_SELECTED",
]
DATASET_DIR = _candidates[0]
for candidate in _candidates:
    if candidate.exists() and any(candidate.glob("Patient_*")):
        DATASET_DIR = candidate
        break

# Model specifications (verified from ianpan/ct-head-hemorrhage-detection)
MODEL_REPO = "ianpan/ct-head-hemorrhage-detection"
BACKBONE_NAME = "maxvit_tiny_tf_512.in1k"
IMAGE_SIZE = 512
NUM_ADJACENT_SLICES = 3
NUM_WINDOWS_PER_SLICE = 3
NUM_CHANNELS = 9  # 3 slices x 3 windows
NUM_CLASSES = 6
NUM_SEGMENTATION_FOLDS = 5

# Canonical CT Window definitions in Hounsfield Units (HU)
WINDOWS = {
    "brain": {"center": 40.0, "width": 80.0, "min_hu": 0.0, "max_hu": 80.0},
    "subdural": {"center": 80.0, "width": 200.0, "min_hu": -20.0, "max_hu": 180.0},
    "bone": {"center": 600.0, "width": 2800.0, "min_hu": -800.0, "max_hu": 2000.0},
}

# Normalization bounds for model input
NORMALIZATION = {
    "input_min": 0.0,
    "input_max": 1.0,
    "output_min": -1.0,
    "output_max": 1.0,
}

# Blend coefficients for multi-slice contextual predictions
SLICE_BLEND_ALPHAS = [0.75, 0.75, 0.75, 0.75, 0.75, 1.0]
SERIES_BLEND_ALPHAS = [0.5, 0.25, 0.5, 1.0, 0.5, 0.5]
MAX_SEQUENCE_LENGTH = 64

# Inference settings
DEFAULT_THRESHOLD = 0.50
DEFAULT_BATCH_SIZE = 4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

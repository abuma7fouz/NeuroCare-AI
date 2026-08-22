"""CT rendering, ground truth mask overlay, and predicted localization heatmap blending."""

from __future__ import annotations

import logging
from typing import Optional, Tuple, Union

import matplotlib.cm as cm
import numpy as np
from PIL import Image

from src.config import IMAGE_SIZE
from src.data.preprocessing import resize_image

logger = logging.getLogger(__name__)


def render_grayscale_to_rgb(img_2d: np.ndarray) -> np.ndarray:
    """Convert a 2D uint8 grayscale image to a 3-channel RGB uint8 array."""
    arr = np.asarray(img_2d)
    if arr.ndim == 3 and arr.shape[2] == 3:
        return arr.astype(np.uint8)
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]

    # Normalize to uint8 0..255 if needed
    if arr.dtype != np.uint8:
        if arr.max() <= 1.0:
            arr = (np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
        else:
            arr = np.clip(arr, 0, 255).astype(np.uint8)

    return np.stack([arr, arr, arr], axis=-1)


def create_ground_truth_overlay(
    base_ct_img: np.ndarray,
    mask: Optional[np.ndarray],
    alpha: float = 0.45,
    overlay_color: tuple[int, int, int] = (255, 30, 30),  # Bright Red
) -> np.ndarray:
    """Blend ground-truth segmentation mask onto the CT image."""
    rgb_ct = render_grayscale_to_rgb(base_ct_img)

    if mask is None:
        return rgb_ct

    mask_resized = resize_image(mask, target_size=rgb_ct.shape[0])
    # Binary mask condition (> 0)
    binary_mask = mask_resized > 10

    if not binary_mask.any():
        return rgb_ct

    overlay = rgb_ct.copy()
    overlay[binary_mask] = (
        (1.0 - alpha) * rgb_ct[binary_mask] + alpha * np.array(overlay_color, dtype=np.float32)
    ).astype(np.uint8)

    return overlay


def create_model_heatmap_overlay(
    base_ct_img: np.ndarray,
    heatmap: Optional[np.ndarray],
    alpha: float = 0.50,
    colormap_name: str = "inferno",
    threshold: float = 0.15,
) -> np.ndarray:
    """Blend model-predicted localization heatmap onto the CT image."""
    rgb_ct = render_grayscale_to_rgb(base_ct_img)

    if heatmap is None:
        return rgb_ct

    # If multi-class heatmap (e.g. shape (6, H, W)), use the 'any' class (index 5) or max across subtypes
    if heatmap.ndim == 3:
        if heatmap.shape[0] == 6:
            hm = heatmap[5]  # 'any' class heatmap
        else:
            hm = np.max(heatmap, axis=0)
    else:
        hm = heatmap

    # Resize heatmap to match image
    if hm.shape != rgb_ct.shape[:2]:
        pil_hm = Image.fromarray((hm * 255.0).astype(np.uint8))
        pil_hm = pil_hm.resize((rgb_ct.shape[1], rgb_ct.shape[0]), Image.Resampling.BILINEAR)
        hm = np.array(pil_hm, dtype=np.float32) / 255.0

    # Apply colormap
    cmap = getattr(cm, colormap_name, cm.inferno)
    colored_hm = (cmap(np.clip(hm, 0.0, 1.0))[:, :, :3] * 255.0).astype(np.uint8)

    # Apply overlay where heatmap exceeds threshold
    active_mask = hm > threshold
    if not active_mask.any():
        return rgb_ct

    overlay = rgb_ct.copy()
    overlay[active_mask] = (
        (1.0 - alpha) * rgb_ct[active_mask] + alpha * colored_hm[active_mask]
    ).astype(np.uint8)

    return overlay


def create_side_by_side_comparison(
    brain_ct: np.ndarray,
    bone_ct: np.ndarray,
    gt_mask: Optional[np.ndarray],
    predicted_heatmap: Optional[np.ndarray],
) -> dict[str, np.ndarray]:
    """Generate all visualization panels for display."""
    rgb_brain = render_grayscale_to_rgb(brain_ct)
    rgb_bone = render_grayscale_to_rgb(bone_ct)
    gt_overlay = create_ground_truth_overlay(brain_ct, gt_mask)
    pred_overlay = create_model_heatmap_overlay(brain_ct, predicted_heatmap)

    return {
        "brain_ct": rgb_brain,
        "bone_ct": rgb_bone,
        "gt_overlay": gt_overlay,
        "pred_overlay": pred_overlay,
    }

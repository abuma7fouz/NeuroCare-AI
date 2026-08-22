"""Model-specific preprocessing pipeline separating loading, windowing, resizing, normalization, and slab construction."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Union

import numpy as np
from PIL import Image
import torch

from src.config import IMAGE_SIZE

logger = logging.getLogger(__name__)


def load_raw_image(image_path: Union[str, Path]) -> np.ndarray:
    """A. Raw dataset image loading.

    Loads an image file (JPEG/PNG) and converts it to a 2D uint8 NumPy array.
    """
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image not found at {path}")

    with Image.open(path) as img:
        arr = np.array(img)

    # If RGB or RGBA, convert to single channel grayscale
    if arr.ndim == 3:
        if arr.shape[2] in (3, 4):
            arr = np.array(Image.fromarray(arr).convert("L"))
        else:
            arr = arr[:, :, 0]

    return arr.astype(np.uint8)


def resize_image(image: np.ndarray, target_size: int = IMAGE_SIZE) -> np.ndarray:
    """C. Resizing.

    Resizes a 2D image array to (target_size, target_size).
    """
    if image.shape == (target_size, target_size):
        return image

    pil_img = Image.fromarray(image)
    resized = pil_img.resize((target_size, target_size), Image.Resampling.BILINEAR)
    return np.array(resized)


def reconstruct_hu(brain_norm: np.ndarray, bone_norm: np.ndarray) -> np.ndarray:
    """Reconstruct continuous Hounsfield Unit (HU) estimation from 8-bit Brain and Bone images.

    Brain window: [0, 80] HU.
    Bone window: [-800, 2000] HU.
    """
    # 1. Base HU from full-range bone window: HU = bone_norm * 2800.0 - 800.0
    hu_bone = bone_norm * 2800.0 - 800.0
    # 2. Precision HU from high-contrast brain window: HU = brain_norm * 80.0
    hu_brain = brain_norm * 80.0

    # Combine: where brain window is not saturated (0.02 to 0.98), trust brain HU
    mask_mid = (brain_norm > 0.02) & (brain_norm < 0.98)
    hu = np.where(mask_mid, hu_brain, hu_bone)
    # Outside brain window bounds:
    hu = np.where(brain_norm <= 0.02, np.minimum(hu_bone, 0.0), hu)
    hu = np.where(brain_norm >= 0.98, np.maximum(hu_bone, 80.0), hu)
    return hu


def create_hu_windows(
    brain_image: np.ndarray,
    bone_image: np.ndarray,
    target_size: int = IMAGE_SIZE,
) -> np.ndarray:
    """B, C, D. CT/Window processing, resizing, and normalization to [0, 1].

    Constructs the 3 canonical window channels required by the pretrained model:
    - Channel 0: Brain Window (0-80 HU interval)
    - Channel 1: Subdural Window (-20 to 180 HU interval)
    - Channel 2: Bone Window (-800 to 2000 HU interval)

    Returns:
        np.ndarray of shape (3, target_size, target_size) with float32 values in [0.0, 1.0].
    """
    brain_resized = resize_image(brain_image, target_size=target_size)
    bone_resized = resize_image(bone_image, target_size=target_size)

    # Normalize raw uint8 [0, 255] to [0.0, 1.0]
    brain_norm = brain_resized.astype(np.float32) / 255.0
    bone_norm = bone_resized.astype(np.float32) / 255.0

    # Reconstruct continuous HU representation
    hu = reconstruct_hu(brain_norm, bone_norm)

    # Apply exact CT windows matching pretrained model specifications
    # 1. Brain window: center 40, width 80 -> [0, 80] HU
    w_brain = np.clip((hu - 0.0) / 80.0, 0.0, 1.0)
    # 2. Subdural window: center 80, width 200 -> [-20, 180] HU
    w_subdural = np.clip((hu - (-20.0)) / 200.0, 0.0, 1.0)
    # 3. Bone window: center 600, width 2800 -> [-800, 2000] HU
    w_bone = np.clip((hu - (-800.0)) / 2800.0, 0.0, 1.0)

    return np.stack([w_brain, w_subdural, w_bone], axis=0).astype(np.float32)


def build_slice_slab(
    prev_windowed: Optional[np.ndarray],
    curr_windowed: np.ndarray,
    next_windowed: Optional[np.ndarray],
    target_size: int = IMAGE_SIZE,
) -> np.ndarray:
    """E. Channel construction in slice-major order.

    Combines 3 adjacent windowed slices [previous, current, next] into a 9-channel slab:
    [prev_brain, prev_subdural, prev_bone, curr_brain, curr_subdural, curr_bone, next_brain, next_subdural, next_bone]

    Boundary handling:
    - If prev_windowed is None (first slice), a zero-valued (3, 512, 512) tensor is used.
    - If next_windowed is None (last slice), a zero-valued (3, 512, 512) tensor is used.

    Returns:
        np.ndarray of shape (9, target_size, target_size) with float32 values in [0.0, 1.0].
    """
    zero_slice = np.zeros((3, target_size, target_size), dtype=np.float32)
    p = prev_windowed if prev_windowed is not None else zero_slice
    c = curr_windowed
    n = next_windowed if next_windowed is not None else zero_slice

    slab = np.concatenate([p, c, n], axis=0).astype(np.float32)
    if slab.shape != (9, target_size, target_size):
        raise ValueError(f"Constructed slab shape {slab.shape} != (9, {target_size}, {target_size})")

    return slab


def preprocess_single_slice(
    brain_path: Union[str, Path],
    bone_path: Union[str, Path],
    prev_brain_path: Optional[Union[str, Path]] = None,
    prev_bone_path: Optional[Union[str, Path]] = None,
    next_brain_path: Optional[Union[str, Path]] = None,
    next_bone_path: Optional[Union[str, Path]] = None,
    target_size: int = IMAGE_SIZE,
) -> np.ndarray:
    """Complete preprocessing for a single slice with optional adjacent slice paths.

    Returns:
        np.ndarray: (9, target_size, target_size) slab in [0, 1].
    """
    curr_brain = load_raw_image(brain_path)
    curr_bone = load_raw_image(bone_path)
    curr_win = create_hu_windows(curr_brain, curr_bone, target_size=target_size)

    prev_win = None
    if prev_brain_path is not None and prev_bone_path is not None:
        prev_b = load_raw_image(prev_brain_path)
        prev_bn = load_raw_image(prev_bone_path)
        prev_win = create_hu_windows(prev_b, prev_bn, target_size=target_size)

    next_win = None
    if next_brain_path is not None and next_bone_path is not None:
        next_b = load_raw_image(next_brain_path)
        next_bn = load_raw_image(next_bone_path)
        next_win = create_hu_windows(next_b, next_bn, target_size=target_size)

    return build_slice_slab(prev_win, curr_win, next_win, target_size=target_size)


def preprocess_patient_series(
    slice_image_pairs: list[tuple[np.ndarray, np.ndarray]],
    target_size: int = IMAGE_SIZE,
) -> np.ndarray:
    """Preprocess all slices for a patient into a full series of 9-channel slabs.

    Args:
        slice_image_pairs: List of (brain_image_2d, bone_image_2d) tuples sorted by slice number.

    Returns:
        np.ndarray of shape (N, 9, target_size, target_size) with float32 values in [0.0, 1.0].
    """
    num_slices = len(slice_image_pairs)
    if num_slices == 0:
        raise ValueError("Cannot preprocess empty series.")

    # 1. Window all slices
    windowed_slices = [
        create_hu_windows(brain, bone, target_size=target_size)
        for brain, bone in slice_image_pairs
    ]

    # 2. Build 9-channel slabs with boundary handling
    slabs: list[np.ndarray] = []
    for i in range(num_slices):
        prev_win = windowed_slices[i - 1] if i > 0 else None
        curr_win = windowed_slices[i]
        next_win = windowed_slices[i + 1] if i < num_slices - 1 else None

        slab = build_slice_slab(prev_win, curr_win, next_win, target_size=target_size)
        slabs.append(slab)

    return np.stack(slabs, axis=0).astype(np.float32)

"""Tests for image preprocessing, CT windowing, resizing, and slab construction."""

import numpy as np
import pytest

from src.config import IMAGE_SIZE
from src.data.preprocessing import (
    build_slice_slab,
    create_hu_windows,
    load_raw_image,
    preprocess_patient_series,
    resize_image,
)


def test_resize_image():
    """Verify 2D image resizing to 512x512."""
    dummy = np.random.randint(0, 255, (650, 650), dtype=np.uint8)
    resized = resize_image(dummy, target_size=IMAGE_SIZE)
    assert resized.shape == (512, 512)
    assert resized.dtype == np.uint8


def test_create_hu_windows():
    """Verify 3-channel windowing and [0, 1] normalization."""
    brain = np.random.randint(0, 255, (650, 650), dtype=np.uint8)
    bone = np.random.randint(0, 255, (650, 650), dtype=np.uint8)
    windowed = create_hu_windows(brain, bone, target_size=512)

    assert windowed.shape == (3, 512, 512)
    assert windowed.dtype == np.float32
    assert float(windowed.min()) >= 0.0
    assert float(windowed.max()) <= 1.0


def test_build_slice_slab_boundary():
    """Verify 9-channel slab construction and boundary zero-padding."""
    curr_win = np.ones((3, 512, 512), dtype=np.float32)
    next_win = np.ones((3, 512, 512), dtype=np.float32) * 0.5

    # Boundary: slice 1 (no previous)
    slab_first = build_slice_slab(prev_windowed=None, curr_windowed=curr_win, next_windowed=next_win)
    assert slab_first.shape == (9, 512, 512)
    assert np.all(slab_first[0:3] == 0.0)  # Previous is zero-padded
    assert np.all(slab_first[3:6] == 1.0)  # Current is 1.0
    assert np.all(slab_first[6:9] == 0.5)  # Next is 0.5

    # Boundary: last slice (no next)
    slab_last = build_slice_slab(prev_windowed=curr_win, curr_windowed=curr_win, next_windowed=None)
    assert slab_last.shape == (9, 512, 512)
    assert np.all(slab_last[6:9] == 0.0)  # Next is zero-padded


def test_preprocess_patient_series():
    """Verify full series preprocessing into (N, 9, 512, 512)."""
    pairs = [
        (np.random.randint(0, 255, (512, 512), dtype=np.uint8),
         np.random.randint(0, 255, (512, 512), dtype=np.uint8))
        for _ in range(5)
    ]
    slabs = preprocess_patient_series(pairs, target_size=512)
    assert slabs.shape == (5, 9, 512, 512)
    assert slabs.dtype == np.float32
    assert float(slabs.min()) >= 0.0
    assert float(slabs.max()) <= 1.0

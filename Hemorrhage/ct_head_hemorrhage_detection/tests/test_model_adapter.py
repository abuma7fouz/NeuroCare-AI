"""Tests for PyTorch model adapter loading, input/output shapes, and label order."""

import numpy as np
import pytest
import torch

from src.config import DEVICE, MODEL_DIR, NUM_CLASSES
from src.model.labels import CLASS_NAMES
from src.model.model_loader import load_model


@pytest.fixture(scope="module")
def model_adapter():
    """Load model once for tests."""
    return load_model(model_dir=MODEL_DIR, device=DEVICE)


def test_model_loaded(model_adapter):
    """Verify model adapter sub-modules are initialized."""
    assert model_adapter.backbone is not None
    assert model_adapter.sequence_model is not None
    assert len(model_adapter.segmentation_decoders) == 5
    assert len(model_adapter.segmentation_heads) == 5


def test_single_slice_inference_shape(model_adapter):
    """Verify single slice output shapes and keys."""
    dummy_slab = np.random.uniform(0.0, 1.0, (9, 512, 512)).astype(np.float32)
    output = model_adapter.predict_slice(dummy_slab, return_segmentation=True)

    assert "slice_classification" in output
    assert "slice_logits" in output
    assert "pooled_features" in output
    assert "segmentation" in output

    probs = output["slice_classification"]
    assert probs.shape == (NUM_CLASSES,)
    assert np.all(probs >= 0.0) and np.all(probs <= 1.0)

    logits = output["slice_logits"]
    assert logits.shape == (NUM_CLASSES,)

    pooled = output["pooled_features"]
    assert pooled.shape == (512,)

    seg = output["segmentation"]
    assert seg.shape == (NUM_CLASSES, 512, 512)
    assert np.all(seg >= 0.0) and np.all(seg <= 1.0)


def test_series_inference_shape(model_adapter):
    """Verify patient series output shapes and keys."""
    num_slices = 4
    dummy_slabs = np.random.uniform(0.0, 1.0, (num_slices, 9, 512, 512)).astype(np.float32)
    output = model_adapter.predict_series(dummy_slabs, batch_size=2, return_segmentation=True)

    assert output["slice_classification"].shape == (num_slices, NUM_CLASSES)
    assert output["series_classification"].shape == (NUM_CLASSES,)
    assert output["pooled_features"].shape == (num_slices, 512)
    assert output["segmentation"].shape == (num_slices, NUM_CLASSES, 512, 512)
    assert output["sequence_attention"].shape == (num_slices, NUM_CLASSES)
    assert output["class_names"] == CLASS_NAMES

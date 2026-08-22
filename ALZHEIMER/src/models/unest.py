"""
UNesT model loading and inference.

Model: wholeBrainSeg_Large_UNEST_segmentation
Architecture: UNesT (U-shape Nested Transformer)
Source: MONAI Model Zoo / MASILab Vanderbilt University

Verified parameters from inference.json:
- in_channels=1, out_channels=133
- patch_size=4, depths=[2,2,8]
- embed_dim=[128,256,512], num_heads=[4,8,16]
- SlidingWindowInferer(roi_size=[96,96,96], sw_batch_size=4, overlap=0.7)
- Preprocessing: NormalizeIntensity(nonzero=True, channel_wise=True)
- Postprocessing: Softmax → ArgMax
"""

import gc
import json
import logging
import sys
import time
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch

from src.config import (
    BUNDLE_DIR,
    MODEL_PARAMS,
    MODEL_PATH,
    SLIDING_WINDOW,
    SW_BATCH_FALLBACK,
)

logger = logging.getLogger(__name__)

# Global model cache — never load multiple copies
_cached_model = None
_cached_device = None


def _add_bundle_to_path():
    """Add bundle scripts directory to Python path for model import."""
    bundle_str = str(BUNDLE_DIR)
    if bundle_str not in sys.path:
        sys.path.insert(0, bundle_str)
        logger.info(f"Added bundle to PYTHONPATH: {bundle_str}")


def load_model(device: Optional[str] = None) -> Tuple[torch.nn.Module, torch.device]:
    """
    Load the UNesT model from the MONAI bundle checkpoint.

    Uses caching to prevent loading multiple copies.

    Args:
        device: 'cuda', 'cpu', or None (auto-detect).

    Returns:
        (model, device) tuple with model in eval mode.
    """
    global _cached_model, _cached_device

    # Determine device
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(device)

    # Return cached if available on same device
    if _cached_model is not None and _cached_device == dev:
        logger.info("Using cached UNesT model")
        return _cached_model, _cached_device

    # Verify model file exists
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"UNesT model weights not found at: {MODEL_PATH}\n"
            f"Download with: python -m monai.bundle download "
            f"--name wholeBrainSeg_Large_UNEST_segmentation --bundle_dir ./weights"
        )

    # Add bundle scripts to path for architecture import
    _add_bundle_to_path()

    logger.info(f"Loading UNesT model from: {MODEL_PATH}")
    logger.info(f"Device: {dev}")

    # Import the architecture from the bundle
    try:
        from scripts.networks.unest_base_patch_4 import UNesT
    except ImportError as e:
        raise ImportError(
            f"Failed to import UNesT architecture from bundle: {e}\n"
            f"Ensure bundle is at: {BUNDLE_DIR}"
        )

    # Instantiate with verified parameters
    model = UNesT(**MODEL_PARAMS)

    # Load checkpoint
    checkpoint = torch.load(str(MODEL_PATH), map_location=dev, weights_only=False)

    # Handle different checkpoint formats
    if isinstance(checkpoint, dict):
        if "model" in checkpoint:
            state_dict = checkpoint["model"]
        elif "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        elif "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        else:
            state_dict = checkpoint
    else:
        state_dict = checkpoint

    # Clean state_dict keys (remove 'module.' prefix if present)
    cleaned = {}
    for k, v in state_dict.items():
        new_key = k.replace("module.", "") if k.startswith("module.") else k
        cleaned[new_key] = v

    model.load_state_dict(cleaned, strict=True)
    model = model.to(dev)
    model.eval()

    # Cache
    _cached_model = model
    _cached_device = dev

    param_count = sum(p.numel() for p in model.parameters())
    logger.info(
        f"UNesT model loaded: {param_count / 1e6:.1f}M parameters, device={dev}"
    )

    return model, dev


def run_inference(
    image_data: np.ndarray,
    image_affine: np.ndarray,
    device: Optional[str] = None,
    output_path: Optional[str | Path] = None,
) -> Tuple[np.ndarray, dict]:
    """
    Run UNesT whole-brain segmentation on a preprocessed MRI volume.

    IMPORTANT: Input should be registered to MNI305 space BEFORE calling this.

    Args:
        image_data: 3D numpy array (MNI305 space).
        image_affine: 4x4 affine matrix.
        device: 'cuda', 'cpu', or None.
        output_path: Optional path to save segmentation.nii.gz.

    Returns:
        (segmentation_mask, metadata) where segmentation_mask is
        integer array with label IDs 0-132.
    """
    import nibabel as nib
    from monai.inferers import SlidingWindowInferer
    from monai.transforms import NormalizeIntensity

    start_time = time.time()

    # Load model
    model, dev = load_model(device)

    # Prepare input: ensure 3D
    data = image_data.copy().astype(np.float32)
    while data.ndim > 3 and data.shape[-1] == 1:
        data = data.squeeze(axis=-1)

    # Apply verified preprocessing: NormalizeIntensity(nonzero=True, channel_wise=True)
    normalizer = NormalizeIntensity(nonzero=True, channel_wise=True)
    tensor = torch.from_numpy(data).unsqueeze(0).unsqueeze(0)  # [1, 1, D, H, W]
    tensor = normalizer(tensor[0])[None]  # Normalize then re-add batch dim
    tensor = tensor.to(dev)

    # Run sliding window inference with adaptive batch size
    roi_size = SLIDING_WINDOW["roi_size"]
    overlap = SLIDING_WINDOW["overlap"]
    segmentation = None

    for sw_batch in SW_BATCH_FALLBACK:
        try:
            logger.info(
                f"Running UNesT inference: roi={roi_size}, "
                f"sw_batch={sw_batch}, overlap={overlap}"
            )

            inferer = SlidingWindowInferer(
                roi_size=roi_size,
                sw_batch_size=sw_batch,
                overlap=overlap,
                mode="gaussian",
            )

            with torch.inference_mode():
                output = inferer(tensor, model)  # [1, 133, D, H, W]

            # Postprocessing: softmax → argmax
            probs = torch.softmax(output, dim=1)
            segmentation = torch.argmax(probs, dim=1).squeeze(0)  # [D, H, W]
            segmentation = segmentation.cpu().numpy().astype(np.int16)

            # Cleanup GPU memory
            del output, probs, tensor
            if dev.type == "cuda":
                torch.cuda.empty_cache()
                gc.collect()

            break  # Success

        except torch.cuda.OutOfMemoryError:
            logger.warning(
                f"GPU OOM with sw_batch_size={sw_batch}, "
                f"trying smaller batch..."
            )
            if dev.type == "cuda":
                torch.cuda.empty_cache()
                gc.collect()

            if sw_batch == SW_BATCH_FALLBACK[-1]:
                # Last resort: try CPU
                logger.warning("All GPU batch sizes failed, falling back to CPU")
                del tensor
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
                    gc.collect()
                return run_inference(
                    image_data, image_affine, device="cpu", output_path=output_path
                )

    if segmentation is None:
        raise RuntimeError("UNesT inference failed — no segmentation produced")

    elapsed = time.time() - start_time

    # Build metadata
    unique_labels = np.unique(segmentation)
    metadata = {
        "model": "wholeBrainSeg_Large_UNEST_segmentation",
        "model_version": "0.2.7",
        "model_path": str(MODEL_PATH),
        "device": str(dev),
        "input_shape": list(data.shape),
        "output_shape": list(segmentation.shape),
        "roi_size": roi_size,
        "overlap": overlap,
        "inference_time_seconds": round(elapsed, 2),
        "num_labels_detected": int(len(unique_labels)),
        "labels_detected": unique_labels.tolist(),
    }

    # Save segmentation if path provided
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        seg_img = nib.Nifti1Image(segmentation, image_affine)
        nib.save(seg_img, str(output_path))
        logger.info(f"Segmentation saved: {output_path}")

    logger.info(
        f"UNesT inference complete: {elapsed:.1f}s, "
        f"{len(unique_labels)} labels detected"
    )

    return segmentation, metadata


def clear_model_cache():
    """Release cached model and GPU memory."""
    global _cached_model, _cached_device
    if _cached_model is not None:
        del _cached_model
        _cached_model = None
        _cached_device = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
        logger.info("UNesT model cache cleared")

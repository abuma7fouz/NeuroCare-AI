"""
NVAUTO model runner and ensemble functions.

Faithfully implements the DeepISLES Auto3DSeg inference pipeline:
- Sequential GPU model execution (1 model at a time on CUDA)
- Garbage collection & CUDA cache clearing to stay well under 4GB VRAM
- SlidingWindowInferer with Gaussian weighting
- Invertd to return to original spatial grid
- Per-model probability extraction & caching for rapid combinatorial ensemble search
"""
import os
import gc
import time
import numpy as np
import torch
import torch.nn.functional as F
from torch.cuda.amp import autocast
from monai import transforms
from monai.inferers import SlidingWindowInferer
from monai.data.utils import decollate_batch
import SimpleITK as sitk

from src.config import NVAUTO_MODELS, NVAUTO_TS_DIR, get_cache_dir
from src.preprocessing.nvauto import prepare_nvauto_input


def load_ts_model(model_idx: int, device: torch.device):
    """Load a specific TorchScript model (0 to 14) onto the specified device."""
    model_path = NVAUTO_MODELS[model_idx]
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"NVAUTO checkpoint not found: {model_path}")
    
    model = torch.jit.load(str(model_path), map_location=device)
    model.to(device)
    model.eval()
    return model


def get_gpu_info(device: torch.device = None):
    """Return dict with GPU device information."""
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    
    if device.type == "cuda" and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(device)
        return {
            "available": True,
            "device": str(device),
            "name": props.name,
            "total_vram_gb": round(props.total_memory / (1024**3), 2),
            "allocated_vram_mb": round(torch.cuda.memory_allocated(device) / (1024**2), 2),
            "reserved_vram_mb": round(torch.cuda.memory_reserved(device) / (1024**2), 2),
            "cuda_version": torch.version.cuda,
            "pytorch_version": torch.__version__,
        }
    else:
        return {
            "available": False,
            "device": "cpu",
            "name": "CPU",
            "total_vram_gb": 0.0,
            "allocated_vram_mb": 0.0,
            "reserved_vram_mb": 0.0,
            "cuda_version": None,
            "pytorch_version": torch.__version__,
        }


def run_single_model(
    adc_path: str,
    dwi_path: str,
    model_idx: int,
    device: torch.device = None,
    sw_batch_size: int = 1,
    roi_size: list = None,
    overlap: float = 0.625,
) -> dict:
    """
    Run inference with a SINGLE NVAUTO TorchScript model on GPU.
    
    Returns:
        dict containing:
            - 'prob': float32 numpy array of shape (2, X, Y, Z) in original voxel space
            - 'mask': uint8 numpy array of shape (X, Y, Z) (1 = lesion, 0 = background)
            - 'load_time': seconds to load model onto GPU
            - 'inference_time': seconds to run sliding window inference
            - 'postprocess_time': seconds to invert transform and argmax
            - 'total_time': total runtime in seconds
            - 'peak_vram_mb': peak GPU memory allocated in MB during inference
            - 'model_idx': index of model (0-14)
            - 'dwi_metadata': SimpleITK image spatial metadata (origin, spacing, direction)
    """
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    
    if roi_size is None:
        roi_size = [192, 192, 128]

    # Preprocessing
    t_start = time.time()
    val_ds, val_loader, val_transform = prepare_nvauto_input(adc_path, dwi_path)
    
    # Read reference DWI metadata for Sitk saving
    dwi_sitk = sitk.ReadImage(str(dwi_path))
    dwi_metadata = {
        "origin": dwi_sitk.GetOrigin(),
        "spacing": dwi_sitk.GetSpacing(),
        "direction": dwi_sitk.GetDirection(),
        "size": dwi_sitk.GetSize(),
    }

    # Reset peak VRAM tracking
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.empty_cache()

    # Load model
    t_load_start = time.time()
    model = load_ts_model(model_idx, device)
    load_time = time.time() - t_load_start

    # Configure inferer
    model_inferer = SlidingWindowInferer(
        roi_size=roi_size,
        overlap=overlap,
        mode='gaussian',
        cache_roi_weight_map=True,
        sw_batch_size=sw_batch_size,
    )

    t_infer_start = time.time()
    with torch.no_grad():
        for batch_data in val_loader:
            image = batch_data['image'].to(device)

            with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
                logits = model_inferer(inputs=image, network=model)

            probs = torch.softmax(logits.float(), dim=1)

            t_post_start = time.time()
            batch_data["pred"] = probs
            inverter = transforms.Invertd(
                keys="pred",
                transform=val_transform,
                orig_keys="image",
                meta_keys="pred_meta_dict",
                nearest_interp=False,
                to_tensor=True,
            )
            # Invert resampling back to original grid
            inverted_probs = [inverter(x)["pred"] for x in decollate_batch(batch_data)]
            inverted_probs = torch.stack(inverted_probs, dim=0)  # Shape: (1, 2, X, Y, Z)

    inference_time = t_post_start - t_infer_start
    postprocess_time = time.time() - t_post_start

    # Peak VRAM
    peak_vram_mb = 0.0
    if device.type == "cuda":
        peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024**2), 2)

    # Move to CPU numpy
    prob_np = inverted_probs[0].cpu().numpy().astype(np.float32)  # (2, X, Y, Z)
    mask_np = np.argmax(prob_np, axis=0).astype(np.uint8)          # (X, Y, Z)

    # Cleanup GPU memory immediately
    del model, logits, probs, inverted_probs, image, batch_data
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()

    total_time = time.time() - t_start

    return {
        "prob": prob_np,
        "mask": mask_np,
        "load_time": round(load_time, 3),
        "inference_time": round(inference_time, 3),
        "postprocess_time": round(postprocess_time, 3),
        "total_time": round(total_time, 3),
        "peak_vram_mb": peak_vram_mb,
        "model_idx": model_idx,
        "dwi_metadata": dwi_metadata,
    }


def ensemble_probabilities(prob_list: list) -> np.ndarray:
    """
    Average a list of (2, X, Y, Z) probability maps and return the final (X, Y, Z) binary mask.
    Matches official DeepISLES NVAUTO ensembling strategy.
    """
    avg_prob = np.mean(prob_list, axis=0)  # (2, X, Y, Z)
    ensemble_mask = np.argmax(avg_prob, axis=0).astype(np.uint8)
    return ensemble_mask


def save_mask_nifti(mask_array: np.ndarray, dwi_metadata: dict, output_path: str):
    """
    Save (X, Y, Z) binary mask as a NIfTI file with matching DWI metadata using SimpleITK.
    
    SimpleITK expects array ordered (Z, Y, X) for GetImageFromArray.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    # Transpose (X, Y, Z) -> (Z, Y, X) for SimpleITK.GetImageFromArray
    sitk_array = mask_array.transpose((2, 1, 0)).astype(np.uint8)
    output_image = sitk.GetImageFromArray(sitk_array)
    output_image.SetOrigin(dwi_metadata["origin"])
    output_image.SetSpacing(dwi_metadata["spacing"])
    output_image.SetDirection(dwi_metadata["direction"])

    sitk.WriteImage(output_image, str(output_path))
    return output_path

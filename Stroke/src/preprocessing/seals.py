"""
SEALS preprocessing: reproduces the nnU-Net v1 preprocessing pipeline.

From plans.pkl:
- 2 input channels: DWI (ch0) + ADC (ch1)  
- Normalization: 'nonCT' (z-score on nonzero voxels, with foreground mask)
- Target spacing: [1.0, 1.0, 1.0] mm isotropic
- Patch size: [128, 128, 128]
- use_mask_for_norm: {0: True, 1: True}

nnU-Net v1 'nonCT' normalization:
  For each channel, compute mean and std on nonzero voxels.
  Clip to [percentile_00_5, percentile_99_5] on foreground.
  Then z-score normalize.
"""
import numpy as np
import nibabel as nib
from scipy.ndimage import zoom
from src.preprocessing.common import squeeze_4d_to_3d


def resample_to_target_spacing(data: np.ndarray, original_spacing, target_spacing=(1.0, 1.0, 1.0), order=3):
    """
    Resample a 3D volume to target spacing using scipy zoom.
    order=3 for image data (cubic), order=0 for masks (nearest neighbor).
    """
    zoom_factors = [o / t for o, t in zip(original_spacing, target_spacing)]
    resampled = zoom(data, zoom_factors, order=order, mode='nearest')
    return resampled


def nnunet_nonct_normalize(data: np.ndarray, mask: np.ndarray = None) -> np.ndarray:
    """
    nnU-Net v1 'nonCT' normalization.
    - Compute percentiles on foreground (nonzero or mask)
    - Clip to [p0.5, p99.5]
    - Z-score normalize using foreground mean/std
    """
    if mask is None:
        mask = data > 0

    foreground = data[mask]
    if len(foreground) == 0:
        return data.astype(np.float32)

    p005 = np.percentile(foreground, 0.5)
    p995 = np.percentile(foreground, 99.5)

    data = np.clip(data, p005, p995)
    mean = np.mean(data[mask])
    std = np.std(data[mask])

    if std > 0:
        data = (data - mean) / std
    else:
        data = data - mean

    return data.astype(np.float32)


def prepare_seals_input(dwi_path: str, adc_path: str, target_spacing=(1.0, 1.0, 1.0)):
    """
    Prepare SEALS input: load DWI and ADC, squeeze 4D, resample to target spacing,
    normalize with nnU-Net nonCT scheme.

    Returns:
        input_array: numpy array of shape (1, 2, D, H, W) — batch of 2 channels
        original_img: nibabel image of DWI (for spatial reference)
        resampled_shape: shape after resampling
        original_spacing: original voxel spacing
    """
    # Load images
    dwi_img = squeeze_4d_to_3d(nib.load(str(dwi_path)))
    adc_img = squeeze_4d_to_3d(nib.load(str(adc_path)))

    dwi_data = dwi_img.get_fdata().astype(np.float32)
    adc_data = adc_img.get_fdata().astype(np.float32)

    original_spacing = dwi_img.header.get_zooms()[:3]

    # Resample to target spacing
    dwi_resampled = resample_to_target_spacing(dwi_data, original_spacing, target_spacing, order=3)
    adc_resampled = resample_to_target_spacing(adc_data, original_spacing, target_spacing, order=3)

    # Normalize each channel independently
    dwi_norm = nnunet_nonct_normalize(dwi_resampled)
    adc_norm = nnunet_nonct_normalize(adc_resampled)

    # Stack: channel 0 = DWI, channel 1 = ADC (matching plans.pkl: modalities {0: 'dwi', 1: 'adc'})
    input_array = np.stack([dwi_norm, adc_norm], axis=0)  # (2, D, H, W)
    input_array = input_array[np.newaxis, ...]  # (1, 2, D, H, W)

    return {
        "input": input_array,
        "original_img": dwi_img,
        "original_spacing": original_spacing,
        "resampled_shape": dwi_resampled.shape,
        "target_spacing": target_spacing,
    }

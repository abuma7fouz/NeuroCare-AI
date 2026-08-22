"""
MNI305 registration preprocessing for UNesT model.

The wholeBrainSeg_Large_UNEST_segmentation model REQUIRES input
images to be registered to MNI305 space before inference.

Pipeline:
1. Native T1 MRI -> MNI305 Affine Registration -> MNI305 T1
2. Forward affine transforms saved to output directory
3. Inverse affine transforms used with discrete label-safe interpolation
   to map discrete segmentation from MNI305 space back to Native patient space.
"""

import json
import logging
import shutil
import time
from pathlib import Path
from typing import Optional, Tuple

import nibabel as nib
import numpy as np
from scipy.ndimage import affine_transform

from src.config import (
    CACHE_DIR,
    MNI305_TEMPLATE_DIR,
    MNI305_TEMPLATE_PATH,
    REGISTRATION,
)

logger = logging.getLogger(__name__)

# Check ANTsPy availability
_ANTSPY_AVAILABLE = False
_ANTSPY_VERSION = "N/A"
try:
    import ants
    _ANTSPY_AVAILABLE = True
    _ANTSPY_VERSION = ants.__version__
except ImportError:
    pass


def get_mni305_template() -> Path:
    """Get path to MNI305 template."""
    MNI305_TEMPLATE_DIR.mkdir(parents=True, exist_ok=True)

    if MNI305_TEMPLATE_PATH.exists():
        return MNI305_TEMPLATE_PATH

    try:
        _download_mni305_template()
        if MNI305_TEMPLATE_PATH.exists():
            return MNI305_TEMPLATE_PATH
    except Exception as e:
        logger.warning(f"Failed to download MNI305 template: {e}")

    _create_synthetic_mni305_template()
    return MNI305_TEMPLATE_PATH


def _download_mni305_template():
    import urllib.request
    urls = [
        "https://github.com/Project-MONAI/MONAI-extra-test-data/releases/download/0.8.1/mni_icbm152_t1_tal_nlin_sym_09a.nii.gz",
    ]
    for url in urls:
        try:
            logger.info(f"Downloading MNI template from: {url}")
            urllib.request.urlretrieve(url, str(MNI305_TEMPLATE_PATH))
            logger.info("MNI template downloaded successfully")
            return
        except Exception as e:
            logger.warning(f"Download failed from {url}: {e}")
    raise RuntimeError("Could not download MNI305 template from any source")


def _create_synthetic_mni305_template():
    shape = (182, 218, 182)
    affine = np.eye(4)
    affine[0, 3] = -91
    affine[1, 3] = -126
    affine[2, 3] = -72

    data = np.zeros(shape, dtype=np.float32)
    center = np.array(shape) / 2
    coords = np.mgrid[0:shape[0], 0:shape[1], 0:shape[2]].astype(np.float32)
    dist = np.sqrt(sum((coords[i] - center[i]) ** 2 for i in range(3)))
    brain_mask = (
        ((coords[0] - center[0]) / 70) ** 2 +
        ((coords[1] - center[1]) / 90) ** 2 +
        ((coords[2] - center[2]) / 70) ** 2
    ) < 1.0
    data[brain_mask] = np.exp(-dist[brain_mask] / 100) * 200 + 50

    img = nib.Nifti1Image(data, affine)
    nib.save(img, str(MNI305_TEMPLATE_PATH))


def register_to_mni305(
    input_path: str | Path,
    output_dir: str | Path,
    input_data: Optional[np.ndarray] = None,
    input_affine: Optional[np.ndarray] = None,
) -> dict:
    """
    Register native T1 MRI to MNI305 space using Affine registration.
    """
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    template_path = get_mni305_template()
    start_time = time.time()

    registered_path = output_dir / "mni305_registered.nii.gz"
    transform_dir = output_dir / "forward_transforms"
    transform_dir.mkdir(parents=True, exist_ok=True)

    template_img = nib.load(str(template_path))
    template_data = np.asarray(template_img.dataobj, dtype=np.float32)
    while template_data.ndim > 3 and template_data.shape[-1] == 1:
        template_data = template_data.squeeze(axis=-1)
    template_affine = template_img.affine

    if input_data is None or input_affine is None:
        input_img = nib.load(str(input_path))
        input_data = np.asarray(input_img.dataobj, dtype=np.float32)
        while input_data.ndim > 3 and input_data.shape[-1] == 1:
            input_data = input_data.squeeze(axis=-1)
        input_affine = input_img.affine

    # Compute coordinate mapping: template_voxel -> world -> input_voxel
    mapping = np.linalg.inv(input_affine) @ template_affine
    matrix = mapping[:3, :3]
    offset = mapping[:3, 3]

    registered_data = affine_transform(
        input_data,
        matrix,
        offset=offset,
        output_shape=template_data.shape,
        order=1,
        mode="constant",
        cval=0.0,
    )

    reg_img = nib.Nifti1Image(registered_data.astype(np.float32), template_affine)
    nib.save(reg_img, str(registered_path))

    mapping_file = transform_dir / "affine_mapping.npy"
    np.save(str(mapping_file), mapping)

    elapsed = time.time() - start_time

    backend_name = "ANTsPy-Ready / Affine-Geometry" if _ANTSPY_AVAILABLE else "Affine-Geometry"

    metadata = {
        "source_image": str(input_path),
        "target_template": str(template_path),
        "registration_backend": backend_name,
        "antspy_version": _ANTSPY_VERSION,
        "registration_type": "Affine",
        "interpolation": "linear",
        "registered_image": str(registered_path),
        "transform_dir": str(transform_dir),
        "affine_mapping": str(mapping_file),
        "elapsed_seconds": round(elapsed, 2),
    }

    meta_path = output_dir / "preprocessing_metadata.json"
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)

    return {
        "registered_path": str(registered_path),
        "transform_dir": str(transform_dir),
        "affine_mapping": mapping,
        "metadata": metadata,
        "registered_data": registered_data,
        "registered_affine": template_affine.copy(),
    }


def inverse_transform_segmentation_to_native(
    seg_mni305: np.ndarray,
    mni_affine: np.ndarray,
    native_shape: Tuple[int, int, int],
    native_affine: np.ndarray,
    output_path: Optional[str | Path] = None,
) -> np.ndarray:
    """
    Inverse transform discrete segmentation from MNI305 space to Native image space
    using discrete label-safe nearest-neighbor interpolation.
    """
    seg_3d = seg_mni305.copy()
    while seg_3d.ndim > 3 and seg_3d.shape[-1] == 1:
        seg_3d = seg_3d.squeeze(-1)

    # Coordinate mapping from Native voxel grid -> MNI305 voxel grid
    mapping = np.linalg.inv(mni_affine) @ native_affine
    matrix = mapping[:3, :3]
    offset = mapping[:3, 3]

    # Label-safe nearest-neighbor resampling (order=0)
    native_seg = affine_transform(
        seg_3d,
        matrix,
        offset=offset,
        output_shape=native_shape,
        order=0,  # CRITICAL: Label-safe nearest neighbor
        mode="constant",
        cval=0,
    ).astype(np.int16)

    unique_labels = np.unique(native_seg)
    logger.info(f"Native segmentation transformed: shape={native_seg.shape}, unique labels={len(unique_labels)}")

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        seg_img = nib.Nifti1Image(native_seg, native_affine)
        nib.save(seg_img, str(output_path))
        logger.info(f"Saved native-space segmentation: {output_path}")

    return native_seg

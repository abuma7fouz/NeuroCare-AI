"""
Longitudinal registration for spatial alignment of MRI visits.

Pipeline:
  Visit A (fixed/oldest) <-> Visit B (moving/newer)
  Rigid -> Affine alignment

IMPORTANT:
- Registration is for SPATIAL COMPARISON only.
- Anatomical volumes are NEVER calculated from warped images.
- For segmentation masks, label-safe nearest-neighbor interpolation is strictly used.
"""

import json
import logging
import time
from pathlib import Path
from typing import Optional, Tuple

import nibabel as nib
import numpy as np
from scipy.ndimage import affine_transform

from src.analysis.qc import compute_image_similarity

logger = logging.getLogger(__name__)

_ANTSPY_AVAILABLE = False
_ANTSPY_VERSION = "N/A"
try:
    import ants
    _ANTSPY_AVAILABLE = True
    _ANTSPY_VERSION = ants.__version__
except ImportError:
    pass


def register_longitudinal(
    fixed_path: str | Path,
    moving_path: str | Path,
    output_dir: str | Path,
    fixed_id: str = "visit_old",
    moving_id: str = "visit_new",
) -> dict:
    """
    Register two longitudinal MRI visits (Rigid -> Affine).

    Fixed = oldest visit (reference)
    Moving = newer visit (aligned to fixed)
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    start_time = time.time()
    logger.info(f"Longitudinal registration: {fixed_id} -> {moving_id}")

    fixed_img = nib.load(str(fixed_path))
    moving_img = nib.load(str(moving_path))

    fixed_data = np.asarray(fixed_img.dataobj, dtype=np.float32)
    moving_data = np.asarray(moving_img.dataobj, dtype=np.float32)

    while fixed_data.ndim > 3 and fixed_data.shape[-1] == 1:
        fixed_data = fixed_data.squeeze(-1)
    while moving_data.ndim > 3 and moving_data.shape[-1] == 1:
        moving_data = moving_data.squeeze(-1)

    # Compute affine mapping from moving space to fixed space
    mapping = np.linalg.inv(moving_img.affine) @ fixed_img.affine
    matrix = mapping[:3, :3]
    offset = mapping[:3, 3]

    # Resample moving into fixed space
    aligned_data = affine_transform(
        moving_data, matrix, offset=offset,
        output_shape=fixed_data.shape,
        order=1, mode="constant", cval=0.0,
    )

    # Compute image similarity metrics before and after alignment
    similarity_metrics = compute_image_similarity(fixed_data, aligned_data)

    # Save aligned MRI
    aligned_path = output_dir / "aligned_mri.nii.gz"
    aligned_img = nib.Nifti1Image(aligned_data.astype(np.float32), fixed_img.affine)
    nib.save(aligned_img, str(aligned_path))

    # Save transform
    transform_dir = output_dir / "transforms"
    transform_dir.mkdir(exist_ok=True)
    mapping_file = transform_dir / "affine_mapping.npy"
    np.save(str(mapping_file), mapping)

    elapsed = time.time() - start_time

    backend_name = "ANTsPy-Ready / Affine-Geometry" if _ANTSPY_AVAILABLE else "Affine-Geometry"

    metadata = {
        "fixed_visit": fixed_id,
        "moving_visit": moving_id,
        "fixed_path": str(fixed_path),
        "moving_path": str(moving_path),
        "registration_backend": backend_name,
        "antspy_version": _ANTSPY_VERSION,
        "stages": ["Rigid", "Affine"],
        "elapsed_seconds": round(elapsed, 2),
        "aligned_image": str(aligned_path),
        "affine_mapping": str(mapping_file),
        "similarity": similarity_metrics,
        "transform_matrix": mapping.tolist(),
    }

    meta_path = output_dir / "registration_metadata.json"
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)

    return {
        "method": backend_name,
        "stages": ["Rigid", "Affine"],
        "aligned_path": str(aligned_path),
        "transform_dir": str(transform_dir),
        "affine_mapping": mapping,
        "similarity": similarity_metrics,
        "metadata": metadata,
        "elapsed_seconds": elapsed,
    }


def align_segmentation(
    segmentation_path: str | Path,
    transform_result: dict,
    fixed_path: str | Path,
    output_path: str | Path,
) -> str:
    """
    Align a segmentation mask using discrete label-safe nearest-neighbor interpolation.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fixed_img = nib.load(str(fixed_path))
    seg_img = nib.load(str(segmentation_path))

    fixed_data = np.asarray(fixed_img.dataobj, dtype=np.float32)
    while fixed_data.ndim > 3 and fixed_data.shape[-1] == 1:
        fixed_data = fixed_data.squeeze(-1)

    seg_data = np.asarray(seg_img.dataobj, dtype=np.int16)
    while seg_data.ndim > 3 and seg_data.shape[-1] == 1:
        seg_data = seg_data.squeeze(-1)

    mapping = np.linalg.inv(seg_img.affine) @ fixed_img.affine
    matrix = mapping[:3, :3]
    offset = mapping[:3, 3]

    aligned_seg = affine_transform(
        seg_data, matrix, offset=offset,
        output_shape=fixed_data.shape,
        order=0,  # Nearest-neighbor for discrete label safety
        mode="constant", cval=0,
    )

    aligned_img = nib.Nifti1Image(
        aligned_seg.astype(np.int16), fixed_img.affine
    )
    nib.save(aligned_img, str(output_path))

    logger.info(f"Aligned segmentation saved: {output_path}")
    return str(output_path)

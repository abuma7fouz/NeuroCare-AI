"""
MRI validation utilities.

Validates images before processing to prevent invalid medical data
from being silently processed.
"""

import logging
from typing import Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class ValidationError(Exception):
    """Raised when MRI validation fails."""
    pass


def validate_mri_data(
    data: np.ndarray,
    spacing: Tuple[float, ...],
    source_path: str = "unknown",
    min_shape: Tuple[int, int, int] = (32, 32, 32),
    max_shape: Tuple[int, int, int] = (512, 512, 512),
    min_spacing: float = 0.1,
    max_spacing: float = 10.0,
) -> dict:
    """
    Validate MRI data for processing.

    Args:
        data: 3D numpy array.
        spacing: Voxel spacing in mm.
        source_path: Path for error messages.
        min_shape: Minimum acceptable dimensions.
        max_shape: Maximum acceptable dimensions.
        min_spacing: Minimum voxel spacing in mm.
        max_spacing: Maximum voxel spacing in mm.

    Returns:
        Dict with validation results and statistics.

    Raises:
        ValidationError if critical issues found.
    """
    issues = []
    warnings = []

    # --- Shape validation ---
    if data.ndim != 3:
        raise ValidationError(
            f"Expected 3D volume, got {data.ndim}D from '{source_path}'"
        )

    for i, (s, mn, mx) in enumerate(zip(data.shape, min_shape, max_shape)):
        if s < mn:
            issues.append(
                f"Dimension {i} is {s}, below minimum {mn}"
            )
        if s > mx:
            warnings.append(
                f"Dimension {i} is {s}, above expected maximum {mx}"
            )

    # --- Spacing validation ---
    if len(spacing) < 3:
        raise ValidationError(
            f"Expected 3D spacing, got {len(spacing)}D from '{source_path}'"
        )

    for i, s in enumerate(spacing[:3]):
        if s <= 0:
            raise ValidationError(
                f"Invalid spacing[{i}]={s} from '{source_path}'"
            )
        if s < min_spacing:
            warnings.append(f"Spacing[{i}]={s}mm unusually small")
        if s > max_spacing:
            issues.append(f"Spacing[{i}]={s}mm exceeds maximum {max_spacing}mm")

    # --- Data quality ---
    finite_mask = np.isfinite(data)
    finite_pct = finite_mask.mean() * 100

    if finite_pct < 90:
        issues.append(
            f"Only {finite_pct:.1f}% of voxels are finite values"
        )

    finite_data = data[finite_mask] if finite_mask.any() else data.ravel()

    data_min = float(finite_data.min())
    data_max = float(finite_data.max())
    data_mean = float(finite_data.mean())
    data_std = float(finite_data.std())

    if data_max == data_min:
        raise ValidationError(
            f"Constant-value volume (value={data_min}) from '{source_path}'"
        )

    # Check for reasonable T1 MRI characteristics
    nonzero_pct = (finite_data != 0).mean() * 100
    if nonzero_pct < 5:
        warnings.append(
            f"Only {nonzero_pct:.1f}% nonzero voxels — possibly empty/masked"
        )

    # --- Report ---
    if issues:
        raise ValidationError(
            f"MRI validation failed for '{source_path}':\n"
            + "\n".join(f"  - {i}" for i in issues)
        )

    for w in warnings:
        logger.warning(f"MRI validation warning for '{source_path}': {w}")

    result = {
        "valid": True,
        "shape": data.shape,
        "spacing": spacing[:3],
        "data_min": data_min,
        "data_max": data_max,
        "data_mean": data_mean,
        "data_std": data_std,
        "finite_pct": finite_pct,
        "nonzero_pct": nonzero_pct,
        "warnings": warnings,
    }

    logger.info(
        f"MRI validated: shape={data.shape}, "
        f"range=[{data_min:.2f}, {data_max:.2f}], "
        f"mean={data_mean:.2f}, std={data_std:.2f}"
    )

    return result


def validate_segmentation(
    seg_data: np.ndarray,
    expected_num_labels: int = 133,
    source_path: str = "unknown",
) -> dict:
    """
    Validate a segmentation volume.

    Args:
        seg_data: Integer segmentation mask.
        expected_num_labels: Expected maximum number of labels.
        source_path: For error messages.

    Returns:
        Dict with detected labels and counts.
    """
    if seg_data.ndim != 3:
        raise ValidationError(
            f"Expected 3D segmentation, got {seg_data.ndim}D from '{source_path}'"
        )

    unique_labels = np.unique(seg_data).astype(int)
    max_label = int(unique_labels.max())

    if max_label >= expected_num_labels:
        logger.warning(
            f"Max label {max_label} >= expected {expected_num_labels} "
            f"from '{source_path}'"
        )

    label_counts = {}
    for label_id in unique_labels:
        label_counts[int(label_id)] = int((seg_data == label_id).sum())

    return {
        "valid": True,
        "num_unique_labels": len(unique_labels),
        "labels": unique_labels.tolist(),
        "max_label": max_label,
        "label_counts": label_counts,
        "shape": seg_data.shape,
    }

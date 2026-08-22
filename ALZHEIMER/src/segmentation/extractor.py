"""
Anatomical ROI extraction from UNesT segmentation masks.

Extracts binary masks and voxel counts for specific brain regions
using the verified label mapping.
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set

import numpy as np

from src.segmentation.labels import (
    ALL_ROIS,
    HIPPOCAMPUS_LABELS,
    LABEL_MAP,
    PRIMARY_ROIS,
    SECONDARY_ROIS,
    VENTRICLE_LABELS,
    WHOLE_BRAIN_LABEL_IDS,
    get_label_name,
)

logger = logging.getLogger(__name__)


@dataclass
class ROIResult:
    """Result for a single ROI extraction."""
    name: str
    label_ids: List[int]
    voxel_count: int
    components: Dict[str, int] = field(default_factory=dict)
    # components maps sub-region name → voxel count (e.g., "left": 5000, "right": 4800)


@dataclass
class ExtractionResult:
    """Complete extraction results for a segmentation volume."""
    all_label_counts: Dict[int, int]     # Every label → voxel count
    primary_rois: Dict[str, ROIResult]   # Primary Alzheimer ROIs
    secondary_rois: Dict[str, ROIResult] # Secondary ROIs
    whole_brain_voxels: int              # Whole brain voxel count
    total_ventricle_voxels: int          # Total ventricular voxel count
    total_hippocampus_voxels: int        # Total hippocampus voxel count
    segmentation_shape: tuple
    unique_labels: List[int]


def extract_rois(segmentation: np.ndarray) -> ExtractionResult:
    """
    Extract all ROI voxel counts from a segmentation mask.

    Args:
        segmentation: 3D integer array with label IDs 0-132.

    Returns:
        ExtractionResult with all ROI measurements.
    """
    if segmentation.ndim != 3:
        raise ValueError(
            f"Expected 3D segmentation, got {segmentation.ndim}D"
        )

    seg = segmentation.astype(np.int16)
    unique_labels = np.unique(seg).tolist()

    # Count all labels
    all_label_counts = {}
    for label_id in unique_labels:
        all_label_counts[int(label_id)] = int((seg == label_id).sum())

    # Extract primary ROIs
    primary = {}

    # Hippocampus
    hipp_result = _extract_bilateral_roi(
        seg, "Hippocampus", HIPPOCAMPUS_LABELS, all_label_counts
    )
    primary["Hippocampus"] = hipp_result
    total_hippocampus = hipp_result.voxel_count

    # Ventricles (multi-component)
    vent_result = _extract_multi_component_roi(
        seg, "Ventricles", VENTRICLE_LABELS, all_label_counts
    )
    primary["Ventricles"] = vent_result
    total_ventricle = vent_result.voxel_count

    # Extract secondary ROIs
    secondary = {}
    for roi_name, roi_labels in SECONDARY_ROIS.items():
        roi_result = _extract_bilateral_roi(
            seg, roi_name, roi_labels, all_label_counts
        )
        secondary[roi_name] = roi_result

    # Whole brain volume
    whole_brain_voxels = sum(
        all_label_counts.get(lid, 0) for lid in WHOLE_BRAIN_LABEL_IDS
    )

    result = ExtractionResult(
        all_label_counts=all_label_counts,
        primary_rois=primary,
        secondary_rois=secondary,
        whole_brain_voxels=whole_brain_voxels,
        total_ventricle_voxels=total_ventricle,
        total_hippocampus_voxels=total_hippocampus,
        segmentation_shape=seg.shape,
        unique_labels=unique_labels,
    )

    logger.info(
        f"ROI extraction: {len(unique_labels)} labels, "
        f"hippocampus={total_hippocampus} vox, "
        f"ventricles={total_ventricle} vox, "
        f"brain={whole_brain_voxels} vox"
    )

    return result


def _extract_bilateral_roi(
    seg: np.ndarray,
    name: str,
    labels: dict,
    precomputed_counts: dict,
) -> ROIResult:
    """Extract a bilateral ROI (left/right structure)."""
    components = {}
    total = 0

    for side, label_id in labels.items():
        count = precomputed_counts.get(label_id, 0)
        components[side] = count
        total += count

    return ROIResult(
        name=name,
        label_ids=list(labels.values()),
        voxel_count=total,
        components=components,
    )


def _extract_multi_component_roi(
    seg: np.ndarray,
    name: str,
    labels: dict,
    precomputed_counts: dict,
) -> ROIResult:
    """Extract a multi-component ROI (e.g., ventricular system)."""
    components = {}
    total = 0

    for comp_name, label_id in labels.items():
        count = precomputed_counts.get(label_id, 0)
        components[comp_name] = count
        total += count

    return ROIResult(
        name=name,
        label_ids=list(labels.values()),
        voxel_count=total,
        components=components,
    )


def get_roi_mask(
    segmentation: np.ndarray,
    label_ids: List[int],
) -> np.ndarray:
    """
    Create a binary mask for specific label IDs.

    Args:
        segmentation: 3D segmentation volume.
        label_ids: List of label IDs to include.

    Returns:
        Boolean mask array.
    """
    mask = np.zeros(segmentation.shape, dtype=bool)
    for lid in label_ids:
        mask |= (segmentation == lid)
    return mask

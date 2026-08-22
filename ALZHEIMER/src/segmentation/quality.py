"""
Segmentation Quality Assurance, Anatomical Constraints, and Safe Post-Processing.

Provides:
- Intracranial brain mask generation (skull / background removal)
- Anatomical constraint enforcement on native segmentation
- Conservative connected-component filtering for Hippocampus (Labels 16 & 17)
- Comprehensive before/after statistics tracking
- Segmentation QA status evaluation ("pass", "warning", "review_required")

CRITICAL SAFETY RULES:
1. NEVER modify model weights.
2. NEVER force volumes into target ranges or population averages.
3. NEVER scale segmentation to artificially match previous visits.
4. Always preserve both RAW and VALIDATED segmentations for auditability.
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.ndimage import (
    binary_closing,
    binary_dilation,
    binary_fill_holes,
    center_of_mass,
    generate_binary_structure,
    label as nd_label,
)

logger = logging.getLogger(__name__)

# Configurable QA thresholds
HIPPOCAMPAL_ASYMMETRY_WARNING_THRESHOLD = 0.50  # |L - R| / max(L, R) > 50%
LONGITUDINAL_CHANGE_WARNING_THRESHOLD = 20.0     # |change| > 20%
LONGITUDINAL_CHANGE_REVIEW_THRESHOLD = 35.0      # |change| > 35%


@dataclass
class PostprocessStats:
    """Detailed before/after statistics for a single segmentation post-processing run."""
    raw_voxels_16: int
    validated_voxels_16: int
    raw_ml_16: float
    validated_ml_16: float

    raw_voxels_17: int
    validated_voxels_17: int
    raw_ml_17: float
    validated_ml_17: float

    total_hippocampus_raw_ml: float
    total_hippocampus_validated_ml: float

    removed_voxels: int
    removed_volume_ml: float
    percentage_removed: float


@dataclass
class SegmentationQualityReport:
    """Structured QA report evaluating segmentation plausibility."""
    status: str  # "pass", "warning", or "review_required"
    warnings: List[str] = field(default_factory=list)
    postprocessing_applied: bool = True
    stats: Optional[PostprocessStats] = None
    metrics: Dict[str, float] = field(default_factory=dict)


def generate_intracranial_mask(
    mri_data: np.ndarray,
    spacing: Tuple[float, float, float] = (1.0, 1.0, 1.25),
) -> np.ndarray:
    """
    Generate a reproducible, conservative intracranial brain/head mask from native T1 MRI.
    
    Prevents deep brain and cortical labels from appearing in air, skull, or background.
    """
    data = np.asarray(mri_data, dtype=np.float32)
    while data.ndim > 3 and data.shape[-1] == 1:
        data = data.squeeze(-1)

    non_zero = data[data > 10.0]
    if len(non_zero) == 0:
        return np.ones(data.shape, dtype=bool)

    # Threshold on head/brain parenchyma (at least 10% of mean non-zero intensity)
    intensity_floor = float(np.mean(non_zero) * 0.15)
    thresh = max(10.0, min(float(np.percentile(non_zero, 10)), intensity_floor))
    init_mask = data >= thresh

    # Extract largest 3D connected component (head volume)
    struct = generate_binary_structure(3, 1)
    labeled, num_feats = nd_label(init_mask, structure=struct)
    if num_feats == 0:
        return np.ones(data.shape, dtype=bool)

    sizes = [(labeled == i).sum() for i in range(1, num_feats + 1)]
    largest_idx = int(np.argmax(sizes)) + 1
    head_mask = (labeled == largest_idx)

    # Fill internal cavities and dilate conservatively to prevent cortex clipping
    head_mask = binary_fill_holes(head_mask)
    head_mask = binary_dilation(head_mask, structure=struct, iterations=2)

    return head_mask


def apply_brain_mask_constraint(
    seg_native: np.ndarray,
    brain_mask: np.ndarray,
) -> Tuple[np.ndarray, int]:
    """
    Zero out any brain labels (1-132) occurring outside the intracranial boundary.
    
    Returns:
        (constrained_seg, removed_extracranial_voxels)
    """
    constrained = seg_native.copy()
    extracranial_mask = (~brain_mask) & (constrained > 0)
    removed_count = int(extracranial_mask.sum())
    constrained[extracranial_mask] = 0
    return constrained, removed_count


def postprocess_hippocampal_structures(
    seg_native: np.ndarray,
    spacing: Tuple[float, float, float] = (1.0, 1.0, 1.25),
    min_component_voxels: int = 80,
    max_component_distance_mm: float = 25.0,
) -> Tuple[np.ndarray, PostprocessStats]:
    """
    Conservatively clean disconnected/extracranial false-positive islands for Hippocampus (Labels 16 & 17).
    
    Identifies the primary anatomical medial temporal cluster for each hemisphere
    and removes isolated small islands outside the anatomical neighborhood.
    """
    vx_vol = float(np.prod(spacing))
    out_seg = seg_native.copy()
    struct = generate_binary_structure(3, 2)  # 18-connectivity

    def _filter_label(lid: int) -> Tuple[int, int, float, float, int]:
        mask = (out_seg == lid)
        raw_cnt = int(mask.sum())
        raw_ml = (raw_cnt * vx_vol) / 1000.0

        if raw_cnt == 0:
            return 0, 0, 0.0, 0.0, 0

        labeled, num_comp = nd_label(mask, structure=struct)
        if num_comp <= 1:
            return raw_cnt, raw_cnt, raw_ml, raw_ml, 0

        comp_sizes = [(i, int((labeled == i).sum())) for i in range(1, num_comp + 1)]
        comp_sizes.sort(key=lambda x: x[1], reverse=True)

        primary_idx, _ = comp_sizes[0]
        primary_com = center_of_mass(labeled == primary_idx)

        keep_mask = np.zeros_like(mask, dtype=bool)
        keep_mask |= (labeled == primary_idx)

        for c_idx, c_size in comp_sizes[1:]:
            if c_size < min_component_voxels:
                continue
            c_com = center_of_mass(labeled == c_idx)
            dist_mm = np.sqrt(sum(((c_com[k] - primary_com[k]) * spacing[k]) ** 2 for k in range(3)))
            if dist_mm <= max_component_distance_mm:
                keep_mask |= (labeled == c_idx)

        removed_mask = mask & (~keep_mask)
        out_seg[removed_mask] = 0

        val_cnt = int(keep_mask.sum())
        val_ml = (val_cnt * vx_vol) / 1000.0
        rem_cnt = raw_cnt - val_cnt

        return raw_cnt, val_cnt, raw_ml, val_ml, rem_cnt

    raw_16, val_16, r_ml_16, v_ml_16, rem_16 = _filter_label(16)
    raw_17, val_17, r_ml_17, v_ml_17, rem_17 = _filter_label(17)

    tot_raw_ml = r_ml_16 + r_ml_17
    tot_val_ml = v_ml_16 + v_ml_17
    tot_rem_vox = rem_16 + rem_17
    tot_rem_ml = (tot_rem_vox * vx_vol) / 1000.0
    tot_raw_vox = raw_16 + raw_17
    pct_rem = (tot_rem_vox / tot_raw_vox * 100.0) if tot_raw_vox > 0 else 0.0

    stats = PostprocessStats(
        raw_voxels_16=raw_16,
        validated_voxels_16=val_16,
        raw_ml_16=round(r_ml_16, 4),
        validated_ml_16=round(v_ml_16, 4),
        raw_voxels_17=raw_17,
        validated_voxels_17=val_17,
        raw_ml_17=round(r_ml_17, 4),
        validated_ml_17=round(v_ml_17, 4),
        total_hippocampus_raw_ml=round(tot_raw_ml, 4),
        total_hippocampus_validated_ml=round(tot_val_ml, 4),
        removed_voxels=tot_rem_vox,
        removed_volume_ml=round(tot_rem_ml, 4),
        percentage_removed=round(pct_rem, 2),
    )

    return out_seg, stats


def validate_and_postprocess_segmentation(
    seg_native_raw: np.ndarray,
    mri_data: np.ndarray,
    spacing: Tuple[float, float, float] = (1.0, 1.0, 1.25),
) -> Tuple[np.ndarray, PostprocessStats, int]:
    """
    Complete validation and post-processing pipeline for native segmentation:
    1. Intracranial mask constraint.
    2. Conservative connected-component filtering on Hippocampus.
    """
    # 1. Brain mask constraint
    brain_mask = generate_intracranial_mask(mri_data, spacing=spacing)
    seg_masked, rem_extracranial = apply_brain_mask_constraint(seg_native_raw, brain_mask)

    # 2. Conservative hippocampal filtering
    seg_validated, stats = postprocess_hippocampal_structures(seg_masked, spacing=spacing)

    logger.info(
        f"Segmentation Post-Processing: removed {stats.removed_voxels} hippocampal voxels "
        f"({stats.percentage_removed}%), {rem_extracranial} extracranial voxels."
    )

    return seg_validated, stats, rem_extracranial


def evaluate_segmentation_quality(
    stats: PostprocessStats,
    rem_extracranial: int = 0,
    longitudinal_hippocampal_change_pct: Optional[float] = None,
) -> SegmentationQualityReport:
    """
    Evaluate segmentation quality and assign QA status ("pass", "warning", "review_required").
    """
    warnings = []
    status = "pass"

    # 1. Large portion of hippocampus removed as false positives
    if stats.percentage_removed > 40.0:
        warnings.append(
            f"High false-positive filtering ({stats.percentage_removed:.1f}% hippocampal voxels removed); review overlay."
        )
        status = "warning"

    # 2. Extreme Left/Right asymmetry in validated volume
    max_h = max(stats.validated_ml_16, stats.validated_ml_17)
    if max_h > 0:
        asym = abs(stats.validated_ml_16 - stats.validated_ml_17) / max_h
        if asym > HIPPOCAMPAL_ASYMMETRY_WARNING_THRESHOLD:
            warnings.append(
                f"Elevated Left/Right hippocampal asymmetry ({asym*100:.1f}%); review segmentation."
            )
            if status != "review_required":
                status = "warning"

    # 3. Longitudinal change threshold checks
    if longitudinal_hippocampal_change_pct is not None:
        abs_chg = abs(longitudinal_hippocampal_change_pct)
        if abs_chg > LONGITUDINAL_CHANGE_REVIEW_THRESHOLD:
            warnings.append(
                f"Large longitudinal hippocampal volume shift ({longitudinal_hippocampal_change_pct:+.2f}%); review required."
            )
            status = "review_required"
        elif abs_chg > LONGITUDINAL_CHANGE_WARNING_THRESHOLD:
            warnings.append(
                f"Moderate longitudinal hippocampal volume shift ({longitudinal_hippocampal_change_pct:+.2f}%)."
            )
            if status == "pass":
                status = "warning"

    return SegmentationQualityReport(
        status=status,
        warnings=warnings,
        postprocessing_applied=True,
        stats=stats,
        metrics={
            "raw_hippocampus_ml": stats.total_hippocampus_raw_ml,
            "validated_hippocampus_ml": stats.total_hippocampus_validated_ml,
            "removed_hippocampus_voxels": stats.removed_voxels,
            "removed_hippocampus_ml": stats.removed_volume_ml,
            "percent_removed": stats.percentage_removed,
            "extracranial_removed_voxels": rem_extracranial,
        },
    )


def quality_report_to_dict(report: SegmentationQualityReport) -> dict:
    """Serialize SegmentationQualityReport to dictionary."""
    d = {
        "status": report.status,
        "warnings": report.warnings,
        "postprocessing_applied": report.postprocessing_applied,
        "metrics": report.metrics,
    }
    if report.stats:
        d["before_after_stats"] = {
            "right_hippocampus": {
                "raw_voxels": report.stats.raw_voxels_16,
                "validated_voxels": report.stats.validated_voxels_16,
                "raw_volume_ml": report.stats.raw_ml_16,
                "validated_volume_ml": report.stats.validated_ml_16,
            },
            "left_hippocampus": {
                "raw_voxels": report.stats.raw_voxels_17,
                "validated_voxels": report.stats.validated_voxels_17,
                "raw_volume_ml": report.stats.raw_ml_17,
                "validated_volume_ml": report.stats.validated_ml_17,
            },
            "total_hippocampus": {
                "raw_volume_ml": report.stats.total_hippocampus_raw_ml,
                "validated_volume_ml": report.stats.total_hippocampus_validated_ml,
            },
            "removed_voxels": report.stats.removed_voxels,
            "removed_volume_ml": report.stats.removed_volume_ml,
            "percentage_removed": report.stats.percentage_removed,
        }
    return d

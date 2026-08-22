"""
Robust Longitudinal & Segmentation Quality Control (QC) Layer.

Evaluates:
1. Segmentation Validity (label ranges, empty masks, presence of key structures).
2. Pairwise Longitudinal Consistency (whole-brain, hippocampal, ventricular volume shifts).
3. Multi-Visit Trajectory & Consecutive Reversals (e.g., MR1->MR2 expansion followed by MR2->MR3 contraction).
4. Registration & Alignment Quality Metrics.

CRITICAL NON-DIAGNOSTIC PRINCIPLE:
This QC layer separates raw observed measurements from reliability assessment.
It flags suspicious acquisition/segmentation artifacts for human review rather than
assuming them to be true biological progression.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.analysis.volumes import VisitVolumes


@dataclass
class SuspiciousROI:
    """Detailed record for a single suspicious ROI."""
    roi_name: str
    old_volume_ml: float
    new_volume_ml: float
    percentage_change: float
    qc_status: str  # "warning" or "review_required"
    reason: str


@dataclass
class LongitudinalQCResult:
    """Comprehensive QC report for a pair or sequence of visits."""
    qc_status: str  # "PASS", "WARNING", "REVIEW REQUIRED"
    review_required: bool
    reasons: List[str] = field(default_factory=list)
    suspicious_rois: List[SuspiciousROI] = field(default_factory=list)
    registration_qc: Dict[str, Any] = field(default_factory=dict)
    segmentation_qc: Dict[str, Any] = field(default_factory=dict)
    consistency_metrics: Dict[str, Any] = field(default_factory=dict)


# ============================================================
# Configurable QC Thresholds
# ============================================================

# Whole-brain volume shift thresholds
WHOLE_BRAIN_CHANGE_WARNING_THRESHOLD = 10.0   # |change| > 10%
WHOLE_BRAIN_CHANGE_REVIEW_THRESHOLD = 15.0    # |change| > 15% (implausible biological rate)

# Hippocampal volume shift thresholds
HIPPOCAMPUS_CHANGE_WARNING_THRESHOLD = 15.0   # |change| > 15%
HIPPOCAMPUS_CHANGE_REVIEW_THRESHOLD = 25.0    # |change| > 25%

# Ventricular volume shift thresholds
VENTRICLE_CHANGE_WARNING_THRESHOLD = 30.0     # |change| > 30%
VENTRICLE_CHANGE_REVIEW_THRESHOLD = 45.0      # |change| > 45%

# Consecutive Reversal Threshold (e.g., +15% then -15%)
REVERSAL_MAGNITUDE_THRESHOLD = 15.0


def check_segmentation_validity(
    seg_data: np.ndarray,
    expected_max_label: int = 132,
) -> Dict[str, Any]:
    """
    Perform automated sanity checks on native segmentation array.
    """
    if seg_data is None or seg_data.size == 0:
        return {
            "valid": False,
            "status": "FAIL",
            "reason": "Segmentation data is empty or None.",
            "unique_labels": 0,
        }

    unique_labels = set(np.unique(seg_data).tolist())

    # Check background (0)
    has_background = 0 in unique_labels

    # Check key primary structures
    has_right_hippo = 16 in unique_labels
    has_left_hippo = 17 in unique_labels
    has_hippo = has_right_hippo or has_left_hippo

    # Check lateral ventricles (20, 21)
    has_ventricles = (20 in unique_labels) or (21 in unique_labels)

    # Check label range
    min_lbl = min(unique_labels)
    max_lbl = max(unique_labels)
    valid_range = (min_lbl >= 0) and (max_lbl <= expected_max_label)

    # Check total unique labels (UNesT produces up to 133 labels)
    num_unique = len(unique_labels)
    is_dense_segmentation = num_unique >= 50

    issues = []
    if not has_background:
        issues.append("Background label (0) missing.")
    if not has_hippo:
        issues.append("Hippocampus labels (16/17) missing.")
    if not has_ventricles:
        issues.append("Ventricular labels missing.")
    if not valid_range:
        issues.append(f"Labels out of range [0, {expected_max_label}]: min={min_lbl}, max={max_lbl}")
    if not is_dense_segmentation:
        issues.append(f"Abnormally low unique label count ({num_unique} < 50).")

    is_valid = len(issues) == 0

    return {
        "valid": is_valid,
        "status": "PASS" if is_valid else "FAIL",
        "num_unique_labels": num_unique,
        "has_background": has_background,
        "has_hippocampus": has_hippo,
        "has_ventricles": has_ventricles,
        "label_range": [min_lbl, max_lbl],
        "issues": issues,
    }


def compute_image_similarity(
    fixed_data: np.ndarray,
    aligned_data: np.ndarray,
) -> Dict[str, Any]:
    """
    Compute registration image similarity metric (Normalized Cross-Correlation & Mean Absolute Diff).
    """
    try:
        f = fixed_data.astype(np.float32)
        a = aligned_data.astype(np.float32)

        # Foreground mask
        mask = (f > 10.0) | (a > 10.0)
        if mask.sum() == 0:
            return {"ncc": None, "mad": None, "status": "QC metric unavailable"}

        f_vals = f[mask]
        a_vals = a[mask]

        # Normalized Cross Correlation
        f_norm = (f_vals - f_vals.mean()) / (f_vals.std() + 1e-8)
        a_norm = (a_vals - a_vals.mean()) / (a_vals.std() + 1e-8)
        ncc = float(np.mean(f_norm * a_norm))

        mad = float(np.mean(np.abs(f_vals - a_vals)))

        return {
            "ncc": round(ncc, 4),
            "mad": round(mad, 2),
            "status": "available",
            "quality": "Good" if ncc > 0.85 else "Moderate" if ncc > 0.70 else "Poor",
        }
    except Exception as e:
        return {
            "ncc": None,
            "mad": None,
            "status": "QC metric unavailable",
            "error": str(e),
        }


def evaluate_longitudinal_pair_qc(
    old_volumes: VisitVolumes,
    new_volumes: VisitVolumes,
    registration_metadata: Optional[Dict[str, Any]] = None,
) -> LongitudinalQCResult:
    """
    Evaluate comprehensive QC for a single consecutive pair of visits.
    """
    reasons = []
    suspicious_rois = []

    # 1. Whole-brain volume consistency check
    v_b_old = old_volumes.whole_brain.volume_ml
    v_b_new = new_volumes.whole_brain.volume_ml
    b_pct = ((v_b_new - v_b_old) / v_b_old * 100.0) if v_b_old > 0 else 0.0

    if abs(b_pct) > WHOLE_BRAIN_CHANGE_REVIEW_THRESHOLD:
        reason_msg = f"Suspicious whole-brain volume shift ({b_pct:+.2f}%); review segmentation and registration alignment."
        reasons.append(reason_msg)
        suspicious_rois.append(SuspiciousROI(
            roi_name="Whole Brain",
            old_volume_ml=round(v_b_old, 2),
            new_volume_ml=round(v_b_new, 2),
            percentage_change=round(b_pct, 2),
            qc_status="review_required",
            reason=reason_msg,
        ))
    elif abs(b_pct) > WHOLE_BRAIN_CHANGE_WARNING_THRESHOLD:
        reason_msg = f"Moderate whole-brain volume shift ({b_pct:+.2f}%)."
        reasons.append(reason_msg)
        suspicious_rois.append(SuspiciousROI(
            roi_name="Whole Brain",
            old_volume_ml=round(v_b_old, 2),
            new_volume_ml=round(v_b_new, 2),
            percentage_change=round(b_pct, 2),
            qc_status="warning",
            reason=reason_msg,
        ))

    # 2. Hippocampal volume consistency check
    v_h_old = old_volumes.hippocampus.volume_ml
    v_h_new = new_volumes.hippocampus.volume_ml
    h_pct = ((v_h_new - v_h_old) / v_h_old * 100.0) if v_h_old > 0 else 0.0

    if abs(h_pct) > HIPPOCAMPUS_CHANGE_REVIEW_THRESHOLD:
        reason_msg = f"Large hippocampal volume change ({h_pct:+.2f}%); review segmentation overlay."
        reasons.append(reason_msg)
        suspicious_rois.append(SuspiciousROI(
            roi_name="Hippocampus",
            old_volume_ml=round(v_h_old, 2),
            new_volume_ml=round(v_h_new, 2),
            percentage_change=round(h_pct, 2),
            qc_status="review_required",
            reason=reason_msg,
        ))
    elif abs(h_pct) > HIPPOCAMPUS_CHANGE_WARNING_THRESHOLD:
        reason_msg = f"Moderate hippocampal volume shift ({h_pct:+.2f}%)."
        reasons.append(reason_msg)
        suspicious_rois.append(SuspiciousROI(
            roi_name="Hippocampus",
            old_volume_ml=round(v_h_old, 2),
            new_volume_ml=round(v_h_new, 2),
            percentage_change=round(h_pct, 2),
            qc_status="warning",
            reason=reason_msg,
        ))

    # 3. Ventricular volume consistency check
    v_v_old = old_volumes.ventricles.volume_ml
    v_v_new = new_volumes.ventricles.volume_ml
    v_pct = ((v_v_new - v_v_old) / v_v_old * 100.0) if v_v_old > 0 else 0.0

    if abs(v_pct) > VENTRICLE_CHANGE_REVIEW_THRESHOLD:
        reason_msg = f"Large ventricular volume shift ({v_pct:+.2f}%)."
        reasons.append(reason_msg)
        suspicious_rois.append(SuspiciousROI(
            roi_name="Ventricles",
            old_volume_ml=round(v_v_old, 2),
            new_volume_ml=round(v_v_new, 2),
            percentage_change=round(v_pct, 2),
            qc_status="review_required",
            reason=reason_msg,
        ))

    # 4. Registration QC metrics check
    reg_qc = {}
    if registration_metadata:
        reg_qc = {
            "backend": registration_metadata.get("registration_backend", "QC metric unavailable"),
            "stages": registration_metadata.get("stages", ["Rigid", "Affine"]),
            "similarity": registration_metadata.get("similarity", "QC metric unavailable"),
            "elapsed_seconds": registration_metadata.get("elapsed_seconds"),
        }
    else:
        reg_qc = {
            "backend": "QC metric unavailable",
            "similarity": "QC metric unavailable",
        }

    # 5. Determine overall QC Status
    has_review = any(sr.qc_status == "review_required" for sr in suspicious_rois)
    has_warning = any(sr.qc_status == "warning" for sr in suspicious_rois)

    if has_review:
        overall_status = "REVIEW REQUIRED"
        review_required = True
    elif has_warning:
        overall_status = "WARNING"
        review_required = False
    else:
        overall_status = "PASS"
        review_required = False

    return LongitudinalQCResult(
        qc_status=overall_status,
        review_required=review_required,
        reasons=reasons,
        suspicious_rois=suspicious_rois,
        registration_qc=reg_qc,
        consistency_metrics={
            "whole_brain_change_pct": round(b_pct, 2),
            "hippocampus_change_pct": round(h_pct, 2),
            "ventricles_change_pct": round(v_pct, 2),
        },
    )


def detect_multi_visit_reversals(
    pairs_qc: List[Tuple[str, str, Dict[str, float]]],
) -> List[str]:
    """
    Detect sudden volume reversals across consecutive pairs in a multi-visit trajectory.
    
    Example: MR1 -> MR2 (+34% Whole Brain) followed by MR2 -> MR3 (-26% Whole Brain).
    """
    reversal_warnings = []
    if len(pairs_qc) < 2:
        return reversal_warnings

    for i in range(len(pairs_qc) - 1):
        pair1_from, pair1_to, p1_changes = pairs_qc[i]
        pair2_from, pair2_to, p2_changes = pairs_qc[i + 1]

        # Check whole brain reversal
        wb1 = p1_changes.get("whole_brain", 0.0)
        wb2 = p2_changes.get("whole_brain", 0.0)
        if (wb1 > REVERSAL_MAGNITUDE_THRESHOLD and wb2 < -REVERSAL_MAGNITUDE_THRESHOLD) or \
           (wb1 < -REVERSAL_MAGNITUDE_THRESHOLD and wb2 > REVERSAL_MAGNITUDE_THRESHOLD):
            reversal_warnings.append(
                f"Large consecutive whole-brain reversal detected: {pair1_from}->{pair1_to} was {wb1:+.1f}%, "
                f"while {pair2_from}->{pair2_to} was {wb2:+.1f}%. Review longitudinal alignment and segmentation consistency."
            )

        # Check hippocampal reversal
        h1 = p1_changes.get("hippocampus", 0.0)
        h2 = p2_changes.get("hippocampus", 0.0)
        if (h1 > REVERSAL_MAGNITUDE_THRESHOLD and h2 < -REVERSAL_MAGNITUDE_THRESHOLD) or \
           (h1 < -REVERSAL_MAGNITUDE_THRESHOLD and h2 > REVERSAL_MAGNITUDE_THRESHOLD):
            reversal_warnings.append(
                f"Large consecutive hippocampal reversal detected: {pair1_from}->{pair1_to} was {h1:+.1f}%, "
                f"while {pair2_from}->{pair2_to} was {h2:+.1f}%."
            )

    return reversal_warnings

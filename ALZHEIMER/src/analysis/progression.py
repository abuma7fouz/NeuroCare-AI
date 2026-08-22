"""
Longitudinal Progression Analysis and Research Structural Change Score.

Calculates:
- Observed percentage volume changes between visits
- Multi-level Longitudinal Quality Control (QC) & Suspicious Shift Detection
- Consecutive Reversal Detection (e.g. sudden expansions followed by contractions)
- Directional deterioration signals & Normalized Research Structural Change Score
- Multi-visit trajectory mapping (consecutive pairs + first-to-last comparison)

CRITICAL MEDICAL & REGULATORY DISCLAIMER:
The Longitudinal Structural Change Score is a project-specific RESEARCH METRIC
summarizing observed MRI structural deviations. It is NOT an Alzheimer's disease
diagnostic probability or clinical severity score.
"""

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.analysis.qc import (
    LongitudinalQCResult,
    detect_multi_visit_reversals,
    evaluate_longitudinal_pair_qc,
)
from src.analysis.volumes import VisitVolumes

logger = logging.getLogger(__name__)

# ============================================================
# Configurable Progression Parameters (Research Baseline)
# ============================================================

PROGRESSION_MODE = "research_baseline"
IS_CLINICALLY_VALIDATED = False

# Configurable weights for combining normalized structural deviation features
PROGRESSION_WEIGHTS = {
    "hippocampus": 1.0 / 3.0,
    "whole_brain": 1.0 / 3.0,
    "ventricles": 1.0 / 3.0,
}

# Reference scale parameters (characteristic annual rates for 1-sigma deviation):
# - Hippocampal atrophy: ~5% is a significant regional reduction
# - Whole-brain parenchymal loss: ~3% is a significant global reduction
# - Ventricular expansion: ~15% is a significant ventricular enlargement
REFERENCE_STATS = {
    "hippocampus": {"mean": 0.0, "std": 5.0, "scale": 5.0},
    "whole_brain": {"mean": 0.0, "std": 3.0, "scale": 3.0},
    "ventricles": {"mean": 0.0, "std": 15.0, "scale": 15.0},
}


@dataclass
class RegionChange:
    """Volume change for a single brain region between two visits."""
    region_name: str
    old_volume_ml: float
    new_volume_ml: float
    absolute_change_ml: float
    percentage_change: float                  # ((new - old) / old) × 100
    annualized_rate_percent: Optional[float]  # None if interval unknown
    interval_years: Optional[float]           # None if dates unavailable


@dataclass
class StructuralDeteriorationResult:
    """Comprehensive auditable output for Research Structural Change Score."""
    raw_changes: Dict[str, float]
    directional_signals: Dict[str, float]
    normalized_signals: Dict[str, float]
    weights: Dict[str, float]
    structural_deterioration_percent: float
    structural_deterioration_level: str
    progression_mode: str = PROGRESSION_MODE
    clinically_validated: bool = IS_CLINICALLY_VALIDATED
    review_required: bool = False
    review_reasons: List[str] = field(default_factory=list)


@dataclass
class ProgressionPair:
    """Progression analysis, QC status, and Research Structural Change Score between two visits."""
    from_visit: str
    to_visit: str
    interval_years: Optional[float]

    hippocampus: RegionChange
    whole_brain: RegionChange
    ventricles: RegionChange
    secondary_regions: Dict[str, RegionChange] = field(default_factory=dict)

    # QC & Interpretation Layer
    qc_status: str = "PASS"  # "PASS", "WARNING", "REVIEW REQUIRED"
    review_required: bool = False
    review_reasons: List[str] = field(default_factory=list)
    suspicious_rois: List[dict] = field(default_factory=list)
    registration_qc: Dict[str, Any] = field(default_factory=dict)

    # Research Structural Change Score
    structural_deterioration_percent: float = 0.0
    structural_deterioration_level: str = "Minimal Structural Change"
    progression_mode: str = PROGRESSION_MODE
    is_clinically_validated: bool = IS_CLINICALLY_VALIDATED
    raw_changes: Dict[str, float] = field(default_factory=dict)
    directional_signals: Dict[str, float] = field(default_factory=dict)
    normalized_signals: Dict[str, float] = field(default_factory=dict)
    weights: Dict[str, float] = field(default_factory=dict)


@dataclass
class ProgressionAnalysis:
    """Complete progression analysis and trajectory for a patient."""
    patient_id: str
    num_visits: int
    consecutive_pairs: List[ProgressionPair]
    first_to_last: Optional[ProgressionPair]
    trajectory_has_unstable_visits: bool = False
    reversal_warnings: List[str] = field(default_factory=list)


def calculate_percentage_change(v_old: float, v_new: float) -> float:
    """
    Calculate raw percentage change.
    Change (%) = ((V_new - V_old) / V_old) × 100
    """
    if v_old <= 0:
        return 0.0
    return ((v_new - v_old) / v_old) * 100.0


def calculate_annualized_rate(
    v_old: float,
    v_new: float,
    interval_years: float,
) -> Optional[float]:
    """
    Calculate annualized volume change rate.
    AnnualizedRate = ((V_new / V_old)^(1/t) - 1) × 100
    """
    if v_old <= 0 or v_new <= 0 or interval_years <= 0:
        return None

    ratio = v_new / v_old
    try:
        annualized = (ratio ** (1.0 / interval_years) - 1.0) * 100.0
        return round(annualized, 4)
    except (ValueError, ZeroDivisionError, OverflowError):
        return None


def get_structural_deterioration_level(score: float, review_required: bool = False) -> str:
    """
    Map Research Structural Change Score (0–100) into project-specific research categories.
    """
    if review_required:
        return "Review Required"

    s = max(0.0, min(100.0, float(score)))
    if s <= 20.0:
        return "Minimal Structural Change"
    elif s <= 40.0:
        return "Mild Structural Change"
    elif s <= 60.0:
        return "Moderate Structural Change"
    elif s <= 80.0:
        return "High Structural Change"
    else:
        return "Very High Structural Change"


def calculate_structural_deterioration(
    hippocampus_pct: float,
    whole_brain_pct: float,
    ventricles_pct: float,
    weights: Optional[Dict[str, float]] = None,
    reference_stats: Optional[Dict[str, Dict[str, float]]] = None,
    qc_review_required: bool = False,
    qc_reasons: Optional[List[str]] = None,
) -> StructuralDeteriorationResult:
    """
    Calculate normalized Research Structural Change Score (0–100%).
    """
    if weights is None:
        weights = PROGRESSION_WEIGHTS.copy()
    if reference_stats is None:
        reference_stats = REFERENCE_STATS.copy()

    raw_changes = {
        "hippocampus": round(float(hippocampus_pct), 4),
        "whole_brain": round(float(whole_brain_pct), 4),
        "ventricles": round(float(ventricles_pct), 4),
    }

    # 1. Directional deterioration signals (strictly non-negative)
    f_hipp = max(0.0, -float(hippocampus_pct))
    f_brain = max(0.0, -float(whole_brain_pct))
    f_vent = max(0.0, float(ventricles_pct))

    directional_signals = {
        "hippocampus": round(f_hipp, 4),
        "whole_brain": round(f_brain, 4),
        "ventricles": round(f_vent, 4),
    }

    # 2. Normalize against reference scales
    scale_h = reference_stats.get("hippocampus", {}).get("scale", 5.0)
    scale_b = reference_stats.get("whole_brain", {}).get("scale", 3.0)
    scale_v = reference_stats.get("ventricles", {}).get("scale", 15.0)

    norm_h = min(100.0, (f_hipp / max(0.1, scale_h)) * 20.0)
    norm_b = min(100.0, (f_brain / max(0.1, scale_b)) * 20.0)
    norm_v = min(100.0, (f_vent / max(0.1, scale_v)) * 20.0)

    normalized_signals = {
        "hippocampus": round(norm_h, 2),
        "whole_brain": round(norm_b, 2),
        "ventricles": round(norm_v, 2),
    }

    # 3. Weighted combination
    w_h = weights.get("hippocampus", 1.0 / 3.0)
    w_b = weights.get("whole_brain", 1.0 / 3.0)
    w_v = weights.get("ventricles", 1.0 / 3.0)
    total_w = w_h + w_b + w_v
    if total_w > 0:
        w_h, w_b, w_v = w_h / total_w, w_b / total_w, w_v / total_w

    combined_score = (w_h * norm_h) + (w_b * norm_b) + (w_v * norm_v)
    final_score = round(float(np.clip(combined_score, 0.0, 100.0)), 1)

    # 4. Diagnostic QA flags
    review_reasons = list(qc_reasons) if qc_reasons else []
    if abs(whole_brain_pct) > 15.0 and not any("whole-brain" in r.lower() for r in review_reasons):
        review_reasons.append(
            f"Suspicious whole-brain volume shift ({whole_brain_pct:+.2f}%); review segmentation alignment."
        )
    if abs(hippocampus_pct) > 25.0 and not any("hippocampal" in r.lower() for r in review_reasons):
        review_reasons.append(
            f"Large hippocampal volume change ({hippocampus_pct:+.2f}%); review segmentation overlay."
        )

    review_required = qc_review_required or len(review_reasons) > 0
    level = get_structural_deterioration_level(final_score, review_required=review_required)

    return StructuralDeteriorationResult(
        raw_changes=raw_changes,
        directional_signals=directional_signals,
        normalized_signals=normalized_signals,
        weights={"hippocampus": round(w_h, 4), "whole_brain": round(w_b, 4), "ventricles": round(w_v, 4)},
        structural_deterioration_percent=final_score,
        structural_deterioration_level=level,
        progression_mode=PROGRESSION_MODE,
        clinically_validated=IS_CLINICALLY_VALIDATED,
        review_required=review_required,
        review_reasons=review_reasons,
    )


def _compute_region_change(
    name: str,
    old_vol_ml: float,
    new_vol_ml: float,
    interval_years: Optional[float],
) -> RegionChange:
    """Compute change metrics for a single region."""
    abs_change = new_vol_ml - old_vol_ml
    pct_change = calculate_percentage_change(old_vol_ml, new_vol_ml)

    ann_rate = None
    if interval_years is not None and interval_years > 0:
        ann_rate = calculate_annualized_rate(old_vol_ml, new_vol_ml, interval_years)

    return RegionChange(
        region_name=name,
        old_volume_ml=round(old_vol_ml, 4),
        new_volume_ml=round(new_vol_ml, 4),
        absolute_change_ml=round(abs_change, 4),
        percentage_change=round(pct_change, 4),
        annualized_rate_percent=ann_rate,
        interval_years=interval_years,
    )


def analyze_progression_pair(
    old_volumes: VisitVolumes,
    new_volumes: VisitVolumes,
    interval_years: Optional[float] = None,
    registration_metadata: Optional[Dict[str, Any]] = None,
) -> ProgressionPair:
    """
    Analyze progression and compute Longitudinal QC and Research Structural Change Score between two visits.
    """
    # Primary regions
    hipp = _compute_region_change(
        "Hippocampus",
        old_volumes.hippocampus.volume_ml,
        new_volumes.hippocampus.volume_ml,
        interval_years,
    )
    brain = _compute_region_change(
        "Whole Brain",
        old_volumes.whole_brain.volume_ml,
        new_volumes.whole_brain.volume_ml,
        interval_years,
    )
    vent = _compute_region_change(
        "Ventricles",
        old_volumes.ventricles.volume_ml,
        new_volumes.ventricles.volume_ml,
        interval_years,
    )

    # Secondary regions
    secondary = {}
    common_rois = set(old_volumes.secondary_rois.keys()) & set(
        new_volumes.secondary_rois.keys()
    )
    for roi_name in sorted(common_rois):
        old_v = old_volumes.secondary_rois[roi_name].volume_ml
        new_v = new_volumes.secondary_rois[roi_name].volume_ml
        secondary[roi_name] = _compute_region_change(
            roi_name, old_v, new_v, interval_years
        )

    # 1. Evaluate Longitudinal QC Layer
    qc_result = evaluate_longitudinal_pair_qc(
        old_volumes=old_volumes,
        new_volumes=new_volumes,
        registration_metadata=registration_metadata,
    )

    # 2. Calculate Research Structural Change Score
    det_res = calculate_structural_deterioration(
        hippocampus_pct=hipp.percentage_change,
        whole_brain_pct=brain.percentage_change,
        ventricles_pct=vent.percentage_change,
        qc_review_required=qc_result.review_required,
        qc_reasons=qc_result.reasons,
    )

    # Convert suspicious ROIs to dict
    susp_dicts = [
        {
            "roi_name": sr.roi_name,
            "old_volume_ml": sr.old_volume_ml,
            "new_volume_ml": sr.new_volume_ml,
            "percentage_change": sr.percentage_change,
            "qc_status": sr.qc_status,
            "reason": sr.reason,
        }
        for sr in qc_result.suspicious_rois
    ]

    pair = ProgressionPair(
        from_visit=old_volumes.visit_id,
        to_visit=new_volumes.visit_id,
        interval_years=interval_years,
        hippocampus=hipp,
        whole_brain=brain,
        ventricles=vent,
        secondary_regions=secondary,
        qc_status=qc_result.qc_status,
        review_required=det_res.review_required,
        review_reasons=det_res.review_reasons,
        suspicious_rois=susp_dicts,
        registration_qc=qc_result.registration_qc,
        structural_deterioration_percent=det_res.structural_deterioration_percent,
        structural_deterioration_level=det_res.structural_deterioration_level,
        progression_mode=det_res.progression_mode,
        is_clinically_validated=det_res.clinically_validated,
        raw_changes=det_res.raw_changes,
        directional_signals=det_res.directional_signals,
        normalized_signals=det_res.normalized_signals,
        weights=det_res.weights,
    )

    logger.info(
        f"Progression {old_volumes.visit_id}→{new_volumes.visit_id}: "
        f"Score={det_res.structural_deterioration_percent}% ({det_res.structural_deterioration_level}), "
        f"QC={qc_result.qc_status}, "
        f"hippo={hipp.percentage_change:+.2f}%, "
        f"brain={brain.percentage_change:+.2f}%, "
        f"vent={vent.percentage_change:+.2f}%"
    )

    return pair


def analyze_patient_progression(
    patient_id: str,
    visit_volumes: List[VisitVolumes],
    visit_dates: Optional[Dict[str, str]] = None,
    registration_results: Optional[Dict[str, dict]] = None,
) -> ProgressionAnalysis:
    """
    Analyze progression across all visits for a patient with multi-visit reversal detection.
    """
    if len(visit_volumes) < 2:
        return ProgressionAnalysis(
            patient_id=patient_id,
            num_visits=len(visit_volumes),
            consecutive_pairs=[],
            first_to_last=None,
        )

    def _get_interval(from_id: str, to_id: str) -> Optional[float]:
        if visit_dates is None:
            return None
        d1 = visit_dates.get(from_id)
        d2 = visit_dates.get(to_id)
        if d1 is None or d2 is None:
            return None
        try:
            from datetime import datetime
            dt1 = datetime.fromisoformat(d1)
            dt2 = datetime.fromisoformat(d2)
            delta = (dt2 - dt1).days / 365.25
            return round(delta, 4) if delta > 0 else None
        except (ValueError, TypeError):
            return None

    # 1. Analyze Consecutive Pairs
    consecutive = []
    pairs_for_reversals = []

    for i in range(len(visit_volumes) - 1):
        old_v = visit_volumes[i]
        new_v = visit_volumes[i + 1]
        pair_key = f"{old_v.visit_id}_to_{new_v.visit_id}"
        reg_meta = None
        if registration_results and pair_key in registration_results:
            reg_meta = registration_results[pair_key].get("metadata")

        interval = _get_interval(old_v.visit_id, new_v.visit_id)
        pair = analyze_progression_pair(old_v, new_v, interval, registration_metadata=reg_meta)
        consecutive.append(pair)

        pairs_for_reversals.append((
            old_v.visit_id,
            new_v.visit_id,
            {
                "whole_brain": pair.whole_brain.percentage_change,
                "hippocampus": pair.hippocampus.percentage_change,
                "ventricles": pair.ventricles.percentage_change,
            },
        ))

    # 2. Check Multi-Visit Consecutive Reversals
    reversal_warnings = detect_multi_visit_reversals(pairs_for_reversals)
    has_unstable_visits = any(p.review_required for p in consecutive)

    if reversal_warnings:
        has_unstable_visits = True
        for p in consecutive:
            for rw in reversal_warnings:
                if rw not in p.review_reasons:
                    p.review_reasons.append(rw)
            p.review_required = True
            p.qc_status = "REVIEW REQUIRED"
            p.structural_deterioration_level = "Review Required"

    # 3. Analyze First-to-Last Comparison (Overall Trajectory)
    first_to_last = None
    if len(visit_volumes) >= 2:
        first_v = visit_volumes[0]
        last_v = visit_volumes[-1]
        pair_key = f"{first_v.visit_id}_to_{last_v.visit_id}"
        reg_meta = None
        if registration_results and pair_key in registration_results:
            reg_meta = registration_results[pair_key].get("metadata")

        interval = _get_interval(first_v.visit_id, last_v.visit_id)
        first_to_last = analyze_progression_pair(first_v, last_v, interval, registration_metadata=reg_meta)

    return ProgressionAnalysis(
        patient_id=patient_id,
        num_visits=len(visit_volumes),
        consecutive_pairs=consecutive,
        first_to_last=first_to_last,
        trajectory_has_unstable_visits=has_unstable_visits,
        reversal_warnings=reversal_warnings,
    )


def region_change_to_dict(rc: RegionChange) -> dict:
    """Serialize RegionChange to dict."""
    d = {
        "region": rc.region_name,
        "old_volume_ml": rc.old_volume_ml,
        "new_volume_ml": rc.new_volume_ml,
        "absolute_change_ml": rc.absolute_change_ml,
        "percentage_change": rc.percentage_change,
    }
    if rc.annualized_rate_percent is not None:
        d["annualized_rate_percent"] = rc.annualized_rate_percent
    if rc.interval_years is not None:
        d["interval_years"] = rc.interval_years
    return d


def progression_pair_to_dict(pair: ProgressionPair) -> dict:
    """
    Serialize ProgressionPair to dict with exact auditable intermediate fields.
    """
    d = {
        "from_visit": pair.from_visit,
        "to_visit": pair.to_visit,
        "interval_years": pair.interval_years,
        "qc_status": pair.qc_status,
        "review_required": pair.review_required,
        "review_reasons": pair.review_reasons,
        "suspicious_rois": pair.suspicious_rois,
        "registration_qc": pair.registration_qc,
        "hippocampus_change_percent": pair.hippocampus.percentage_change,
        "whole_brain_change_percent": pair.whole_brain.percentage_change,
        "ventricular_change_percent": pair.ventricles.percentage_change,
        "hippocampus_annualized_rate": pair.hippocampus.annualized_rate_percent,
        "whole_brain_annualized_rate": pair.whole_brain.annualized_rate_percent,
        "ventricular_annualized_rate": pair.ventricles.annualized_rate_percent,
        "structural_deterioration_percent": pair.structural_deterioration_percent,
        "structural_deterioration_level": pair.structural_deterioration_level,
        "raw_changes": pair.raw_changes,
        "directional_signals": pair.directional_signals,
        "normalized_signals": pair.normalized_signals,
        "weights": pair.weights,
        "progression_mode": pair.progression_mode,
        "clinically_validated": pair.is_clinically_validated,
        "hippocampus": region_change_to_dict(pair.hippocampus),
        "whole_brain": region_change_to_dict(pair.whole_brain),
        "ventricles": region_change_to_dict(pair.ventricles),
    }
    if pair.secondary_regions:
        d["secondary_regions"] = {
            name: region_change_to_dict(rc)
            for name, rc in pair.secondary_regions.items()
        }
    return d


def progression_to_dict(prog: ProgressionAnalysis) -> dict:
    """Serialize complete ProgressionAnalysis to dict."""
    return {
        "patient_id": prog.patient_id,
        "num_visits": prog.num_visits,
        "trajectory_has_unstable_visits": prog.trajectory_has_unstable_visits,
        "reversal_warnings": prog.reversal_warnings,
        "consecutive": [progression_pair_to_dict(p) for p in prog.consecutive_pairs],
        "first_to_last": progression_pair_to_dict(prog.first_to_last) if prog.first_to_last else None,
    }

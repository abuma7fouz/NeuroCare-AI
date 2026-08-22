"""
Comprehensive Acceptance, Longitudinal QC & Model Integrity Test Suite.

Verifies:
1. Model weights integrity (SHA-256 checksum check on model.pt)
2. Normal small longitudinal change (PASS, Minimal Structural Change)
3. Large whole-brain increase (>+15% triggers REVIEW REQUIRED)
4. Large whole-brain decrease (<-15% triggers REVIEW REQUIRED)
5. Consecutive reversal (+34% then -26% triggers reversal warning & REVIEW REQUIRED)
6. Missing registration metric (returns "QC metric unavailable" cleanly)
7. Missing ROI handling
8. Empty segmentation detection
9. Invalid label values detection
10. First-to-last comparison across 3+ visits
11. Multi-visit trajectory instability flag
12. Review Required logic & non-diagnostic safety
13. Research structural score calculation
14. Label mapping integrity (133 labels, Whole Brain = 126 labels)
15. Brain-mask constraint & conservative hippocampal filtering
16. Native voxel spacing strictly used for primary volumes
17. Patient history serialization & complete JSON intermediate values
18. Real workspace OASIS dataset discovery
"""

import hashlib
import json
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from src.analysis.history import build_patient_history, save_patient_history
from src.analysis.progression import (
    ProgressionAnalysis,
    ProgressionPair,
    analyze_patient_progression,
    analyze_progression_pair,
    calculate_annualized_rate,
    calculate_percentage_change,
    calculate_structural_deterioration,
    get_structural_deterioration_level,
    progression_pair_to_dict,
)
from src.analysis.qc import (
    check_segmentation_validity,
    compute_image_similarity,
    detect_multi_visit_reversals,
    evaluate_longitudinal_pair_qc,
)
from src.analysis.volumes import (
    VisitVolumes,
    VolumeResult,
    audit_roi_volume,
    calculate_volumes,
    volumes_to_dict,
)
from src.config import MODEL_PATH
from src.io.loader import discover_patient_visits, load_mri
from src.preprocessing.validation import validate_mri_data, validate_segmentation
from src.segmentation.extractor import extract_rois, get_roi_mask
from src.segmentation.labels import (
    ALL_ROIS,
    HIPPOCAMPUS_LABELS,
    LABEL_MAP,
    NUM_LABELS,
    PRIMARY_ROIS,
    SECONDARY_ROIS,
    VENTRICLE_LABELS,
    WHOLE_BRAIN_LABEL_IDS,
    validate_label_map,
)
from src.segmentation.quality import (
    apply_brain_mask_constraint,
    evaluate_segmentation_quality,
    generate_intracranial_mask,
    postprocess_hippocampal_structures,
    validate_and_postprocess_segmentation,
)

# Reference SHA-256 hash of UNesT model weights
EXPECTED_MODEL_SHA256 = "79a52ccd77bc35d05410f39788a1b063af3eb3b809b42241335c18aed27ec422"


def _create_mock_volumes(visit_id: str, hipp_ml: float, brain_ml: float, vent_ml: float) -> VisitVolumes:
    """Helper to create mock VisitVolumes object."""
    return VisitVolumes(
        visit_id=visit_id,
        voxel_spacing=(1.0, 1.0, 1.25),
        voxel_volume_mm3=1.25,
        measurement_space="native",
        hippocampus=VolumeResult("Hippocampus", int(hipp_ml * 800), hipp_ml * 1000, hipp_ml),
        ventricles=VolumeResult("Ventricles", int(vent_ml * 800), vent_ml * 1000, vent_ml),
        whole_brain=VolumeResult("Whole Brain", int(brain_ml * 800), brain_ml * 1000, brain_ml),
    )


# ============================================================
# 1. Model Weights Integrity Check (CRITICAL HARD CONSTRAINT)
# ============================================================

def test_model_weights_are_strictly_unchanged():
    """Verify that UNesT model.pt exists and its SHA-256 checksum is 100% untouched."""
    assert MODEL_PATH.exists(), f"Model weights file missing at {MODEL_PATH}"
    with open(MODEL_PATH, "rb") as f:
        file_hash = hashlib.sha256(f.read()).hexdigest()
    assert file_hash == EXPECTED_MODEL_SHA256, (
        f"CRITICAL: Model weights hash mismatch! Expected {EXPECTED_MODEL_SHA256}, got {file_hash}"
    )


# ============================================================
# 2. Section 14 Regression Tests (12 Required Tests)
# ============================================================

def test_1_normal_small_longitudinal_change():
    """Verify that normal small longitudinal change produces PASS and Minimal Structural Change."""
    v1 = _create_mock_volumes("MR1", 7.0, 1400.0, 50.0)
    v2 = _create_mock_volumes("MR2", 6.86, 1386.0, 51.5)  # -2% hipp, -1% brain, +3% vent

    pair = analyze_progression_pair(v1, v2)
    assert pair.qc_status == "PASS"
    assert pair.review_required is False
    assert pair.structural_deterioration_level == "Minimal Structural Change"
    assert pair.structural_deterioration_percent < 20.0


def test_2_large_whole_brain_increase():
    """Verify that large whole-brain expansion (>+15%) triggers REVIEW REQUIRED."""
    v1 = _create_mock_volumes("MR1", 6.40, 1342.55, 65.39)
    v2 = _create_mock_volumes("MR2", 7.58, 1807.18, 105.64)  # +34.6% brain

    pair = analyze_progression_pair(v1, v2)
    assert pair.qc_status == "REVIEW REQUIRED"
    assert pair.review_required is True
    assert pair.structural_deterioration_level == "Review Required"
    assert any("whole-brain" in r.lower() for r in pair.review_reasons)


def test_3_large_whole_brain_decrease():
    """Verify that large whole-brain contraction (<-15%) triggers REVIEW REQUIRED."""
    v1 = _create_mock_volumes("MR2", 7.58, 1807.18, 105.64)
    v2 = _create_mock_volumes("MR3", 6.07, 1330.09, 78.83)  # -26.4% brain

    pair = analyze_progression_pair(v1, v2)
    assert pair.qc_status == "REVIEW REQUIRED"
    assert pair.review_required is True
    assert pair.structural_deterioration_level == "Review Required"
    assert any("whole-brain" in r.lower() for r in pair.review_reasons)


def test_4_consecutive_reversal():
    """Verify that consecutive reversals (e.g. +34% then -26%) trigger reversal warning & REVIEW REQUIRED."""
    v1 = _create_mock_volumes("MR1", 6.40, 1342.55, 65.39)
    v2 = _create_mock_volumes("MR2", 7.58, 1807.18, 105.64)  # MR1->MR2: +34.6%
    v3 = _create_mock_volumes("MR3", 6.07, 1330.09, 78.83)   # MR2->MR3: -26.4%

    prog = analyze_patient_progression("OAS2_0002", [v1, v2, v3])
    assert prog.trajectory_has_unstable_visits is True
    assert len(prog.reversal_warnings) > 0
    assert any("reversal" in w.lower() for w in prog.reversal_warnings)
    # Both consecutive pairs must be flagged Review Required
    assert prog.consecutive_pairs[0].review_required is True
    assert prog.consecutive_pairs[1].review_required is True


def test_5_missing_registration_metric():
    """Verify that missing registration metric returns 'QC metric unavailable' cleanly."""
    sim = compute_image_similarity(np.zeros((10, 10, 10)), np.zeros((10, 10, 10)))
    assert sim["status"] == "QC metric unavailable"

    v1 = _create_mock_volumes("MR1", 7.0, 1400.0, 50.0)
    v2 = _create_mock_volumes("MR2", 6.9, 1390.0, 51.0)
    # Pass None registration metadata
    pair = analyze_progression_pair(v1, v2, registration_metadata=None)
    assert pair.registration_qc["backend"] == "QC metric unavailable"
    assert pair.registration_qc["similarity"] == "QC metric unavailable"


def test_6_missing_roi():
    """Verify that extraction and volume calculation handle missing ROIs cleanly."""
    # Segmentation containing only label 0
    seg = np.zeros((30, 30, 30), dtype=np.int16)
    ext = extract_rois(seg)
    vols = calculate_volumes(ext, (1.0, 1.0, 1.0), "MR1")
    assert vols.hippocampus.volume_ml == 0.0
    assert vols.whole_brain.volume_ml == 0.0
    assert vols.ventricles.volume_ml == 0.0


def test_7_empty_segmentation():
    """Verify that check_segmentation_validity detects empty or invalid segmentation."""
    res_empty = check_segmentation_validity(np.array([]))
    assert res_empty["valid"] is False
    assert res_empty["status"] == "FAIL"

    res_none = check_segmentation_validity(None)
    assert res_none["valid"] is False


def test_8_invalid_label_values():
    """Verify that check_segmentation_validity detects out-of-range labels."""
    seg = np.zeros((20, 20, 20), dtype=np.int16)
    seg[5, 5, 5] = 999  # Invalid out of range label > 132
    res = check_segmentation_validity(seg, expected_max_label=132)
    assert res["valid"] is False
    assert any("out of range" in iss for iss in res["issues"])


def test_9_first_to_last_comparison():
    """Verify first-to-last comparison across 3 visits."""
    v1 = _create_mock_volumes("MR1", 6.40, 1342.55, 65.39)
    v2 = _create_mock_volumes("MR2", 7.58, 1807.18, 105.64)
    v3 = _create_mock_volumes("MR3", 6.07, 1330.09, 78.83)

    prog = analyze_patient_progression("OAS2_0002", [v1, v2, v3])
    assert prog.first_to_last is not None
    assert prog.first_to_last.from_visit == "MR1"
    assert prog.first_to_last.to_visit == "MR3"
    # MR1 -> MR3 whole brain change is -0.93%, hippocampus -5.14%, ventricles +20.55%
    assert pytest.approx(prog.first_to_last.whole_brain.percentage_change, 0.01) == -0.93
    assert pytest.approx(prog.first_to_last.hippocampus.percentage_change, 0.01) == -5.14
    assert prog.first_to_last.structural_deterioration_level == "Minimal Structural Change"


def test_10_multi_visit_trajectory():
    """Verify multi-visit trajectory handles 3+ visits."""
    v1 = _create_mock_volumes("MR1", 8.0, 1400.0, 40.0)
    v2 = _create_mock_volumes("MR2", 7.8, 1380.0, 42.0)
    v3 = _create_mock_volumes("MR3", 7.6, 1360.0, 44.0)

    prog = analyze_patient_progression("PATIENT_3V", [v1, v2, v3])
    assert prog.num_visits == 3
    assert len(prog.consecutive_pairs) == 2
    assert prog.first_to_last is not None
    assert prog.trajectory_has_unstable_visits is False


def test_11_review_required_logic():
    """Verify Review Required logic triggers on suspicious jumps without making diagnostic claims."""
    res = calculate_structural_deterioration(+18.44, +34.61, +61.54)
    assert res.review_required is True
    assert res.structural_deterioration_level == "Review Required"
    assert len(res.review_reasons) >= 1
    assert "alzheimer" not in res.structural_deterioration_level.lower()


def test_12_research_structural_score_calculation():
    """Verify mathematical calculation of normalized research structural score."""
    # Case with atrophy: hipp = -10% (2-sigma = 40%), brain = -3% (1-sigma = 20%), vent = +15% (1-sigma = 20%)
    res = calculate_structural_deterioration(-10.0, -3.0, +15.0)
    assert pytest.approx(res.directional_signals["hippocampus"], 0.01) == 10.0
    assert pytest.approx(res.directional_signals["whole_brain"], 0.01) == 3.0
    assert pytest.approx(res.directional_signals["ventricles"], 0.01) == 15.0
    # Average: (40 + 20 + 20) / 3 = 26.67% -> 26.7%
    assert pytest.approx(res.structural_deterioration_percent, 0.1) == 26.7
    assert res.structural_deterioration_level == "Mild Structural Change"


# ============================================================
# 3. Existing Verification Tests
# ============================================================

def test_label_map_integrity():
    """Verify official 133-label mapping correctness."""
    assert validate_label_map() is True
    assert len(LABEL_MAP) == 133
    assert LABEL_MAP[0] == "background"
    assert LABEL_MAP[16] == "Right-Hippocampus"
    assert LABEL_MAP[17] == "Left-Hippocampus"
    assert LABEL_MAP[20] == "Right-Lateral-Ventricle"
    assert LABEL_MAP[21] == "Left-Lateral-Ventricle"


def test_whole_brain_labels_definition():
    """Verify that whole brain explicitly includes 126 brain-tissue labels without background/ventricles."""
    assert 0 not in WHOLE_BRAIN_LABEL_IDS
    assert 1 not in WHOLE_BRAIN_LABEL_IDS
    assert 2 not in WHOLE_BRAIN_LABEL_IDS
    assert 18 not in WHOLE_BRAIN_LABEL_IDS
    assert 19 not in WHOLE_BRAIN_LABEL_IDS
    assert 20 not in WHOLE_BRAIN_LABEL_IDS
    assert 21 not in WHOLE_BRAIN_LABEL_IDS
    assert 16 in WHOLE_BRAIN_LABEL_IDS
    assert 17 in WHOLE_BRAIN_LABEL_IDS
    assert len(WHOLE_BRAIN_LABEL_IDS) == 126


def test_brain_mask_constraint_removes_extracranial_labels():
    """Verify that intracranial mask constraint zeros out spurious extracranial labels."""
    mri_data = np.zeros((60, 60, 60), dtype=np.float32)
    mri_data[15:45, 15:45, 15:45] = 200.0

    brain_mask = generate_intracranial_mask(mri_data, spacing=(1.0, 1.0, 1.0))
    assert bool(brain_mask[30, 30, 30]) is True
    assert bool(brain_mask[5, 5, 5]) is False

    seg_raw = np.zeros((60, 60, 60), dtype=np.int16)
    seg_raw[30, 30, 30] = 17
    seg_raw[5, 5, 5] = 17

    seg_constrained, rem = apply_brain_mask_constraint(seg_raw, brain_mask)
    assert seg_constrained[30, 30, 30] == 17
    assert seg_constrained[5, 5, 5] == 0
    assert rem == 1


def test_hippocampal_postprocessing_is_deterministic_and_preserves_core():
    """Verify that conservative connected component filtering preserves core and removes distant speckles."""
    seg = np.zeros((60, 60, 60), dtype=np.int16)
    seg[25:35, 25:35, 25:35] = 17
    seg[5:8, 5:8, 5:8] = 17

    seg_clean, stats = postprocess_hippocampal_structures(seg, spacing=(1.0, 1.0, 1.0), min_component_voxels=50)
    assert seg_clean[30, 30, 30] == 17
    assert stats.validated_voxels_17 == 1000
    assert seg_clean[6, 6, 6] == 0
    assert stats.removed_voxels == 27


def test_native_voxel_spacing_used_for_primary_volume():
    """Test that native voxel spacing is strictly used for primary volume calculation."""
    seg = np.zeros((50, 50, 50), dtype=np.int16)
    seg[10:20, 10:20, 0] = 16  # 100 voxels

    extraction = extract_rois(seg)
    native_spacing = (1.0, 1.0, 1.25)
    vols = calculate_volumes(extraction, native_spacing, visit_id="MR1", measurement_space="native")
    assert vols.measurement_space == "native"
    assert pytest.approx(vols.hippocampus.volume_ml, 0.0001) == 0.125


def test_strict_non_diagnostic_verification():
    """Verify that the system contains no diagnostic Alzheimer percentage fields."""
    v1 = _create_mock_volumes("MR1", 8.0, 1500.0, 37.5)
    history = build_patient_history("OAS2_0001", [v1])
    h_dict = volumes_to_dict(v1)

    assert "alzheimer_probability" not in h_dict
    assert "alzheimer_severity" not in h_dict
    assert "alzheimer_percentage" not in h_dict
    assert "diagnosis" not in h_dict
    assert "not" in history.disclaimer.lower() and "diagnostic" in history.disclaimer.lower()


def test_oasis_dataset_discovery():
    """Verify auto-discovery of visits on workspace OASIS dataset."""
    oasis_root = Path("OASIS_UNEST_DATA")
    if not oasis_root.exists():
        pytest.skip("OASIS_UNEST_DATA not found in workspace")

    patient_2 = oasis_root / "OAS2_0002"
    if patient_2.exists():
        visits = discover_patient_visits(patient_2)
        assert len(visits) == 3
        assert visits[0]["visit_id"] == "MR1"
        assert visits[1]["visit_id"] == "MR2"
        assert visits[2]["visit_id"] == "MR3"

"""Tests for single-slice and patient-level inference with real patient data."""

import pytest

from src.analysis.patient_analysis import PatientAnalyzer, compute_demo_metrics
from src.analysis.slice_analysis import analyze_slice_prediction
from src.config import DATASET_DIR, DEFAULT_THRESHOLD, DEVICE, MODEL_DIR
from src.data.dataset import DatasetManager
from src.model.model_loader import load_model


@pytest.fixture(scope="module")
def model_and_dataset():
    model = load_model(model_dir=MODEL_DIR, device=DEVICE)
    dataset_mgr = DatasetManager(dataset_dir=DATASET_DIR)
    return model, dataset_mgr


def test_single_slice_analysis(model_and_dataset):
    """Test slice-level inference and structured analysis on Patient 092 Slice 20."""
    model, dataset_mgr = model_and_dataset
    p92 = dataset_mgr.get_patient("092")
    slab20 = p92.build_slice_slab(20)

    raw_out = model.predict_slice(slab20, return_segmentation=True)
    res = analyze_slice_prediction(
        patient_id="092",
        slice_number=20,
        probabilities=raw_out["slice_classification"],
        logits=raw_out["slice_logits"],
        slice_data=p92.get_slice(20),
        segmentation_map=raw_out.get("segmentation"),
        threshold=DEFAULT_THRESHOLD,
    )

    assert res.patient_id == "092"
    assert res.slice_number == 20
    assert "Intraparenchymal" in res.predictions
    assert "Any Hemorrhage" in res.predictions
    assert res.confidence > 0.40  # Positive slice on 092
    assert res.dominant_subtype_display == "Intraparenchymal"
    assert res.has_ground_truth_mask is True


def test_patient_level_analysis_normal_vs_positive(model_and_dataset):
    """Test patient-level aggregation on normal (125) vs positive (092) patients."""
    model, dataset_mgr = model_and_dataset
    analyzer = PatientAnalyzer(model)

    # Positive case: Patient 092
    p92 = dataset_mgr.get_patient("092")
    res92 = analyzer.analyze_patient(p92, threshold=DEFAULT_THRESHOLD)
    assert res92.is_patient_positive_predicted is True
    assert res92.predicted_positive_slices_count > 0
    assert res92.patient_any_hemorrhage_prob > 0.50
    assert "Intraparenchymal" in res92.dominant_predicted_subtype_display

    # Normal control: Patient 125
    p125 = dataset_mgr.get_patient("125")
    res125 = analyzer.analyze_patient(p125, threshold=DEFAULT_THRESHOLD)
    assert res125.is_patient_positive_predicted is False
    assert res125.predicted_positive_slices_count == 0
    assert res125.patient_any_hemorrhage_prob < 0.20
    assert res125.dominant_predicted_subtype_display == "No Hemorrhage Detected"


def test_demo_metrics_computation():
    """Verify demo metric calculations."""
    y_true = [1, 1, 0, 0, 1]
    y_pred = [1, 0, 0, 1, 1]
    metrics = compute_demo_metrics(y_true, y_pred)
    assert metrics["TP"] == 2
    assert metrics["TN"] == 1
    assert metrics["FP"] == 1
    assert metrics["FN"] == 1
    assert metrics["total_samples"] == 5
    assert metrics["accuracy"] == 0.6
    assert metrics["disclaimer"] == "Demo / dataset-level evaluation only"

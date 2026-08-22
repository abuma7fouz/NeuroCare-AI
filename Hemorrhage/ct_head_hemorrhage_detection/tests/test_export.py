"""Tests for JSON and CSV result export."""

import csv
import json
from pathlib import Path
import pytest

from src.analysis.exporter import export_patient_json, export_patient_predictions_csv
from src.analysis.patient_analysis import PatientAnalyzer
from src.config import DATASET_DIR, DEFAULT_THRESHOLD, DEVICE, MODEL_DIR
from src.data.dataset import DatasetManager
from src.model.model_loader import load_model


def test_export_json_and_csv(tmp_path):
    """Verify exporting patient results to JSON and CSV formats."""
    model = load_model(model_dir=MODEL_DIR, device=DEVICE)
    dataset_mgr = DatasetManager(dataset_dir=DATASET_DIR)
    p92 = dataset_mgr.get_patient("092")

    analyzer = PatientAnalyzer(model)
    res = analyzer.analyze_patient(p92, threshold=DEFAULT_THRESHOLD)

    json_file = tmp_path / "patient_092_results.json"
    csv_file = tmp_path / "patient_092_predictions.csv"

    # Export JSON
    json_str = export_patient_json(res, output_path=json_file)
    assert json_file.is_file()
    parsed = json.loads(json_str)
    assert parsed["patient_id"] == "092"
    assert parsed["num_slices"] == 31
    assert "patient_level_summary" in parsed
    assert "predictions" in parsed
    assert len(parsed["predictions"]) == 31

    # Export CSV
    csv_str = export_patient_predictions_csv(res, output_path=csv_file)
    assert csv_file.is_file()

    # Verify CSV content
    with open(csv_file, "r", encoding="utf-8") as f:
        reader = list(csv.DictReader(f))
    assert len(reader) == 31
    assert "patient_id" in reader[0]
    assert "slice_number" in reader[0]
    assert "confidence_any" in reader[0]
    assert "prob_intraparenchymal" in reader[0]

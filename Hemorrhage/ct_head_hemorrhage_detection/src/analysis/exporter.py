"""Export utilities for patient results in JSON and CSV formats."""

from __future__ import annotations

import csv
import io
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from src.analysis.patient_analysis import PatientAnalysisResult
from src.model.labels import CLASS_NAMES, DISPLAY_NAMES, LABEL_TO_DISPLAY

logger = logging.getLogger(__name__)


def export_patient_json(
    analysis_result: PatientAnalysisResult,
    output_path: Optional[Union[str, Path]] = None,
) -> str:
    """Export PatientAnalysisResult to structured JSON string or file."""
    data = analysis_result.to_dict()
    json_str = json.dumps(data, indent=2)

    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w", encoding="utf-8") as f:
            f.write(json_str)
        logger.info(f"Saved patient results JSON to {out_p}")

    return json_str


def get_patient_prediction_rows(analysis_result: PatientAnalysisResult) -> list[dict[str, Any]]:
    """Convert slice predictions and ground truth to a list of structured row dictionaries."""
    rows: list[dict[str, Any]] = []
    for s in analysis_result.slice_results:
        row: dict[str, Any] = {
            "patient_id": s.patient_id,
            "slice_number": s.slice_number,
            "confidence_any": round(s.confidence, 4),
            "is_positive_predicted": int(s.is_positive_predicted),
        }
        # Probabilities
        for c in CLASS_NAMES:
            disp = LABEL_TO_DISPLAY[c]
            row[f"prob_{disp.lower().replace(' ', '_')}"] = round(s.raw_probabilities.get(c, 0.0), 4)

        # Ground truth
        if s.ground_truth is not None:
            row["gt_any_hemorrhage"] = s.ground_truth.get("any", 0)
            for c in CLASS_NAMES:
                if c != "any":
                    disp = LABEL_TO_DISPLAY[c]
                    row[f"gt_{disp.lower().replace(' ', '_')}"] = s.ground_truth.get(c, 0)
        else:
            row["gt_any_hemorrhage"] = None

        row["predicted_labels"] = "|".join(s.predicted_display_labels) if s.predicted_display_labels else "None"
        row["has_gt_mask"] = int(s.has_ground_truth_mask)
        rows.append(row)
    return rows


def export_patient_predictions_csv(
    analysis_result: PatientAnalysisResult,
    output_path: Optional[Union[str, Path]] = None,
) -> str:
    """Export slice-by-slice predictions and ground truth to CSV string or file."""
    rows = get_patient_prediction_rows(analysis_result)
    if not rows:
        return ""

    fieldnames = list(rows[0].keys())
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)
    csv_str = output.getvalue()

    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w", newline="", encoding="utf-8") as f:
            f.write(csv_str)
        logger.info(f"Saved slice predictions CSV to {out_p}")

    return csv_str

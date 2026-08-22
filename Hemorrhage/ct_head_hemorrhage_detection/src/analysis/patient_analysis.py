"""Patient-level inference aggregation, series statistics, and demo evaluation metrics."""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from src.analysis.slice_analysis import SliceAnalysisResult, analyze_slice_prediction
from src.config import DEFAULT_BATCH_SIZE, DEFAULT_THRESHOLD
from src.data.dataset import PatientData
from src.model.labels import (
    CLASS_NAMES,
    DISPLAY_NAMES,
    LABEL_TO_DISPLAY,
    SUBTYPES,
    map_model_to_display,
)
from src.model.model_adapter import HemorrhageModelAdapter

logger = logging.getLogger(__name__)


def compute_demo_metrics(
    y_true: list[int],
    y_pred: list[int],
) -> dict[str, Any]:
    """Compute basic classification metrics (TP, FP, FN, TN, precision, recall, F1, accuracy).

    Note: These are demo / dataset-level evaluation metrics only, not clinical validation metrics.
    """
    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 1)
    tn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 0)
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 1)
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 0)

    total = len(y_true)
    accuracy = (tp + tn) / total if total > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "total_samples": total,
        "disclaimer": "Demo / dataset-level evaluation only",
    }


@dataclass
class PatientAnalysisResult:
    """Comprehensive patient-level analysis result."""

    patient_id: str
    num_slices: int
    threshold: float
    slice_results: list[SliceAnalysisResult]
    series_predictions: dict[str, float]          # display names ('Any Hemorrhage': 0.88, ...)
    raw_series_probabilities: dict[str, float]   # canonical keys ('any': 0.88, ...)
    max_probabilities_per_type: dict[str, float] # canonical keys
    max_probabilities_display: dict[str, float]  # display keys
    predicted_positive_slices_count: int
    ground_truth_positive_slices_count: int
    patient_any_hemorrhage_prob: float
    patient_prob_calculation_method: str
    is_patient_positive_predicted: bool
    is_patient_positive_ground_truth: bool
    dominant_predicted_subtype: str
    dominant_predicted_subtype_display: str
    suspicious_slice_numbers: list[int]
    most_suspicious_slice_number: int
    most_suspicious_confidence: float
    sequence_attention: Optional[np.ndarray] = None
    demo_metrics: dict[str, Any] = field(default_factory=dict)

    @property
    def max_probability_per_type(self) -> dict[str, float]:
        """Compatibility property for canonical max probabilities per type."""
        return self.max_probabilities_per_type

    @property
    def dominant_subtype(self) -> str:
        """Compatibility property for canonical dominant subtype."""
        return self.dominant_predicted_subtype

    @property
    def dominant_subtype_display(self) -> str:
        """Compatibility property for dominant subtype display string."""
        return self.dominant_predicted_subtype_display

    def get_slice_result(self, slice_number: int) -> Optional[SliceAnalysisResult]:
        """Get structured inference result for a specific slice number."""
        for s in self.slice_results:
            if s.slice_number == slice_number:
                return s
        return None

    def to_dict(self) -> dict[str, Any]:
        """Serialize patient results cleanly for JSON export."""
        return {
            "patient_id": self.patient_id,
            "num_slices": self.num_slices,
            "threshold_applied": self.threshold,
            "patient_level_summary": {
                "patient_any_hemorrhage_probability": round(self.patient_any_hemorrhage_prob, 4),
                "calculation_method": self.patient_prob_calculation_method,
                "is_positive_predicted": self.is_patient_positive_predicted,
                "is_positive_ground_truth": self.is_patient_positive_ground_truth,
                "dominant_predicted_subtype": self.dominant_predicted_subtype_display,
                "most_suspicious_slice": self.most_suspicious_slice_number,
                "most_suspicious_confidence": round(self.most_suspicious_confidence, 4),
                "predicted_positive_slices": self.predicted_positive_slices_count,
                "ground_truth_positive_slices": self.ground_truth_positive_slices_count,
                "series_probabilities": {k: round(v, 4) for k, v in self.series_predictions.items()},
                "max_probabilities_per_subtype": {k: round(v, 4) for k, v in self.max_probabilities_display.items()},
            },
            "demo_metrics": self.demo_metrics,
            "predictions": [s.to_dict() for s in self.slice_results],
        }


class PatientAnalyzer:
    """Inference runner and aggregator for full patient CT scans."""

    def __init__(self, model_adapter: HemorrhageModelAdapter) -> None:
        self.model_adapter = model_adapter

    def analyze_patient(
        self,
        patient: PatientData,
        threshold: float = DEFAULT_THRESHOLD,
        batch_size: int = DEFAULT_BATCH_SIZE,
        return_segmentation: bool = True,
    ) -> PatientAnalysisResult:
        """Run full-scan inference across all slices of a patient and construct comprehensive analytics."""
        logger.info(f"Running full scan analysis for Patient {patient.patient_id} ({patient.num_slices} slices)")

        # 1. Build full 9-channel slab series (N, 9, 512, 512)
        slabs = patient.build_series_slabs()

        # 2. Run model inference through shared MaxViT + BiGRU + DeepLabV3+ ensemble
        raw_output = self.model_adapter.predict_series(
            slabs,
            batch_size=batch_size,
            return_segmentation=return_segmentation,
        )

        slice_probs_matrix = raw_output["slice_classification"]      # (N, 6)
        series_probs = raw_output["series_classification"]            # (6,)
        seg_maps = raw_output.get("segmentation")                     # (N, 6, 512, 512) or None
        seq_attn = raw_output.get("sequence_attention")               # (N, 6) or None

        # 3. Analyze each individual slice
        slice_results: list[SliceAnalysisResult] = []
        for idx, slice_data in enumerate(patient.slices):
            s_probs = slice_probs_matrix[idx]
            s_seg = seg_maps[idx] if seg_maps is not None else None
            slice_res = analyze_slice_prediction(
                patient_id=patient.patient_id,
                slice_number=slice_data.slice_number,
                probabilities=s_probs,
                slice_data=slice_data,
                segmentation_map=s_seg,
                threshold=threshold,
            )
            slice_results.append(slice_res)

        # 4. Series statistics
        raw_series_dict = {name: float(series_probs[i]) for i, name in enumerate(CLASS_NAMES)}
        display_series_dict = map_model_to_display(raw_series_dict)

        # Max probability per subtype across slices
        max_probs_per_type = {
            name: float(np.max(slice_probs_matrix[:, i]))
            for i, name in enumerate(CLASS_NAMES)
        }
        max_probs_display = map_model_to_display(max_probs_per_type)

        # Positive predicted slices count
        predicted_pos_count = sum(1 for s in slice_results if s.is_positive_predicted)
        gt_pos_count = patient.positive_gt_slices_count

        # Documented patient-level "Any Hemorrhage" probability:
        # We combine the sequence model series 'any' probability with the max slice 'any' probability
        series_any_prob = raw_series_dict.get("any", 0.0)
        max_slice_any_prob = max_probs_per_type.get("any", 0.0)
        patient_any_prob = float(max(series_any_prob, max_slice_any_prob))
        prob_method = (
            f"max(SequenceModel_Series_Any={series_any_prob:.4f}, "
            f"Max_Slice_Any={max_slice_any_prob:.4f})"
        )

        is_patient_pos_pred = patient_any_prob >= threshold or predicted_pos_count > 0
        is_patient_pos_gt = gt_pos_count > 0

        # Dominant predicted hemorrhage subtype (excluding 'any')
        dominant_sub = "no_hemorrhage"
        max_sub_val = -1.0
        for sub in SUBTYPES:
            val = max_probs_per_type.get(sub, 0.0)
            if val > max_sub_val:
                max_sub_val = val
                dominant_sub = sub

        dominant_sub_display = LABEL_TO_DISPLAY.get(dominant_sub, dominant_sub)
        if max_sub_val < threshold and not is_patient_pos_pred:
            dominant_sub_display = "No Hemorrhage Detected"

        # Suspicious slices (ranked by slice-level confidence)
        ranked_slices = sorted(
            slice_results,
            key=lambda s: s.confidence,
            reverse=True,
        )
        suspicious_nums = [
            s.slice_number for s in ranked_slices if s.confidence >= threshold
        ]
        if not suspicious_nums and ranked_slices:
            suspicious_nums = [ranked_slices[0].slice_number]

        most_suspicious = ranked_slices[0].slice_number if ranked_slices else 1
        most_suspicious_conf = ranked_slices[0].confidence if ranked_slices else 0.0

        # 5. Demo metrics (per slice 'any' label vs ground truth)
        y_true = [1 if s.is_positive_gt else 0 for s in patient.slices]
        y_pred = [1 if s.is_positive_predicted else 0 for s in slice_results]
        demo_metrics = compute_demo_metrics(y_true, y_pred)

        return PatientAnalysisResult(
            patient_id=patient.patient_id,
            num_slices=patient.num_slices,
            threshold=threshold,
            slice_results=slice_results,
            series_predictions=display_series_dict,
            raw_series_probabilities=raw_series_dict,
            max_probabilities_per_type=max_probs_per_type,
            max_probabilities_display=max_probs_display,
            predicted_positive_slices_count=predicted_pos_count,
            ground_truth_positive_slices_count=gt_pos_count,
            patient_any_hemorrhage_prob=patient_any_prob,
            patient_prob_calculation_method=prob_method,
            is_patient_positive_predicted=is_patient_pos_pred,
            is_patient_positive_ground_truth=is_patient_pos_gt,
            dominant_predicted_subtype=dominant_sub,
            dominant_predicted_subtype_display=dominant_sub_display,
            suspicious_slice_numbers=suspicious_nums,
            most_suspicious_slice_number=most_suspicious,
            most_suspicious_confidence=most_suspicious_conf,
            sequence_attention=seq_attn,
            demo_metrics=demo_metrics,
        )

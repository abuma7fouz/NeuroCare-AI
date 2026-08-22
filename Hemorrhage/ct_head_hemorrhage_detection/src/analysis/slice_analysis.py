"""Single slice prediction analysis, structuring, and ground-truth comparison."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np

from src.config import DEFAULT_THRESHOLD
from src.data.dataset import SliceData
from src.model.labels import (
    CLASS_NAMES,
    DISPLAY_NAMES,
    LABEL_TO_DISPLAY,
    SUBTYPES,
    map_model_to_display,
)


@dataclass
class SliceAnalysisResult:
    """Structured inference result for a single slice."""

    patient_id: str
    slice_number: int
    raw_probabilities: dict[str, float]          # canonical keys ('epidural': 0.12, ...)
    predictions: dict[str, float]                # display keys ('Epidural': 0.12, ...)
    raw_logits: Optional[dict[str, float]] = None
    predicted_labels: list[str] = field(default_factory=list)  # labels exceeding threshold
    predicted_display_labels: list[str] = field(default_factory=list)
    confidence: float = 0.0                      # probability of 'any' hemorrhage
    threshold_applied: float = DEFAULT_THRESHOLD
    is_positive_predicted: bool = False
    ground_truth: Optional[dict[str, int]] = None
    ground_truth_display: Optional[dict[str, int]] = None
    ground_truth_mask_path: Optional[str] = None
    has_ground_truth_mask: bool = False
    segmentation_heatmap: Optional[np.ndarray] = None  # (6, 512, 512) or (512, 512) 'any' heatmap

    @property
    def dominant_subtype(self) -> str:
        """Canonical name of dominant subtype with highest probability on this slice."""
        if not self.raw_probabilities:
            return "no_hemorrhage"
        best_sub = "no_hemorrhage"
        best_val = -1.0
        for sub in SUBTYPES:
            val = self.raw_probabilities.get(sub, 0.0)
            if val > best_val:
                best_val = val
                best_sub = sub
        return best_sub

    @property
    def dominant_subtype_display(self) -> str:
        """User-facing display string for dominant subtype on this slice."""
        if not self.is_positive_predicted and self.confidence < self.threshold_applied:
            return "No Hemorrhage Detected"
        sub = self.dominant_subtype
        return LABEL_TO_DISPLAY.get(sub, "No Hemorrhage Detected")

    @property
    def dominant_predicted_subtype_display(self) -> str:
        """Alias for compatibility with patient-level naming."""
        return self.dominant_subtype_display

    def to_dict(self) -> dict[str, Any]:
        """Convert to clean dictionary matching prompt specification."""
        d: dict[str, Any] = {
            "patient_id": self.patient_id,
            "slice_number": self.slice_number,
            "predictions": self.predictions,
            "predicted_labels": self.predicted_display_labels,
            "dominant_subtype": self.dominant_subtype_display,
            "confidence": round(self.confidence, 4),
            "is_positive_predicted": self.is_positive_predicted,
            "threshold_applied": self.threshold_applied,
        }
        if self.raw_logits is not None:
            d["raw_logits"] = self.raw_logits
        if self.ground_truth_display is not None:
            d["ground_truth"] = self.ground_truth_display
        if self.ground_truth_mask_path is not None:
            d["ground_truth_mask_path"] = self.ground_truth_mask_path
        return d


def analyze_slice_prediction(
    patient_id: str,
    slice_number: int,
    probabilities: Union[np.ndarray, list[float], dict[str, float]],
    logits: Optional[Union[np.ndarray, list[float], dict[str, float]]] = None,
    slice_data: Optional[SliceData] = None,
    segmentation_map: Optional[np.ndarray] = None,
    threshold: float = DEFAULT_THRESHOLD,
) -> SliceAnalysisResult:
    """Structure model outputs and compare against ground truth for a single slice."""
    if isinstance(probabilities, (np.ndarray, list)):
        raw_prob_dict = {name: float(probabilities[i]) for i, name in enumerate(CLASS_NAMES)}
    else:
        raw_prob_dict = {k: float(v) for k, v in probabilities.items()}

    display_prob_dict = map_model_to_display(raw_prob_dict)

    raw_logits_dict = None
    if logits is not None:
        if isinstance(logits, (np.ndarray, list)):
            raw_logits_dict = {name: float(logits[i]) for i, name in enumerate(CLASS_NAMES)}
        else:
            raw_logits_dict = {k: float(v) for k, v in logits.items()}

    # Slices exceeding threshold
    predicted_canonical = [k for k, v in raw_prob_dict.items() if v >= threshold]
    predicted_display = [LABEL_TO_DISPLAY[k] for k in predicted_canonical if k in LABEL_TO_DISPLAY]

    # 'any' probability is the primary confidence
    any_prob = raw_prob_dict.get("any", 0.0)
    is_positive = any_prob >= threshold or any(
        raw_prob_dict.get(sub, 0.0) >= threshold for sub in SUBTYPES
    )

    # Ground truth extraction
    gt_canonical = None
    gt_display = None
    mask_path = None
    has_mask = False

    if slice_data is not None:
        gt_canonical = slice_data.ground_truth
        gt_display = {LABEL_TO_DISPLAY.get(k, k): v for k, v in gt_canonical.items()}
        if slice_data.has_mask and slice_data.mask_path:
            mask_path = str(slice_data.mask_path.resolve())
            has_mask = True

    return SliceAnalysisResult(
        patient_id=patient_id,
        slice_number=slice_number,
        raw_probabilities=raw_prob_dict,
        predictions=display_prob_dict,
        raw_logits=raw_logits_dict,
        predicted_labels=predicted_canonical,
        predicted_display_labels=predicted_display,
        confidence=any_prob,
        threshold_applied=threshold,
        is_positive_predicted=is_positive,
        ground_truth=gt_canonical,
        ground_truth_display=gt_display,
        ground_truth_mask_path=mask_path,
        has_ground_truth_mask=has_mask,
        segmentation_heatmap=segmentation_map,
    )

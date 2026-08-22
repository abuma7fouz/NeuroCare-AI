"""Label definitions, display mappings, and ground-truth conversion."""

from __future__ import annotations
from typing import Dict, List, Any

# Canonical class names and ordering as defined by the pretrained model
CLASS_NAMES: list[str] = [
    "epidural",
    "intraparenchymal",
    "intraventricular",
    "subarachnoid",
    "subdural",
    "any",
]

SUBTYPES: list[str] = [
    "epidural",
    "intraparenchymal",
    "intraventricular",
    "subarachnoid",
    "subdural",
]

DISPLAY_NAMES: list[str] = [
    "Epidural",
    "Intraparenchymal",
    "Intraventricular",
    "Subarachnoid",
    "Subdural",
    "Any Hemorrhage",
]

LABEL_TO_DISPLAY: dict[str, str] = {
    "epidural": "Epidural",
    "intraparenchymal": "Intraparenchymal",
    "intraventricular": "Intraventricular",
    "subarachnoid": "Subarachnoid",
    "subdural": "Subdural",
    "any": "Any Hemorrhage",
    "no_hemorrhage": "No Hemorrhage",
}

DISPLAY_TO_LABEL: dict[str, str] = {v: k for k, v in LABEL_TO_DISPLAY.items()}

# Mapping from CT-ICH dataset CSV column headers to model label keys
GT_COLUMN_TO_LABEL: dict[str, str] = {
    "Epidural": "epidural",
    "Intraparenchymal": "intraparenchymal",
    "Intraventricular": "intraventricular",
    "Subarachnoid": "subarachnoid",
    "Subdural": "subdural",
    "any_hemorrhage": "any",
    "No_Hemorrhage": "no_hemorrhage",
}

LABEL_TO_GT_COLUMN: dict[str, str] = {
    "epidural": "Epidural",
    "intraparenchymal": "Intraparenchymal",
    "intraventricular": "Intraventricular",
    "subarachnoid": "Subarachnoid",
    "subdural": "Subdural",
    "any": "any_hemorrhage",
}

# Color palette for hemorrhage types (for charts and overlays)
CLASS_COLORS: dict[str, str] = {
    "epidural": "#FF5722",        # Deep Orange
    "intraparenchymal": "#E91E63", # Pink/Magenta
    "intraventricular": "#9C27B0", # Purple
    "subarachnoid": "#00BCD4",     # Cyan
    "subdural": "#FF9800",         # Amber/Orange
    "any": "#F44336",              # Red
}


def map_model_to_display(predictions: dict[str, float]) -> dict[str, float]:
    """Convert a dictionary of raw model class predictions to human-readable display names."""
    return {LABEL_TO_DISPLAY.get(k, k): float(v) for k, v in predictions.items()}


def map_gt_to_model(gt_row: dict[str, Any]) -> dict[str, int]:
    """Extract standard 6-class ground truth dictionary from a dataset labels row."""
    gt: dict[str, int] = {}
    for model_key, gt_col in LABEL_TO_GT_COLUMN.items():
        if gt_col in gt_row:
            gt[model_key] = int(gt_row[gt_col])
        else:
            gt[model_key] = 0
    return gt

"""Prediction probability charts, confidence indicators, and ground-truth comparison cards."""

from __future__ import annotations

from typing import Any, Dict, Optional

import plotly.graph_objects as go

from src.analysis.slice_analysis import SliceAnalysisResult
from src.model.labels import (
    CLASS_COLORS,
    CLASS_NAMES,
    DISPLAY_NAMES,
    DISPLAY_TO_LABEL,
    LABEL_TO_DISPLAY,
)


def create_prediction_bar_chart(
    predictions: dict[str, float],
    threshold: float = 0.50,
    title: str = "Hemorrhage Prediction Probabilities",
) -> go.Figure:
    """Create a sleek, modern horizontal bar chart for hemorrhage subtype probabilities."""
    # Ensure ordered display names: Any Hemorrhage first or last
    # We'll display: Any Hemorrhage, Epidural, Intraparenchymal, Intraventricular, Subarachnoid, Subdural
    labels_order = [
        "Subdural",
        "Subarachnoid",
        "Intraventricular",
        "Intraparenchymal",
        "Epidural",
        "Any Hemorrhage",
    ]

    values = [predictions.get(lbl, 0.0) * 100.0 for lbl in labels_order]

    # Bar colors based on whether threshold is exceeded
    colors = []
    for lbl, val in zip(labels_order, values):
        canonical = DISPLAY_TO_LABEL.get(lbl, "any")
        base_color = CLASS_COLORS.get(canonical, "#3B82F6")
        if (val / 100.0) >= threshold:
            colors.append(base_color)
        else:
            # Subdued gray/neutral if below threshold
            colors.append("#64748B")

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=values,
            y=labels_order,
            orientation="h",
            marker=dict(
                color=colors,
                line=dict(color="#1E293B", width=1),
            ),
            text=[f"{v:.1f}%" for v in values],
            textposition="outside",
            textfont=dict(size=13, color="#F8FAFC", family="Arial, sans-serif"),
            hovertemplate="<b>%{y}</b>: %{x:.2f}%<extra></extra>",
        )
    )

    # Add threshold reference line
    fig.add_vline(
        x=threshold * 100.0,
        line_dash="dash",
        line_color="#EF4444",
        line_width=2,
        annotation_text=f"Threshold ({int(threshold * 100)}%)",
        annotation_position="top right",
        annotation_font=dict(color="#EF4444", size=12),
    )

    fig.update_layout(
        title=dict(
            text=f"<b>{title}</b>",
            font=dict(size=16, color="#F8FAFC"),
        ),
        xaxis=dict(
            title="Probability (%)",
            range=[0, 115],
            gridcolor="#334155",
            showgrid=True,
            zeroline=False,
            color="#94A3B8",
        ),
        yaxis=dict(
            color="#F8FAFC",
            tickfont=dict(size=13, family="Arial, sans-serif"),
        ),
        paper_bgcolor="rgba(15, 23, 42, 0.6)",
        plot_bgcolor="rgba(15, 23, 42, 0.6)",
        margin=dict(l=20, r=30, t=50, b=30),
        height=320,
    )

    return fig


def create_ground_truth_comparison_cards(slice_result: SliceAnalysisResult) -> dict[str, Any]:
    """Format ground truth vs model prediction comparison for UI display."""
    items: list[dict[str, Any]] = []

    for name in DISPLAY_NAMES:
        prob = slice_result.predictions.get(name, 0.0)
        is_pred_pos = prob >= slice_result.threshold_applied
        is_gt_pos = (
            bool(slice_result.ground_truth_display.get(name, 0) == 1)
            if slice_result.ground_truth_display
            else None
        )

        match_status = "Unknown"
        if is_gt_pos is not None:
            if is_gt_pos and is_pred_pos:
                match_status = "True Positive (TP)"
            elif not is_gt_pos and not is_pred_pos:
                match_status = "True Negative (TN)"
            elif not is_gt_pos and is_pred_pos:
                match_status = "False Positive (FP)"
            else:
                match_status = "False Negative (FN)"

        items.append({
            "subtype": name,
            "probability": f"{prob * 100:.1f}%",
            "predicted_positive": is_pred_pos,
            "ground_truth_positive": is_gt_pos,
            "status": match_status,
        })

    return {
        "patient_id": slice_result.patient_id,
        "slice_number": slice_result.slice_number,
        "threshold": slice_result.threshold_applied,
        "has_ground_truth": slice_result.ground_truth is not None,
        "has_mask": slice_result.has_ground_truth_mask,
        "items": items,
    }

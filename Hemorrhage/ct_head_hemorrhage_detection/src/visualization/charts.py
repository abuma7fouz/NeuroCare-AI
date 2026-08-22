"""Patient series trajectory charts, attention plots, and metric cards."""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import plotly.graph_objects as go

from src.analysis.patient_analysis import PatientAnalysisResult
from src.model.labels import CLASS_COLORS, DISPLAY_TO_LABEL, LABEL_TO_DISPLAY, SUBTYPES


def create_patient_trajectory_chart(
    analysis_result: PatientAnalysisResult,
    selected_slice_number: Optional[int] = None,
) -> go.Figure:
    """Create an interactive scan profile plot showing hemorrhage probability across slice depth."""
    slices = analysis_result.slice_results
    slice_nums = [s.slice_number for s in slices]

    fig = go.Figure()

    # 1. Plot 'Any Hemorrhage' curve
    any_probs = [s.raw_probabilities.get("any", 0.0) * 100.0 for s in slices]
    fig.add_trace(
        go.Scatter(
            x=slice_nums,
            y=any_probs,
            mode="lines+markers",
            name="Any Hemorrhage",
            line=dict(color="#EF4444", width=3),
            marker=dict(size=6),
            hovertemplate="Slice %{x}<br>Any Hemorrhage: %{y:.1f}%<extra></extra>",
        )
    )

    # 2. Plot Subtypes curves
    for sub in SUBTYPES:
        sub_disp = LABEL_TO_DISPLAY.get(sub, sub)
        sub_color = CLASS_COLORS.get(sub, "#94A3B8")
        sub_probs = [s.raw_probabilities.get(sub, 0.0) * 100.0 for s in slices]

        # Only display in legend if peak probability > 5%
        if max(sub_probs) > 5.0:
            fig.add_trace(
                go.Scatter(
                    x=slice_nums,
                    y=sub_probs,
                    mode="lines",
                    name=sub_disp,
                    line=dict(color=sub_color, width=1.5, dash="dot"),
                    hovertemplate=f"Slice %{{x}}<br>{sub_disp}: %{{y:.1f}}%<extra></extra>",
                )
            )

    # 3. Ground Truth positive indicators (rug / markers on top)
    gt_positive_slices = [
        s.slice_number for s in slices if s.ground_truth and s.ground_truth.get("any", 0) == 1
    ]
    if gt_positive_slices:
        fig.add_trace(
            go.Scatter(
                x=gt_positive_slices,
                y=[105.0] * len(gt_positive_slices),
                mode="markers",
                name="Ground Truth Positive",
                marker=dict(symbol="triangle-down", size=9, color="#10B981"),
                hovertemplate="Slice %{x}: Ground Truth Positive<extra></extra>",
            )
        )

    # 4. Highlight currently selected slice if provided
    if selected_slice_number is not None and selected_slice_number in slice_nums:
        curr_s = next(s for s in slices if s.slice_number == selected_slice_number)
        curr_y = curr_s.raw_probabilities.get("any", 0.0) * 100.0
        fig.add_trace(
            go.Scatter(
                x=[selected_slice_number],
                y=[curr_y],
                mode="markers",
                name=f"Current Slice ({selected_slice_number})",
                marker=dict(symbol="circle-open", size=14, color="#38BDF8", line=dict(width=3)),
                hovertemplate=f"Current Selected Slice: {selected_slice_number}<extra></extra>",
            )
        )

    # 5. Add threshold line
    fig.add_hline(
        y=analysis_result.threshold * 100.0,
        line_dash="dash",
        line_color="#F59E0B",
        line_width=1.5,
        annotation_text=f"Threshold ({int(analysis_result.threshold * 100)}%)",
        annotation_position="bottom right",
    )

    fig.update_layout(
        title=dict(
            text=f"<b>Patient {analysis_result.patient_id} — Hemorrhage Probability Across Slice Depth</b>",
            font=dict(size=15, color="#F8FAFC"),
        ),
        xaxis=dict(
            title="Axial Slice Number (Inferior → Superior)",
            tickmode="linear",
            dtick=2 if len(slice_nums) < 40 else 5,
            gridcolor="#334155",
            color="#94A3B8",
        ),
        yaxis=dict(
            title="Predicted Probability (%)",
            range=[-5, 115],
            gridcolor="#334155",
            color="#94A3B8",
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(color="#F8FAFC", size=11),
        ),
        paper_bgcolor="rgba(15, 23, 42, 0.6)",
        plot_bgcolor="rgba(15, 23, 42, 0.6)",
        margin=dict(l=20, r=20, t=60, b=30),
        height=380,
    )

    return fig


def create_attention_chart(analysis_result: PatientAnalysisResult) -> Optional[go.Figure]:
    """Create attention weights plot across slices if sequence attention is available."""
    attn = analysis_result.sequence_attention
    if attn is None:
        return None

    # attn shape is (N, 6)
    slice_nums = [s.slice_number for s in analysis_result.slice_results]

    fig = go.Figure()
    any_attn = attn[:, 5]  # Any Hemorrhage attention

    fig.add_trace(
        go.Bar(
            x=slice_nums,
            y=any_attn,
            marker_color="#8B5CF6",
            hovertemplate="Slice %{x}<br>Attention Weight: %{y:.4f}<extra></extra>",
            name="BiGRU Sequence Attention",
        )
    )

    fig.update_layout(
        title=dict(
            text="<b>BiGRU Sequence Model Attention Weights by Slice</b>",
            font=dict(size=14, color="#F8FAFC"),
        ),
        xaxis=dict(
            title="Slice Number",
            gridcolor="#334155",
            color="#94A3B8",
        ),
        yaxis=dict(
            title="Attention Weight",
            gridcolor="#334155",
            color="#94A3B8",
        ),
        paper_bgcolor="rgba(15, 23, 42, 0.6)",
        plot_bgcolor="rgba(15, 23, 42, 0.6)",
        margin=dict(l=20, r=20, t=50, b=30),
        height=260,
    )

    return fig


def create_metrics_card_html(title: str, value: str, subtitle: str = "", color: str = "#38BDF8") -> str:
    """Generate clean HTML metric card with dark mode styling."""
    return f"""
    <div style="
        background: rgba(30, 41, 59, 0.7);
        border: 1px solid #334155;
        border-radius: 10px;
        padding: 14px 18px;
        margin-bottom: 10px;
        border-left: 4px solid {color};
    ">
        <div style="font-size: 0.85rem; color: #94A3B8; font-weight: 500; text-transform: uppercase; letter-spacing: 0.05em;">{title}</div>
        <div style="font-size: 1.6rem; font-weight: 700; color: #F8FAFC; margin: 4px 0;">{value}</div>
        {f'<div style="font-size: 0.8rem; color: #64748B;">{subtitle}</div>' if subtitle else ''}
    </div>
    """

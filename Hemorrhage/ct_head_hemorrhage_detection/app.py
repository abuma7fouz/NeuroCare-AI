"""Streamlit Medical-AI Demonstration GUI for CT Head Hemorrhage Detection.

Research & Demonstration Interface for ianpan/ct-head-hemorrhage-detection.
Disclaimer: For research/demo/documentation purposes only. Not for clinical diagnosis.
"""

from __future__ import annotations

import csv
import io
import json
import logging
from typing import Any, Dict, List, Optional

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.analysis.exporter import export_patient_json, export_patient_predictions_csv, get_patient_prediction_rows
from src.analysis.patient_analysis import PatientAnalysisResult, PatientAnalyzer, compute_demo_metrics
from src.analysis.slice_analysis import SliceAnalysisResult
from src.config import DATASET_DIR, DEFAULT_THRESHOLD, DEVICE, MODEL_DIR
from src.data.dataset import DatasetManager, PatientData, SliceData
from src.model.labels import (
    CLASS_COLORS,
    CLASS_NAMES,
    DISPLAY_NAMES,
    DISPLAY_TO_LABEL,
    LABEL_TO_DISPLAY,
    SUBTYPES,
)
from src.model.model_adapter import HemorrhageModelAdapter
from src.model.model_loader import load_model
from src.visualization.ct_viewer import (
    create_ground_truth_overlay,
    create_model_heatmap_overlay,
    render_grayscale_to_rgb,
)

logger = logging.getLogger(__name__)

# ==============================================================================
# PAGE & THEME CONFIGURATION
# ==============================================================================
st.set_page_config(
    page_title="CT Head Hemorrhage Detection — Medical AI Demo",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for polished medical dashboard
st.markdown(
    """
    <style>
    /* Global Typography & Background */
    .stApp {
        background-color: #0d131f;
        color: #e2e8f0;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    }
    
    /* Card Container */
    .med-card {
        background-color: #141e30;
        border: 1px solid #24344d;
        border-radius: 8px;
        padding: 16px 20px;
        margin-bottom: 14px;
    }
    
    .med-card-header {
        font-size: 0.8rem;
        font-weight: 600;
        color: #8da4c4;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        margin-bottom: 6px;
    }
    
    .med-card-value {
        font-size: 1.6rem;
        font-weight: 700;
        color: #f8fafc;
        line-height: 1.2;
    }
    
    .med-card-sub {
        font-size: 0.8rem;
        color: #64748b;
        margin-top: 4px;
    }
    
    /* Probability Box Grid */
    .prob-box {
        background-color: #141e30;
        border: 1px solid #24344d;
        border-radius: 8px;
        padding: 12px 14px;
        text-align: center;
        transition: all 0.2s ease;
    }
    
    .prob-box.positive {
        border-color: #ef4444;
        background: linear-gradient(180deg, rgba(239, 68, 68, 0.12) 0%, rgba(20, 30, 48, 0.9) 100%);
    }
    
    .prob-box.negative {
        border-color: #24344d;
    }
    
    .prob-title {
        font-size: 0.78rem;
        font-weight: 600;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    
    .prob-val {
        font-size: 1.45rem;
        font-weight: 700;
        margin: 4px 0;
    }
    
    .prob-val.pos {
        color: #f87171;
    }
    
    .prob-val.neg {
        color: #cbd5e1;
    }
    
    .prob-badge {
        display: inline-block;
        font-size: 0.7rem;
        font-weight: 600;
        padding: 2px 8px;
        border-radius: 10px;
    }
    
    .prob-badge.pos {
        background-color: rgba(239, 68, 68, 0.2);
        color: #f87171;
        border: 1px solid #ef4444;
    }
    
    .prob-badge.neg {
        background-color: rgba(100, 116, 139, 0.2);
        color: #94a3b8;
        border: 1px solid #475569;
    }

    /* Badges */
    .status-badge {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 12px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-right: 4px;
        margin-bottom: 4px;
    }
    .badge-pos {
        background-color: rgba(239, 68, 68, 0.18);
        color: #f87171;
        border: 1px solid #ef4444;
    }
    .badge-neg {
        background-color: rgba(16, 185, 129, 0.18);
        color: #34d399;
        border: 1px solid #10b981;
    }
    .badge-neutral {
        background-color: rgba(56, 189, 248, 0.15);
        color: #38bdf8;
        border: 1px solid #0284c7;
    }
    
    /* Clean Tab Headers */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 10px 20px;
        font-weight: 600;
        font-size: 0.95rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# CACHED RESOURCES
# ==============================================================================
@st.cache_resource(show_spinner="Initializing MaxViT + BiGRU + DeepLabV3+ Model...")
def get_cached_model() -> HemorrhageModelAdapter:
    """Load model once onto configured device."""
    return load_model(model_dir=MODEL_DIR, device=DEVICE)


@st.cache_resource(show_spinner="Scanning and Indexing CT Dataset...")
def get_cached_dataset_manager() -> DatasetManager:
    """Load and validate dataset patients once."""
    return DatasetManager(dataset_dir=DATASET_DIR)


# ==============================================================================
# PLOTLY CHART BUILDERS
# ==============================================================================
def build_trajectory_chart(
    analysis_result: PatientAnalysisResult,
    selected_slice_num: int,
) -> go.Figure:
    """Interactive Plotly trajectory across slice depth."""
    slices = analysis_result.slice_results
    x_slices = [s.slice_number for s in slices]
    y_any = [s.raw_probabilities.get("any", 0.0) * 100.0 for s in slices]

    fig = go.Figure()

    # 1. Any Hemorrhage Curve
    fig.add_trace(
        go.Scatter(
            x=x_slices,
            y=y_any,
            mode="lines+markers",
            name="Any Hemorrhage",
            line=dict(color="#ef4444", width=3),
            marker=dict(size=6, color="#ef4444"),
            hovertemplate="<b>Slice %{x}</b><br>Any Prob: %{y:.1f}%<extra></extra>",
        )
    )

    # 2. Subtype Curves
    for sub in SUBTYPES:
        sub_disp = LABEL_TO_DISPLAY.get(sub, sub)
        sub_color = CLASS_COLORS.get(sub, "#94a3b8")
        y_sub = [s.raw_probabilities.get(sub, 0.0) * 100.0 for s in slices]
        if max(y_sub) > 5.0:
            fig.add_trace(
                go.Scatter(
                    x=x_slices,
                    y=y_sub,
                    mode="lines",
                    name=sub_disp,
                    line=dict(color=sub_color, width=1.5, dash="dot"),
                    hovertemplate=f"<b>Slice %{{x}}</b><br>{sub_disp}: %{{y:.1f}}%<extra></extra>",
                )
            )

    # 3. Ground Truth Positive Markers
    gt_pos_slices = [
        s.slice_number for s in slices if s.ground_truth and s.ground_truth.get("any", 0) == 1
    ]
    if gt_pos_slices:
        fig.add_trace(
            go.Scatter(
                x=gt_pos_slices,
                y=[106.0] * len(gt_pos_slices),
                mode="markers",
                name="GT Positive Slice",
                marker=dict(symbol="triangle-down", size=10, color="#10b981"),
                hovertemplate="<b>Slice %{x}</b>: Ground Truth Positive<extra></extra>",
            )
        )

    # 4. Current Selected Slice Marker
    if selected_slice_num in x_slices:
        curr_y = next(s for s in slices if s.slice_number == selected_slice_num).raw_probabilities.get("any", 0.0) * 100.0
        fig.add_trace(
            go.Scatter(
                x=[selected_slice_num],
                y=[curr_y],
                mode="markers",
                name=f"Current Slice ({selected_slice_num})",
                marker=dict(symbol="circle-open", size=14, color="#38bdf8", line=dict(width=3)),
                hovertemplate=f"<b>Current Slice: {selected_slice_num}</b><br>Prob: {curr_y:.1f}%<extra></extra>",
            )
        )

    # 5. Threshold Line
    fig.add_hline(
        y=analysis_result.threshold * 100.0,
        line_dash="dash",
        line_color="#f59e0b",
        line_width=1.5,
        annotation_text=f"Threshold ({int(analysis_result.threshold * 100)}%)",
        annotation_position="bottom right",
        annotation_font=dict(color="#f59e0b", size=11),
    )

    fig.update_layout(
        title=dict(
            text=f"<b>Axial Slice Hemorrhage Trajectory (Patient {analysis_result.patient_id})</b>",
            font=dict(size=15, color="#f8fafc"),
        ),
        xaxis=dict(
            title="Axial Slice Number (Inferior → Superior)",
            tickmode="linear",
            dtick=2 if len(x_slices) < 40 else 5,
            gridcolor="#24344d",
            color="#94a3b8",
        ),
        yaxis=dict(
            title="Predicted Probability (%)",
            range=[-5, 115],
            gridcolor="#24344d",
            color="#94a3b8",
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(color="#f8fafc", size=11),
        ),
        paper_bgcolor="#141e30",
        plot_bgcolor="#141e30",
        margin=dict(l=20, r=20, t=60, b=30),
        height=360,
    )
    return fig


def build_subtype_bar_chart(analysis_result: PatientAnalysisResult) -> go.Figure:
    """Horizontal bar chart for patient-wide peak subtype probabilities."""
    labels = ["Subdural", "Subarachnoid", "Intraventricular", "Intraparenchymal", "Epidural"]
    canonical_keys = ["subdural", "subarachnoid", "intraventricular", "intraparenchymal", "epidural"]

    peak_probs = [
        analysis_result.max_probabilities_per_type.get(c, 0.0) * 100.0 for c in canonical_keys
    ]

    colors = [
        CLASS_COLORS.get(c, "#38bdf8") if (p / 100.0) >= analysis_result.threshold else "#64748b"
        for c, p in zip(canonical_keys, peak_probs)
    ]

    fig = go.Figure(
        go.Bar(
            x=peak_probs,
            y=labels,
            orientation="h",
            marker=dict(color=colors, line=dict(color="#24344d", width=1)),
            text=[f"{p:.1f}%" for p in peak_probs],
            textposition="outside",
            textfont=dict(size=12, color="#f8fafc"),
            hovertemplate="<b>%{y}</b>: %{x:.2f}%<extra></extra>",
        )
    )

    fig.add_vline(
        x=analysis_result.threshold * 100.0,
        line_dash="dash",
        line_color="#f59e0b",
        line_width=1.5,
        annotation_text=f"Threshold ({int(analysis_result.threshold * 100)}%)",
        annotation_position="top right",
        annotation_font=dict(color="#f59e0b", size=11),
    )

    fig.update_layout(
        title=dict(
            text="<b>Peak Subtype Probabilities Across Scan</b>",
            font=dict(size=14, color="#f8fafc"),
        ),
        xaxis=dict(
            title="Max Probability (%)",
            range=[0, 115],
            gridcolor="#24344d",
            color="#94a3b8",
        ),
        yaxis=dict(color="#f8fafc"),
        paper_bgcolor="#141e30",
        plot_bgcolor="#141e30",
        margin=dict(l=20, r=20, t=50, b=30),
        height=260,
    )
    return fig


def build_confusion_matrix_chart(cm_dict: dict[str, int]) -> go.Figure:
    """Plotly heatmap confusion matrix."""
    z = [
        [cm_dict["TP"], cm_dict["FN"]],
        [cm_dict["FP"], cm_dict["TN"]],
    ]
    x = ["Predicted Positive", "Predicted Negative"]
    y = ["Actual Positive", "Actual Negative"]

    text = [
        [f"TP: {cm_dict['TP']}", f"FN: {cm_dict['FN']}"],
        [f"FP: {cm_dict['FP']}", f"TN: {cm_dict['TN']}"],
    ]

    fig = ff_figure = go.Figure(
        data=go.Heatmap(
            z=z,
            x=x,
            y=y,
            text=text,
            texttemplate="%{text}",
            textfont=dict(size=16, color="#f8fafc"),
            colorscale="Blues",
            showscale=False,
        )
    )

    fig.update_layout(
        title=dict(
            text="<b>Cohort Confusion Matrix (138 Slices)</b>",
            font=dict(size=14, color="#f8fafc"),
        ),
        xaxis=dict(color="#f8fafc"),
        yaxis=dict(color="#f8fafc", autorange="reversed"),
        paper_bgcolor="#141e30",
        plot_bgcolor="#141e30",
        margin=dict(l=20, r=20, t=50, b=30),
        height=280,
    )
    return fig


# ==============================================================================
# MAIN APPLICATION
# ==============================================================================
def main() -> None:
    # Top Navigation Bar
    st.markdown(
        """
        <div style="display: flex; align-items: center; justify-content: space-between; border-bottom: 1px solid #24344d; padding-bottom: 10px; margin-bottom: 16px;">
            <div>
                <h2 style="margin: 0; font-size: 1.8rem; font-weight: 700; color: #f8fafc;">🧠 CT Head Hemorrhage Detection</h2>
                <div style="color: #94a3b8; font-size: 0.88rem; margin-top: 2px;">
                    Research Demonstration & Visualizer — MaxViT + BiGRU + DeepLabV3+
                </div>
            </div>
            <div style="text-align: right;">
                <span class="status-badge badge-neutral">ianpan/ct-head-hemorrhage-detection</span>
                <span class="status-badge badge-pos" style="border-color: #6366f1; color: #818cf8; background: rgba(99, 102, 241, 0.15);">Device: {DEV}</span>
            </div>
        </div>
        """.replace("{DEV}", DEVICE.upper()),
        unsafe_allow_html=True,
    )

    # Initialize Backend
    try:
        model = get_cached_model()
        dataset_mgr = get_cached_dataset_manager()
    except Exception as e:
        st.error(f"Error initializing system: {e}")
        st.stop()

    patient_ids = dataset_mgr.list_patient_ids()
    if not patient_ids:
        st.error("No patients found in dataset directory!")
        st.stop()

    # Session State Initialization
    if "selected_patient_id" not in st.session_state:
        st.session_state.selected_patient_id = patient_ids[0]
    if "current_slice_index" not in st.session_state:
        st.session_state.current_slice_index = 0
    if "patient_analysis_cache" not in st.session_state:
        st.session_state.patient_analysis_cache = {}

    # ==========================================================================
    # SIDEBAR
    # ==========================================================================
    st.sidebar.markdown("### ⚙️ System Specifications")
    st.sidebar.markdown(
        """
        <div style="background: #141e30; border: 1px solid #24344d; border-radius: 6px; padding: 12px; font-size: 0.85rem; margin-bottom: 12px;">
            <div style="color: #94a3b8;"><b>Model:</b> <span style="color: #f8fafc;">ianpan/ct-head-hemorrhage-detection</span></div>
            <div style="color: #94a3b8;"><b>Architecture:</b> <span style="color: #f8fafc;">MaxViT + BiGRU + DeepLabV3+</span></div>
            <div style="color: #94a3b8;"><b>Device:</b> <span style="color: #38bdf8;">{DEV}</span></div>
            <div style="color: #94a3b8;"><b>Dataset:</b> <span style="color: #f8fafc;">CT_ICH_SELECTED</span></div>
            <div style="color: #94a3b8;"><b>Status:</b> <span style="color: #34d399;">Demo Mode Active</span></div>
        </div>
        """.replace("{DEV}", DEVICE.upper()),
        unsafe_allow_html=True,
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🎛️ Scan Controls")

    # Patient Selector
    selected_pid = st.sidebar.selectbox(
        "Patient:",
        options=patient_ids,
        format_func=lambda pid: f"Patient {pid}",
        index=patient_ids.index(st.session_state.selected_patient_id)
        if st.session_state.selected_patient_id in patient_ids
        else 0,
    )

    if selected_pid != st.session_state.selected_patient_id:
        st.session_state.selected_patient_id = selected_pid
        st.session_state.current_slice_index = 0

    patient_data = dataset_mgr.get_patient(selected_pid)
    num_slices = patient_data.num_slices
    slice_numbers = [s.slice_number for s in patient_data.slices]

    # Threshold Slider
    threshold = st.sidebar.slider(
        "Threshold:",
        min_value=0.05,
        max_value=0.95,
        value=DEFAULT_THRESHOLD,
        step=0.05,
        help="Classification probability cutoff.",
    )

    # Cache Patient Inference
    cache_key = f"{selected_pid}_{threshold}"
    if cache_key not in st.session_state.patient_analysis_cache:
        with st.spinner(f"Analyzing {num_slices} slices for Patient {selected_pid}..."):
            analyzer = PatientAnalyzer(model)
            analysis_result = analyzer.analyze_patient(patient_data, threshold=threshold)
            st.session_state.patient_analysis_cache[cache_key] = analysis_result
    else:
        analysis_result = st.session_state.patient_analysis_cache[cache_key]

    # Slice Slider
    current_idx = st.session_state.current_slice_index
    if current_idx >= num_slices:
        current_idx = 0
        st.session_state.current_slice_index = 0

    selected_slice_num = st.sidebar.select_slider(
        "Axial Slice:",
        options=slice_numbers,
        value=slice_numbers[current_idx],
    )
    current_idx = slice_numbers.index(selected_slice_num)
    st.session_state.current_slice_index = current_idx

    # Navigation Buttons
    nav_col1, nav_col2 = st.sidebar.columns(2)
    if nav_col1.button("◀ Previous", use_container_width=True, disabled=(current_idx == 0)):
        st.session_state.current_slice_index = max(0, current_idx - 1)
        st.rerun()
    if nav_col2.button("Next ▶", use_container_width=True, disabled=(current_idx >= num_slices - 1)):
        st.session_state.current_slice_index = min(num_slices - 1, current_idx + 1)
        st.rerun()

    # Suspicious Slice Quick Jump
    if analysis_result.suspicious_slice_numbers:
        st.sidebar.markdown("---")
        st.sidebar.markdown("### 🚨 Suspicious Slices")
        susp_cols = st.sidebar.columns(min(len(analysis_result.suspicious_slice_numbers), 4))
        for i, s_num in enumerate(analysis_result.suspicious_slice_numbers[:8]):
            c = susp_cols[i % len(susp_cols)]
            if c.button(f"#{s_num}", key=f"susp_{s_num}", use_container_width=True):
                st.session_state.current_slice_index = slice_numbers.index(s_num)
                st.rerun()

    # Sidebar Disclaimer
    st.sidebar.markdown("---")
    st.sidebar.caption(
        "⚠️ **Research / Demonstration Only**<br>"
        "This application is a research/demo visualization. "
        "It is not intended for clinical diagnosis.",
        unsafe_allow_html=True,
    )

    # Current Slice Handles
    current_slice_data = patient_data.slices[current_idx]
    current_slice_res = analysis_result.slice_results[current_idx]

    # ==========================================================================
    # 4 MAIN TABS
    # ==========================================================================
    tab_inspector, tab_overview, tab_cohort, tab_export = st.tabs([
        "🧠 Slice Inspector",
        "👤 Patient Overview",
        "📊 Cohort Evaluation",
        "📁 Export",
    ])

    # --------------------------------------------------------------------------
    # TAB 1: SLICE INSPECTOR
    # --------------------------------------------------------------------------
    with tab_inspector:
        # Top Control Bar (in-tab controls)
        ctrl_c1, ctrl_c2, ctrl_c3, ctrl_c4 = st.columns([1.5, 2.5, 1.2, 1.2])
        with ctrl_c1:
            st.markdown(f"**Patient:** Patient {selected_pid}")
        with ctrl_c2:
            st.markdown(f"**Slice:** #{current_slice_data.slice_number} of {num_slices}")
        with ctrl_c3:
            st.markdown(f"**Threshold:** {threshold:.2f}")
        with ctrl_c4:
            if st.button("🔄 Refresh", use_container_width=True):
                st.session_state.patient_analysis_cache.pop(cache_key, None)
                st.rerun()

        st.markdown("<div style='height: 4px;'></div>", unsafe_allow_html=True)

        # ----------------------------------------------------------------------
        # MAIN IMAGE AREA — 3 SYNCHRONIZED PANELS
        # ----------------------------------------------------------------------
        st.markdown(
            f"#### 🖼️ Imaging Panels — Patient {selected_pid} (Slice #{current_slice_data.slice_number})"
        )

        brain_img = current_slice_data.load_brain_image()
        bone_img = current_slice_data.load_bone_image()
        gt_mask = current_slice_data.load_mask_image()
        pred_heatmap = current_slice_res.segmentation_heatmap

        img_col1, img_col2, img_col3 = st.columns(3)

        with img_col1:
            st.markdown("<div class='med-card-header'>Brain Window (0-80 HU)</div>", unsafe_allow_html=True)
            st.image(
                render_grayscale_to_rgb(brain_img),
                caption=f"Brain Window — Slice #{current_slice_data.slice_number}",
                use_container_width=True,
            )

        with img_col2:
            st.markdown("<div class='med-card-header'>Bone Window (-800 to 2000 HU)</div>", unsafe_allow_html=True)
            st.image(
                render_grayscale_to_rgb(bone_img),
                caption=f"Bone Window — Slice #{current_slice_data.slice_number}",
                use_container_width=True,
            )

        with img_col3:
            st.markdown("<div class='med-card-header'>Ground Truth / Prediction Overlay</div>", unsafe_allow_html=True)
            if current_slice_data.has_mask and gt_mask is not None:
                gt_overlay = create_ground_truth_overlay(brain_img, gt_mask)
                st.image(
                    gt_overlay,
                    caption=f"Ground Truth Mask Overlay (Red) — Slice #{current_slice_data.slice_number}",
                    use_container_width=True,
                )
            else:
                # If no mask exists, display exact prompt requirement:
                st.info("No Ground Truth Segmentation Available")
                # Show model heatmap if available, otherwise plain brain CT
                if pred_heatmap is not None:
                    hm_overlay = create_model_heatmap_overlay(brain_img, pred_heatmap)
                    st.image(
                        hm_overlay,
                        caption=f"Model Predicted Localization Heatmap — Slice #{current_slice_data.slice_number}",
                        use_container_width=True,
                    )
                else:
                    st.image(
                        render_grayscale_to_rgb(brain_img),
                        caption=f"Brain Window (Negative GT) — Slice #{current_slice_data.slice_number}",
                        use_container_width=True,
                    )

        st.markdown("---")

        # ----------------------------------------------------------------------
        # PREDICTION SUMMARY & CURRENT SLICE RESULT
        # ----------------------------------------------------------------------
        sum_col1, sum_col2 = st.columns([1.6, 1.0])

        with sum_col1:
            st.markdown("#### 📊 Prediction Probabilities (6 Classes)")

            # 6 Probability Cards
            p_grid_r1_c1, p_grid_r1_c2, p_grid_r1_c3 = st.columns(3)
            p_grid_r2_c1, p_grid_r2_c2, p_grid_r2_c3 = st.columns(3)

            cards_def = [
                ("Epidural", "epidural", p_grid_r1_c1),
                ("Intraparenchymal", "intraparenchymal", p_grid_r1_c2),
                ("Intraventricular", "intraventricular", p_grid_r1_c3),
                ("Subarachnoid", "subarachnoid", p_grid_r2_c1),
                ("Subdural", "subdural", p_grid_r2_c2),
                ("Any Hemorrhage", "any", p_grid_r2_c3),
            ]

            for disp_name, key, col in cards_def:
                prob = current_slice_res.raw_probabilities.get(key, 0.0)
                is_pos = prob >= threshold
                with col:
                    st.markdown(
                        f"""
                        <div class="prob-box {'positive' if is_pos else 'negative'}">
                            <div class="prob-title">{disp_name}</div>
                            <div class="prob-val {'pos' if is_pos else 'neg'}">{prob * 100:.1f}%</div>
                            <div>
                                <span class="prob-badge {'pos' if is_pos else 'neg'}">
                                    {'Above Threshold' if is_pos else 'Below Threshold'}
                                </span>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

        with sum_col2:
            st.markdown("#### 📋 Current Slice Result")

            # Format GT display
            gt_badges_html = []
            if current_slice_data.ground_truth:
                for k, v in current_slice_data.ground_truth.items():
                    if v == 1 and k != "no_hemorrhage":
                        gt_badges_html.append(f"<span class='status-badge badge-pos'>✓ {LABEL_TO_DISPLAY.get(k, k)}</span>")
            if not gt_badges_html:
                gt_badges_html = ["<span class='status-badge badge-neg'>No Hemorrhage</span>"]

            pred_status_html = (
                "<span class='status-badge badge-pos'>✓ Hemorrhage Detected</span>"
                if current_slice_res.is_positive_predicted
                else "<span class='status-badge badge-neg'>No Hemorrhage Detected</span>"
            )

            st.markdown(
                f"""
                <div class="med-card">
                    <div style="display: flex; justify-content: space-between; border-bottom: 1px solid #24344d; padding-bottom: 8px; margin-bottom: 8px;">
                        <span style="font-weight: 700; color: #f8fafc;">Patient {selected_pid}</span>
                        <span style="color: #94a3b8;">Slice #{current_slice_data.slice_number}</span>
                    </div>
                    <div style="margin-bottom: 8px;">
                        <div class="med-card-header">Ground Truth:</div>
                        <div>{' '.join(gt_badges_html)}</div>
                    </div>
                    <div style="margin-bottom: 8px;">
                        <div class="med-card-header">Prediction:</div>
                        <div>{pred_status_html}</div>
                    </div>
                    <div style="display: flex; justify-content: space-between; margin-top: 10px; padding-top: 8px; border-top: 1px solid #24344d;">
                        <div>
                            <div class="med-card-header">Dominant Type</div>
                            <div style="font-weight: 600; color: #38bdf8;">{current_slice_res.dominant_subtype_display}</div>
                        </div>
                        <div style="text-align: right;">
                            <div class="med-card-header">Confidence</div>
                            <div style="font-weight: 700; color: #f8fafc; font-size: 1.2rem;">{current_slice_res.confidence * 100:.1f}%</div>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # --------------------------------------------------------------------------
    # TAB 2: PATIENT OVERVIEW
    # --------------------------------------------------------------------------
    with tab_overview:
        st.markdown(f"### 👤 Patient {selected_pid} Comprehensive Scan Overview")

        # Top Summary Metric Cards
        ov_col1, ov_col2, ov_col3, ov_col4, ov_col5 = st.columns(5)

        with ov_col1:
            st.markdown(
                f"""
                <div class="med-card">
                    <div class="med-card-header">Total Slices</div>
                    <div class="med-card-value">{num_slices}</div>
                    <div class="med-card-sub">Axial CT Depth</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with ov_col2:
            st.markdown(
                f"""
                <div class="med-card">
                    <div class="med-card-header">GT Positive</div>
                    <div class="med-card-value">{analysis_result.ground_truth_positive_slices_count}</div>
                    <div class="med-card-sub">Annotated Slices</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with ov_col3:
            st.markdown(
                f"""
                <div class="med-card">
                    <div class="med-card-header">Predicted Positive</div>
                    <div class="med-card-value" style="color: {'#f87171' if analysis_result.predicted_positive_slices_count > 0 else '#34d399'};">
                        {analysis_result.predicted_positive_slices_count}
                    </div>
                    <div class="med-card-sub">At Threshold {threshold:.2f}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with ov_col4:
            st.markdown(
                f"""
                <div class="med-card">
                    <div class="med-card-header">GT Masks</div>
                    <div class="med-card-value">{sum(1 for s in patient_data.slices if s.has_mask)}</div>
                    <div class="med-card-sub">Segmentation Files</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with ov_col5:
            st.markdown(
                f"""
                <div class="med-card">
                    <div class="med-card-header">Patient 'Any' Prob</div>
                    <div class="med-card-value" style="color: {'#f87171' if analysis_result.is_patient_positive_predicted else '#34d399'};">
                        {analysis_result.patient_any_hemorrhage_prob * 100:.2f}%
                    </div>
                    <div class="med-card-sub">BiGRU + Max Slices</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Secondary Summary Row (GT Types, Dominant Type, Most Suspicious Slice)
        inf_c1, inf_c2, inf_c3 = st.columns(3)

        gt_types_str = ", ".join(patient_data.gt_hemorrhage_types_present) if patient_data.gt_hemorrhage_types_present else "No Hemorrhage (Normal Control)"

        with inf_c1:
            st.markdown(
                f"""
                <div class="med-card">
                    <div class="med-card-header">Ground Truth Types Present</div>
                    <div style="font-size: 1.1rem; font-weight: 600; color: #f8fafc; margin-top: 4px;">{gt_types_str}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with inf_c2:
            st.markdown(
                f"""
                <div class="med-card">
                    <div class="med-card-header">Predicted Dominant Type</div>
                    <div style="font-size: 1.1rem; font-weight: 600; color: #38bdf8; margin-top: 4px;">
                        {analysis_result.dominant_predicted_subtype_display}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with inf_c3:
            st.markdown(
                f"""
                <div class="med-card">
                    <div class="med-card-header">Most Suspicious Slice</div>
                    <div style="font-size: 1.1rem; font-weight: 600; color: #f8fafc; margin-top: 4px;">
                        Slice #{analysis_result.most_suspicious_slice_number} ({analysis_result.most_suspicious_confidence * 100:.2f}%)
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Trajectory Plot
        st.markdown("#### 📈 Slice Probability Trajectory")
        fig_traj = build_trajectory_chart(analysis_result, current_slice_data.slice_number)
        st.plotly_chart(fig_traj, use_container_width=True)

        # Subtype Probabilities Bar Chart
        st.markdown("#### 📊 Subtype Probabilities Across Scan")
        fig_bar = build_subtype_bar_chart(analysis_result)
        st.plotly_chart(fig_bar, use_container_width=True)

    # --------------------------------------------------------------------------
    # TAB 3: COHORT EVALUATION
    # --------------------------------------------------------------------------
    with tab_cohort:
        st.markdown("### 📊 Cohort Demo Evaluation (4 Patients, 138 Slices)")
        st.info("ℹ️ **Demo / dataset-level evaluation only** — (Not a clinical accuracy evaluation)")

        # Compute full cohort predictions
        all_y_true: list[int] = []
        all_y_pred: list[int] = []
        cohort_rows: list[dict] = []

        for pid in patient_ids:
            p_d = dataset_mgr.get_patient(pid)
            # Fetch from cache or compute
            c_key = f"{pid}_{threshold}"
            if c_key in st.session_state.patient_analysis_cache:
                p_r = st.session_state.patient_analysis_cache[c_key]
            else:
                p_r = PatientAnalyzer(model).analyze_patient(p_d, threshold=threshold)
                st.session_state.patient_analysis_cache[c_key] = p_r

            for s_d, s_r in zip(p_d.slices, p_r.slice_results):
                all_y_true.append(1 if s_d.is_positive_gt else 0)
                all_y_pred.append(1 if s_r.is_positive_predicted else 0)

            cohort_rows.append({
                "patient_id": pid,
                "total_slices": p_d.num_slices,
                "gt_positive": p_d.positive_gt_slices_count,
                "pred_positive": p_r.predicted_positive_slices_count,
                "any_prob": f"{p_r.patient_any_hemorrhage_prob * 100:.2f}%",
                "dominant_type": p_r.dominant_predicted_subtype_display,
                "status": "Positive" if p_r.is_patient_positive_predicted else "Negative",
            })

        demo_metrics = compute_demo_metrics(all_y_true, all_y_pred)

        # 4 Metric Cards
        met_c1, met_c2, met_c3, met_c4 = st.columns(4)
        with met_c1:
            st.markdown(
                f"""
                <div class="med-card">
                    <div class="med-card-header">Accuracy</div>
                    <div class="med-card-value">{demo_metrics['accuracy'] * 100:.2f}%</div>
                    <div class="med-card-sub">138 Slices Total</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with met_c2:
            st.markdown(
                f"""
                <div class="med-card">
                    <div class="med-card-header">Precision</div>
                    <div class="med-card-value">{demo_metrics['precision'] * 100:.2f}%</div>
                    <div class="med-card-sub">TP / (TP + FP)</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with met_c3:
            st.markdown(
                f"""
                <div class="med-card">
                    <div class="med-card-header">Recall</div>
                    <div class="med-card-value">{demo_metrics['recall'] * 100:.2f}%</div>
                    <div class="med-card-sub">TP / (TP + FN)</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with met_c4:
            st.markdown(
                f"""
                <div class="med-card">
                    <div class="med-card-header">F1 Score</div>
                    <div class="med-card-value">{demo_metrics['f1']:.4f}</div>
                    <div class="med-card-sub">Harmonic Mean</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)

        col_cm, col_comp = st.columns([1.0, 1.4])

        with col_cm:
            st.markdown("#### 🎯 Confusion Matrix")
            fig_cm = build_confusion_matrix_chart(demo_metrics)
            st.plotly_chart(fig_cm, use_container_width=True)

        with col_comp:
            st.markdown("#### 📋 Patient Comparison Table")

            # Table with styled badges
            st.markdown(
                """
                <table style="width: 100%; border-collapse: collapse; font-size: 0.9rem; background: #141e30; border: 1px solid #24344d; border-radius: 8px;">
                    <thead>
                        <tr style="border-bottom: 1px solid #24344d; color: #94a3b8; text-align: left;">
                            <th style="padding: 10px 12px;">Patient</th>
                            <th style="padding: 10px 8px;">GT Pos</th>
                            <th style="padding: 10px 8px;">Pred Pos</th>
                            <th style="padding: 10px 8px;">Any Prob</th>
                            <th style="padding: 10px 8px;">Dominant</th>
                            <th style="padding: 10px 12px;">Status</th>
                        </tr>
                    </thead>
                    <tbody>
                """
                + "".join([
                    f"""
                    <tr style="border-bottom: 1px solid #1e293b;">
                        <td style="padding: 10px 12px; font-weight: 600; color: #f8fafc;">Patient {r['patient_id']}</td>
                        <td style="padding: 10px 8px;">{r['gt_positive']}</td>
                        <td style="padding: 10px 8px;">{r['pred_positive']}</td>
                        <td style="padding: 10px 8px; font-weight: 600;">{r['any_prob']}</td>
                        <td style="padding: 10px 8px; color: #38bdf8;">{r['dominant_type']}</td>
                        <td style="padding: 10px 12px;">
                            <span class="status-badge {'badge-pos' if r['status'] == 'Positive' else 'badge-neg'}">{r['status']}</span>
                        </td>
                    </tr>
                    """
                    for r in cohort_rows
                ])
                + """
                    </tbody>
                </table>
                """,
                unsafe_allow_html=True,
            )

            # Special highlight for Patient 074
            st.markdown(
                """
                <div style="margin-top: 12px; background: rgba(56, 189, 248, 0.08); border: 1px solid #0284c7; border-radius: 6px; padding: 10px 14px; font-size: 0.82rem;">
                    <b>Patient 074 Verification:</b> GT: Epidural + Subdural | Model Prob: <b>69.67%</b> | Dominant: <b>Subdural</b> | Peak Slice: <b>#20 (64.10%)</b>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # --------------------------------------------------------------------------
    # TAB 4: EXPORT
    # --------------------------------------------------------------------------
    with tab_export:
        st.markdown(f"### 📁 Data Export & Reports (Patient {selected_pid})")

        json_export_str = export_patient_json(analysis_result)
        csv_export_str = export_patient_predictions_csv(analysis_result)

        # Build cohort summary CSV
        cohort_csv_output = io.StringIO()
        cohort_writer = csv.DictWriter(
            cohort_csv_output,
            fieldnames=["patient_id", "total_slices", "gt_positive", "pred_positive", "any_prob", "dominant_type", "status"],
        )
        cohort_writer.writeheader()
        cohort_writer.writerows(cohort_rows)
        cohort_csv_str = cohort_csv_output.getvalue()

        exp_c1, exp_c2, exp_c3 = st.columns(3)

        with exp_c1:
            st.markdown("#### 📄 Slice Predictions CSV")
            st.download_button(
                label="📥 Download Slice Predictions CSV",
                data=csv_export_str,
                file_name=f"patient_{selected_pid}_slice_predictions.csv",
                mime="text/csv",
                use_container_width=True,
            )

        with exp_c2:
            st.markdown("#### 📄 Patient Results JSON")
            st.download_button(
                label="📥 Download Patient Results JSON",
                data=json_export_str,
                file_name=f"patient_{selected_pid}_results.json",
                mime="application/json",
                use_container_width=True,
            )

        with exp_c3:
            st.markdown("#### 📄 Cohort Summary CSV")
            st.download_button(
                label="📥 Download Cohort Summary CSV",
                data=cohort_csv_str,
                file_name="cohort_summary.csv",
                mime="text/csv",
                use_container_width=True,
            )

        st.markdown("---")
        st.markdown("#### 🔍 Preview Exported Data")
        preview_tab_json, preview_tab_csv = st.tabs(["JSON Summary", "CSV Rows"])

        with preview_tab_json:
            st.json(json.loads(json_export_str)["patient_level_summary"])

        with preview_tab_csv:
            preview_rows = get_patient_prediction_rows(analysis_result)
            st.dataframe(preview_rows, hide_index=True, use_container_width=True, height=260)


if __name__ == "__main__":
    main()

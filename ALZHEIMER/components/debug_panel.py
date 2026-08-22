"""
Engineering, research diagnostics, and QA panel (TAB 6).
"""

import json
from pathlib import Path
from typing import Optional

import ants
import numpy as np
import streamlit as st

from src.config import BUNDLE_DIR, MODEL_PARAMS, MODEL_PATH
from src.inference import PatientAnalysis
from src.segmentation.labels import (
    ALL_ROIS,
    HIPPOCAMPUS_LABELS,
    LABEL_MAP,
    VENTRICLE_LABELS,
    WHOLE_BRAIN_LABEL_IDS,
)
from src.visualization.viewer import create_overlay, get_axial_slice


def render_debug_panel_tab(analysis: Optional[PatientAnalysis]):
    """
    Render TAB 6: ⚙️ Research / Debug & QA engineering panel.
    """
    st.markdown("## ⚙️ Engineering Diagnostics & Quality Assurance (QA)")
    st.caption("Deep transparency into registration backends, model parameters, spatial coordinate transforms, and raw data.")

    # 1. System & Architecture QA Card
    with st.container(border=True):
        st.markdown("### 🔍 System Verification & Pipeline State")
        q1, q2, q3, q4 = st.columns(4)
        with q1:
            st.markdown(f"**Registration Backend:**<br>`ANTsPy` (v{ants.__version__})", unsafe_allow_html=True)
        with q2:
            st.markdown("**Measurement Space:**<br>`Native Physical Space`", unsafe_allow_html=True)
        with q3:
            st.markdown("**Label Mapping:**<br>`BrainCOLOR 133 Labels`", unsafe_allow_html=True)
        with q4:
            st.markdown("**Model:**<br>`UNesT Large (87.2M params)`", unsafe_allow_html=True)

    if analysis is None or not analysis.visit_results:
        st.info("💡 Run pipeline analysis on a patient to inspect visit transforms, intermediate representations, and QA overlays.")
        return

    # 2. Per-Visit QA Summary Table
    st.markdown("### 📋 Visit Normalization & Segmentation QA")
    qa_rows = []
    for vr in analysis.visit_results:
        qa_rows.append({
            "Visit": vr.visit_id,
            "MNI305 Registration": "✓ Success (ANTsPy Affine)" if vr.mni305_registered_path else "Pending",
            "MNI305 Segmentation": "✓ Available" if vr.segmentation_mni305 is not None else "Pending",
            "Native Segmentation": "✓ Available (genericLabel)" if vr.segmentation_native is not None else "Pending",
            "Native Matrix": str(vr.mri.shape),
            "Native Spacing (mm)": f"{vr.mri.spacing[0]:.2f} × {vr.mri.spacing[1]:.2f} × {vr.mri.spacing[2]:.2f}",
            "Detected Labels": f"{len(np.unique(vr.segmentation_native)) if vr.segmentation_native is not None else '—'} / 133",
        })
    st.dataframe(qa_rows, use_container_width=True, hide_index=True)

    # 3. Interactive QA Visual Inspection for Specific ROIs
    st.markdown("### 🔬 Multi-Visit Interactive QA Overlay Inspector")
    st.caption("Side-by-side visual QA across all visits for suspicious or critical anatomical structures.")

    qa_roi_options = {
        "Hippocampus (Bilateral)": [HIPPOCAMPUS_LABELS["left"], HIPPOCAMPUS_LABELS["right"]],
        "Left Hippocampus": [HIPPOCAMPUS_LABELS["left"]],
        "Right Hippocampus": [HIPPOCAMPUS_LABELS["right"]],
        "Ventricular System": list(VENTRICLE_LABELS.values()),
        "Whole Brain Parenchyma": WHOLE_BRAIN_LABEL_IDS,
    }
    for roi_k, roi_v in ALL_ROIS.items():
        if roi_k not in qa_roi_options:
            qa_roi_options[roi_k] = list(roi_v.values())

    selected_qa_roi = st.selectbox(
        "Select ROI for Multi-Visit QA",
        list(qa_roi_options.keys()),
        index=0,
        key="qa_roi_select",
    )

    qa_slice_ratio = st.slider("Relative Slice Depth", 0.1, 0.9, 0.5, 0.05, key="qa_slice_slider")
    target_lids = qa_roi_options[selected_qa_roi]

    cols_qa = st.columns(len(analysis.visit_results))
    for vr, col in zip(analysis.visit_results, cols_qa):
        with col:
            st.markdown(f"#### Visit `{vr.visit_id}`")
            if vr.segmentation_native is not None:
                max_s = vr.mri.data.shape[2] - 1
                s_idx = int(max_s * qa_slice_ratio)
                m_slice = get_axial_slice(vr.mri.data, s_idx)
                s_slice = get_axial_slice(vr.segmentation_native, s_idx)

                # Filter for target ROI
                filtered = np.zeros_like(s_slice)
                for lid in target_lids:
                    filtered[s_slice == lid] = lid

                overlay_qa = create_overlay(m_slice, filtered, alpha=0.55)
                st.image(overlay_qa, caption=f"Slice {s_idx} ({vr.visit_id})", use_container_width=True)
                if vr.volumes:
                    st.caption(f"Native Spacing: `{vr.mri.spacing}` mm")

    st.markdown("---")

    # Section A: Input Geometry & Metadata
    with st.expander("A) 📥 Input MRI Geometry & Quality Metrics", expanded=False):
        for vr in analysis.visit_results:
            st.markdown(f"#### Visit: `{vr.visit_id}`")
            m = vr.mri
            st.json({
                "source_file": m.path,
                "matrix_dimensions": list(m.shape),
                "voxel_spacing_mm": list(m.spacing),
                "voxel_volume_mm3": m.voxel_volume_mm3,
                "orientation": m.orientation,
                "datatype": str(m.dtype),
                "physical_span_mm": list(m.physical_dimensions_mm),
            })

    # Section B: MNI305 Normalization & Transforms
    with st.expander("B) 🌐 MNI305 Registration & Preprocessing (ANTsPy)", expanded=False):
        for vr in analysis.visit_results:
            st.markdown(f"#### Visit: `{vr.visit_id}`")
            if vr.mni305_registered_path:
                st.markdown(f"- **MNI305 Registered NIfTI:** `{vr.mni305_registered_path}`")
                if vr.mni305_data is not None:
                    col_m1, col_m2 = st.columns([1, 1])
                    with col_m1:
                        mid_s = get_axial_slice(vr.mni305_data)
                        norm_s = (mid_s - mid_s.min()) / (mid_s.max() - mid_s.min() + 1e-8)
                        st.image(norm_s, caption="MNI305 Normalized Volume (Mid-Axial)", use_container_width=True)
                    with col_m2:
                        st.json({
                            "registration_backend": "ANTsPy",
                            "antspy_version": ants.__version__,
                            "mni_shape": list(vr.mni305_data.shape),
                            "mni_affine": vr.mni305_affine.tolist() if vr.mni305_affine is not None else None,
                        })

    # Section C: UNesT Model Architecture
    with st.expander("C) 🧠 UNesT Model Configuration & Checkpoint", expanded=False):
        st.json({
            "model_name": "wholeBrainSeg_Large_UNEST_segmentation",
            "model_path": str(MODEL_PATH),
            "bundle_dir": str(BUNDLE_DIR),
            "architecture_parameters": MODEL_PARAMS,
            "sliding_window": {
                "roi_size": [96, 96, 96],
                "overlap": 0.7,
                "mode": "gaussian",
            },
        })

    # Section D: Raw JSON Payloads
    with st.expander("D) 📋 Raw Output JSON Payloads", expanded=False):
        if analysis.history:
            st.markdown("#### `patient_history.json`")
            st.json({
                "patient_id": analysis.history.patient_id,
                "num_visits": analysis.history.num_visits,
                "measurement_space": analysis.history.measurement_space,
                "visits": analysis.history.visits,
                "progression": analysis.history.progression,
                "first_to_last": analysis.history.first_to_last,
            })

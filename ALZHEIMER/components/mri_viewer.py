"""
Interactive 2D/3D MRI & Segmentation Slice Viewer (TAB 2).
"""

from typing import List, Optional

import numpy as np
import streamlit as st

from src.inference import PatientAnalysis, VisitResult
from src.segmentation.labels import (
    AMYGDALA_LABELS,
    ENTORHINAL_LABELS,
    HIPPOCAMPUS_LABELS,
    INFERIOR_TEMPORAL_LABELS,
    LABEL_MAP,
    MIDDLE_TEMPORAL_LABELS,
    PARAHIPPOCAMPAL_LABELS,
    PRECUNEUS_LABELS,
    SUPERIOR_TEMPORAL_LABELS,
    TEMPORAL_POLE_LABELS,
    VENTRICLE_LABELS,
    WHOLE_BRAIN_LABEL_IDS,
)
from src.visualization.viewer import create_overlay, get_axial_slice

# ROI Highlighting Preset Map
ROI_HIGHLIGHT_MAP = {
    "All Structures (BrainCOLOR 133 Protocol)": None,
    "Hippocampus (Bilateral)": [HIPPOCAMPUS_LABELS["left"], HIPPOCAMPUS_LABELS["right"]],
    "Left Hippocampus": [HIPPOCAMPUS_LABELS["left"]],
    "Right Hippocampus": [HIPPOCAMPUS_LABELS["right"]],
    "Ventricular System": list(VENTRICLE_LABELS.values()),
    "Whole Brain Parenchyma": WHOLE_BRAIN_LABEL_IDS,
    "Entorhinal Cortex": list(ENTORHINAL_LABELS.values()),
    "Parahippocampal Gyrus": list(PARAHIPPOCAMPAL_LABELS.values()),
    "Precuneus": list(PRECUNEUS_LABELS.values()),
    "Amygdala": list(AMYGDALA_LABELS.values()),
    "Superior Temporal Gyrus": list(SUPERIOR_TEMPORAL_LABELS.values()),
    "Middle Temporal Gyrus": list(MIDDLE_TEMPORAL_LABELS.values()),
    "Inferior Temporal Gyrus": list(INFERIOR_TEMPORAL_LABELS.values()),
    "Temporal Pole": list(TEMPORAL_POLE_LABELS.values()),
}


def _filter_segmentation_for_roi(seg_slice: np.ndarray, target_labels: Optional[List[int]]) -> np.ndarray:
    """Filter 2D segmentation slice to keep only target ROI labels."""
    if target_labels is None:
        return seg_slice
    filtered = np.zeros_like(seg_slice)
    for lid in target_labels:
        mask = seg_slice == lid
        filtered[mask] = lid
    return filtered


def render_mri_viewer_tab(analysis: Optional[PatientAnalysis], selected_visits: list):
    """
    Render TAB 2: 🖼️ MRI Viewer with slice navigation, ROI highlighting, and Raw vs Validated comparison.
    """
    st.markdown("## 🖼️ Neuroimaging MRI & Segmentation Inspection")
    st.caption("Axial plane slice exploration in native patient space with multi-structure overlay.")

    if analysis is None or not analysis.visit_results:
        st.info("💡 Run pipeline analysis to inspect segmentations and ROI overlays.")
        if selected_visits:
            st.markdown("### Pre-Inference Native MRI Viewer")
            v_tabs = st.tabs([f"Visit: {v['visit_id']}" for v in selected_visits])
            for v, vtab in zip(selected_visits, v_tabs):
                with vtab:
                    from src.io.loader import load_mri
                    try:
                        mri = load_mri(v["mri_path"])
                        max_s = mri.data.shape[2] - 1
                        slice_idx = st.slider(
                            f"Axial Slice ({v['visit_id']})",
                            0, max_s, max_s // 2,
                            key=f"pre_slice_{v['visit_id']}",
                        )
                        m_slice = get_axial_slice(mri.data, slice_idx)
                        norm_slice = (m_slice - m_slice.min()) / (m_slice.max() - m_slice.min() + 1e-8)
                        st.image(norm_slice, caption=f"Native T1 MRI - Axial Slice {slice_idx}", use_container_width=True)
                    except Exception as e:
                        st.error(f"Failed to load MRI: {e}")
        return

    # Multi-visit tabs for analyzed visits
    visit_tabs = st.tabs([f"Visit: {vr.visit_id}" for vr in analysis.visit_results])

    for vr, vtab in zip(analysis.visit_results, visit_tabs):
        with vtab:
            col_ctrl, col_display = st.columns([1, 2], gap="medium")

            # Native MRI
            mri_vol = vr.mri.data
            max_slice = mri_vol.shape[2] - 1
            mid_slice = max_slice // 2

            with col_ctrl:
                st.markdown("#### Viewer Settings")
                slice_idx = st.slider(
                    "Axial Slice",
                    min_value=0,
                    max_value=max_slice,
                    value=mid_slice,
                    key=f"view_slider_{vr.visit_id}",
                    help="Navigate through axial cross-sections.",
                )

                # Segmentation Version Selector (Raw vs Validated)
                seg_ver = st.selectbox(
                    "Segmentation Mask Version",
                    ["Validated (Post-processed)", "Raw (Model Output)", "Difference (Filtered Out)"],
                    index=0,
                    key=f"seg_ver_{vr.visit_id}",
                    help="Compare raw UNesT output against post-processed mask with false positives removed.",
                )

                # Select active volume based on choice
                if seg_ver == "Raw (Model Output)" and vr.segmentation_native_raw is not None:
                    seg_vol = vr.segmentation_native_raw
                elif seg_ver == "Difference (Filtered Out)" and vr.segmentation_native_raw is not None and vr.segmentation_native_validated is not None:
                    # Show voxels present in raw but removed in validated
                    diff_mask = (vr.segmentation_native_raw > 0) & (vr.segmentation_native_validated == 0)
                    seg_vol = np.zeros_like(vr.segmentation_native_raw)
                    seg_vol[diff_mask] = vr.segmentation_native_raw[diff_mask]
                else:
                    seg_vol = vr.segmentation_native_validated if vr.segmentation_native_validated is not None else vr.segmentation_native

                display_mode = st.radio(
                    "Display Mode",
                    ["Original MRI", "Segmentation Mask", "Overlay (MRI + Segmentation)"],
                    index=2 if seg_vol is not None else 0,
                    key=f"view_mode_{vr.visit_id}",
                )

                opacity = 0.45
                if "Overlay" in display_mode:
                    opacity = st.slider(
                        "Segmentation Opacity",
                        min_value=0.05,
                        max_value=1.0,
                        value=0.45,
                        step=0.05,
                        key=f"view_opacity_{vr.visit_id}",
                    )

                selected_roi_name = st.selectbox(
                    "Highlight Region of Interest (ROI)",
                    list(ROI_HIGHLIGHT_MAP.keys()),
                    index=0,
                    key=f"roi_sel_{vr.visit_id}",
                    help="Isolate specific structures for visual inspection.",
                )

                st.markdown("---")
                # QA Summary Badge
                if vr.quality_report:
                    qr = vr.quality_report
                    status_col = "#22c55e" if qr["status"] == "pass" else "#f59e0b" if qr["status"] == "warning" else "#ef4444"
                    st.markdown(
                        f"""
                        <div style="background:#0f172a; border:1px solid #334155; border-left:4px solid {status_col}; padding:8px 12px; border-radius:6px; margin-bottom:10px;">
                            <div style="font-size:0.75rem; color:#94a3b8; font-weight:700;">SEGMENTATION QA STATUS</div>
                            <div style="font-size:1.1rem; font-weight:800; color:{status_col}; text-transform:uppercase;">{qr['status']}</div>
                            <div style="font-size:0.75rem; color:#cbd5e1;">Removed false positives: {qr['metrics'].get('removed_hippocampus_voxels', 0)} voxels ({qr['metrics'].get('percent_removed', 0):.1f}%)</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                st.markdown(
                    f"""
                    <div style="font-size:0.82rem; color:#94a3b8; line-height:1.5;">
                        <strong>Volume Matrix:</strong> {mri_vol.shape}<br>
                        <strong>Voxel Spacing:</strong> {vr.mri.spacing} mm<br>
                        <strong>Orientation:</strong> {vr.mri.orientation}<br>
                        <strong>Coordinate Space:</strong> Native Space
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            with col_display:
                mri_slice = get_axial_slice(mri_vol, slice_idx)

                if display_mode == "Original MRI" or seg_vol is None:
                    norm_slice = (mri_slice - mri_slice.min()) / (mri_slice.max() - mri_slice.min() + 1e-8)
                    st.image(
                        norm_slice,
                        caption=f"Native T1 MRI — Axial Slice {slice_idx}/{max_slice} ({vr.visit_id})",
                        use_container_width=True,
                    )

                elif display_mode == "Segmentation Mask":
                    seg_slice = get_axial_slice(seg_vol, slice_idx)
                    target_labels = ROI_HIGHLIGHT_MAP[selected_roi_name]
                    filtered_seg = _filter_segmentation_for_roi(seg_slice, target_labels)

                    blank_bg = np.zeros_like(mri_slice)
                    seg_rgb = create_overlay(blank_bg, filtered_seg, alpha=1.0)
                    st.image(
                        seg_rgb,
                        caption=f"UNesT Parcellation ({seg_ver}) [{selected_roi_name}] — Slice {slice_idx} ({vr.visit_id})",
                        use_container_width=True,
                    )

                else:  # Overlay
                    seg_slice = get_axial_slice(seg_vol, slice_idx)
                    target_labels = ROI_HIGHLIGHT_MAP[selected_roi_name]
                    filtered_seg = _filter_segmentation_for_roi(seg_slice, target_labels)

                    overlay_rgb = create_overlay(mri_slice, filtered_seg, alpha=opacity)
                    st.image(
                        overlay_rgb,
                        caption=f"Overlay ({seg_ver}) [{selected_roi_name}] — Axial Slice {slice_idx}/{max_slice} ({vr.visit_id})",
                        use_container_width=True,
                    )

"""
Patient Analyzer main dashboard component (TAB 1).
"""

from pathlib import Path
from typing import Optional

import streamlit as st
from PIL import Image

from src.inference import PatientAnalysis, VisitResult
from src.io.loader import load_mri
from src.visualization.viewer import get_axial_slice


def render_patient_analyzer_tab(
    analysis: Optional[PatientAnalysis],
    patient_id: str,
    selected_visits: list,
):
    """
    Render TAB 1: 🧠 Patient Analyzer dashboard.

    Args:
        analysis: Completed PatientAnalysis object or None.
        patient_id: Patient identifier.
        selected_visits: List of visit dictionaries selected by user.
    """
    st.markdown(f"## 🧠 Patient Dashboard: `{patient_id}`")

    num_selected = len(selected_visits) if selected_visits else 0
    is_analyzed = analysis is not None and len(analysis.visit_results) > 0

    # Top KPI Metrics row
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Patient ID", patient_id)
    with col2:
        st.metric("Selected Visits", num_selected)
    with col3:
        status_text = "Completed" if is_analyzed else "Ready / Pending"
        st.metric("Pipeline Status", status_text)
    with col4:
        if is_analyzed:
            st.metric("Inference Time", f"{analysis.elapsed_seconds:.1f} s")
        else:
            st.metric("Inference Time", "—")

    st.markdown("---")

    if not is_analyzed:
        st.info(
            "💡 **Visits loaded.** Click **'🚀 Run Analysis'** in the sidebar to execute "
            "MNI305 alignment, UNesT 133-structure segmentation, and native-space volume calibration."
        )

        st.markdown("### 📷 Original MRI Visit Previews")
        if selected_visits:
            cols = st.columns(min(len(selected_visits), 4))
            for idx, v in enumerate(selected_visits):
                with cols[idx % len(cols)]:
                    st.markdown(f"#### Visit: `{v['visit_id']}`")
                    preview_rendered = False
                    if v.get("preview_path") and Path(v["preview_path"]).exists():
                        try:
                            img = Image.open(v["preview_path"])
                            st.image(img, caption=f"Original Preview ({v['visit_id']})", use_container_width=True)
                            preview_rendered = True
                        except Exception:
                            pass

                    if not preview_rendered:
                        try:
                            mri = load_mri(v["mri_path"])
                            mid_slice = get_axial_slice(mri.data)
                            st.image(mid_slice, caption=f"Mid-Axial Slice ({v['visit_id']})", clamp=True, use_container_width=True)
                        except Exception as e:
                            st.warning(f"Preview unavailable: {e}")

                    st.caption(f"📁 `{Path(v['mri_path']).name}`")
        return

    # If analyzed, render side-by-side visit cards
    st.markdown("### 📋 Analyzed Visits Summary (Native Physical Space)")

    cols = st.columns(min(len(analysis.visit_results), 3))

    for idx, vr in enumerate(analysis.visit_results):
        with cols[idx % len(cols)]:
            with st.container(border=True):
                st.markdown(f"### Visit `{vr.visit_id}`")
                if vr.quality_report:
                    qr = vr.quality_report
                    q_col = "#10b981" if qr["status"] == "pass" else "#f59e0b" if qr["status"] == "warning" else "#ef4444"
                    st.markdown(f'<span style="color:{q_col}; font-weight:700; font-size:0.82rem;">QA STATUS: {qr["status"].upper()}</span>', unsafe_allow_html=True)
                else:
                    st.markdown('<span style="color:#10b981; font-weight:600; font-size:0.85rem;">✓ UNesT Segmentation Completed</span>', unsafe_allow_html=True)
                st.markdown("---")

                # MRI Preview Thumbnail
                if vr.preview_path and Path(vr.preview_path).exists():
                    img = Image.open(vr.preview_path)
                    st.image(img, caption=f"Original T1 Preview ({vr.visit_id})", use_container_width=True)
                else:
                    mid_slice = get_axial_slice(vr.mri.data)
                    st.image(mid_slice, caption=f"Native T1 Axial ({vr.visit_id})", clamp=True, use_container_width=True)

                st.markdown("---")

                if vr.volumes:
                    v = vr.volumes
                    st.markdown(
                        f"""
                        <div style="line-height:1.6; font-size:0.92rem;">
                            <strong>Hippocampus (Total):</strong> <span style="color:#38bdf8; font-weight:700;">{v.hippocampus.volume_ml:.2f} mL</span><br>
                            <span style="font-size:0.8rem; color:#94a3b8; margin-left:12px;">(L: {v.hippocampus.components.get('left', {}).get('volume_ml', 0):.2f} mL | R: {v.hippocampus.components.get('right', {}).get('volume_ml', 0):.2f} mL)</span><br>
                            <strong>Whole Brain Tissue:</strong> <span style="color:#4ade80; font-weight:700;">{v.whole_brain.volume_ml:.1f} mL</span><br>
                            <strong>Ventricular System:</strong> <span style="color:#f59e0b; font-weight:700;">{v.ventricles.volume_ml:.2f} mL</span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                else:
                    st.warning("Volume data unavailable for this visit.")

                st.caption(f"Geometry: {vr.mri.shape} | Voxel: {vr.mri.spacing} mm")

"""
Patient history timeline and multi-format data export component (TAB 5).
"""

import json
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st
from PIL import Image

from src.inference import PatientAnalysis
from src.visualization.viewer import get_axial_slice


def render_patient_history_tab(analysis: Optional[PatientAnalysis]):
    """
    Render TAB 5: 🗂️ Patient History timeline and export options.
    """
    st.markdown("## 🗂️ Patient Longitudinal History & Data Exports")
    st.caption("Complete chronological record and export center for research archives.")

    if analysis is None or not analysis.visit_results:
        st.info("💡 Complete analysis to generate the patient longitudinal history.")
        return

    history = analysis.history
    if not history:
        st.warning("No history record found.")
        return

    # 1. Chronological Timeline Cards
    st.markdown("### ⏳ Chronological Visit Progression")

    for idx, vr in enumerate(analysis.visit_results):
        with st.container(border=True):
            col_th, col_info = st.columns([1, 3], gap="medium")

            with col_th:
                if vr.preview_path and Path(vr.preview_path).exists():
                    img = Image.open(vr.preview_path)
                    st.image(img, caption=f"Visit {vr.visit_id}", use_container_width=True)
                else:
                    mid_s = get_axial_slice(vr.mri.data)
                    st.image(mid_s, caption=f"Visit {vr.visit_id}", clamp=True, use_container_width=True)

            with col_info:
                st.markdown(f"### Visit `{vr.visit_id}` (Index #{vr.visit_number})")
                if vr.volumes:
                    v = vr.volumes
                    st.markdown(
                        f"- **Hippocampus (Total):** `{v.hippocampus.volume_ml:.2f} mL` (Left: {v.hippocampus.components.get('left', {}).get('volume_ml', 0):.2f} mL, Right: {v.hippocampus.components.get('right', {}).get('volume_ml', 0):.2f} mL)\n"
                        f"- **Whole Brain Parenchyma:** `{v.whole_brain.volume_ml:.1f} mL`\n"
                        f"- **Ventricular System:** `{v.ventricles.volume_ml:.2f} mL`\n"
                        f"- **Entorhinal Cortex:** `{v.secondary_rois.get('Entorhinal Cortex', type('', (), {'volume_ml': 0})).volume_ml:.2f} mL`\n"
                        f"- **Parahippocampal Gyrus:** `{v.secondary_rois.get('Parahippocampal Gyrus', type('', (), {'volume_ml': 0})).volume_ml:.2f} mL`"
                    )
                st.caption(f"📁 Source MRI: `{Path(vr.mri_path).name}` | Matrix: `{vr.mri.shape}` | Spacing: `{vr.mri.spacing}` mm")

        if idx < len(analysis.visit_results) - 1:
            next_vr = analysis.visit_results[idx + 1]
            det_info = ""
            if analysis.progression and idx < len(analysis.progression.consecutive_pairs):
                cp = analysis.progression.consecutive_pairs[idx]
                det_info = f"<span style='background:#1e293b; border:1px solid #38bdf8; padding:4px 10px; border-radius:12px; font-size:0.8rem; font-weight:600; color:#38bdf8;'>Structural Deterioration: {cp.structural_deterioration_percent:.1f}% ({cp.structural_deterioration_level})</span>"

            st.markdown(
                f"""
                <div style='text-align:center; margin:8px 0;'>
                    <div style='font-size:1.2rem; color:#38bdf8; line-height:1;'>↓</div>
                    {det_info}
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("---")

    # 2. File Download Center
    st.markdown("### 💾 Research Export & Downloads Center")

    d_col1, d_col2 = st.columns(2)

    with d_col1:
        st.markdown("#### 📄 JSON & CSV Metrics")

        # Patient History JSON
        history_json_str = json.dumps(
            {
                "patient_id": history.patient_id,
                "num_visits": history.num_visits,
                "analysis_timestamp": history.analysis_timestamp,
                "model": history.model_name,
                "model_version": history.model_version,
                "measurement_space": history.measurement_space,
                "visits": history.visits,
                "progression": history.progression,
                "first_to_last": history.first_to_last,
                "disclaimer": history.disclaimer,
            },
            indent=2,
        )
        st.download_button(
            label="📥 Download patient_history.json",
            data=history_json_str,
            file_name=f"{analysis.patient_id}_patient_history.json",
            mime="application/json",
            use_container_width=True,
        )

        # Progression JSON
        prog_json_str = json.dumps(
            {
                "patient_id": analysis.patient_id,
                "consecutive": history.progression,
                "first_to_last": history.first_to_last,
                "disclaimer": history.disclaimer,
            },
            indent=2,
        )
        st.download_button(
            label="📥 Download progression.json",
            data=prog_json_str,
            file_name=f"{analysis.patient_id}_progression.json",
            mime="application/json",
            use_container_width=True,
        )

        # Volumetric CSV export
        csv_rows = []
        for vr in analysis.visit_results:
            if vr.volumes:
                row = {
                    "Patient_ID": analysis.patient_id,
                    "Visit_ID": vr.visit_id,
                    "Voxel_Spacing_mm": str(vr.mri.spacing),
                    "Measurement_Space": "native",
                    "Hippocampus_Total_mL": vr.volumes.hippocampus.volume_ml,
                    "Hippocampus_Left_mL": vr.volumes.hippocampus.components.get("left", {}).get("volume_ml", 0.0),
                    "Hippocampus_Right_mL": vr.volumes.hippocampus.components.get("right", {}).get("volume_ml", 0.0),
                    "Whole_Brain_mL": vr.volumes.whole_brain.volume_ml,
                    "Ventricles_Total_mL": vr.volumes.ventricles.volume_ml,
                }
                for s_name, s_v in vr.volumes.secondary_rois.items():
                    clean_name = s_name.replace(" ", "_")
                    row[f"{clean_name}_mL"] = s_v.volume_ml
                csv_rows.append(row)

        df_csv = pd.DataFrame(csv_rows)
        st.download_button(
            label="📥 Download Volumetric Measurements (CSV)",
            data=df_csv.to_csv(index=False),
            file_name=f"{analysis.patient_id}_volumes.csv",
            mime="text/csv",
            use_container_width=True,
        )

    with d_col2:
        st.markdown("#### 🧠 NIfTI Neuroimaging Masks")

        for vr in analysis.visit_results:
            st.markdown(f"**Visit `{vr.visit_id}`:**")

            # Native segmentation download
            if vr.segmentation_native_path and Path(vr.segmentation_native_path).exists():
                with open(vr.segmentation_native_path, "rb") as f:
                    st.download_button(
                        label=f"📥 Download Native Segmentation ({vr.visit_id})",
                        data=f.read(),
                        file_name=f"{analysis.patient_id}_{vr.visit_id}_seg_native.nii.gz",
                        mime="application/gzip",
                        key=f"dl_nat_{vr.visit_id}",
                    )

            # MNI305 segmentation download
            if vr.segmentation_mni305_path and Path(vr.segmentation_mni305_path).exists():
                with open(vr.segmentation_mni305_path, "rb") as f:
                    st.download_button(
                        label=f"📥 Download MNI305 Segmentation ({vr.visit_id})",
                        data=f.read(),
                        file_name=f"{analysis.patient_id}_{vr.visit_id}_seg_mni305.nii.gz",
                        mime="application/gzip",
                        key=f"dl_mni_{vr.visit_id}",
                    )

"""
Structural Volumetric Measurements Dashboard (TAB 3).
"""

from typing import Dict, List, Optional

import pandas as pd
import streamlit as st

from src.inference import PatientAnalysis


def render_roi_dashboard_tab(analysis: Optional[PatientAnalysis]):
    """
    Render TAB 3: 📊 Measurements volumetric dashboard.
    """
    st.markdown("## 📊 Quantitative Neuroanatomical Volumetry")
    st.caption("Morphometric measurements calibrated in Native Physical Patient Space.")

    if analysis is None or not analysis.visit_results:
        st.info("💡 Run analysis to compute volumetric measurements for each brain structure.")
        return

    # Check if volumes exist
    valid_results = [vr for vr in analysis.visit_results if vr.volumes is not None]
    if not valid_results:
        st.warning("No volumetric data found.")
        return

    st.markdown(
        """
        <div style="background:#1e293b; border-left:4px solid #38bdf8; padding:10px 14px; border-radius:4px; margin-bottom:18px; font-size:0.85rem;">
            <strong>Measurement Methodology:</strong> Volumes calculated in <strong>Native Patient Space</strong> 
            (<code>voxel_volume_mm3 = spacing_x × spacing_y × spacing_z</code>). 
            Segmentations transformed from MNI305 space to native geometry using label-safe nearest-neighbor interpolation.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 1. Primary Indicators Comparison Table
    st.markdown("### 🏆 Primary Alzheimer Structural Indicators")

    primary_rows = []

    # Hippocampus Left
    row_lh = {"Anatomical Structure": "Hippocampus (Left)"}
    for vr in valid_results:
        vol = vr.volumes.hippocampus.components.get("left", {}).get("volume_ml", 0.0)
        row_lh[f"{vr.visit_id} (mL)"] = f"{vol:.2f}"
    primary_rows.append(row_lh)

    # Hippocampus Right
    row_rh = {"Anatomical Structure": "Hippocampus (Right)"}
    for vr in valid_results:
        vol = vr.volumes.hippocampus.components.get("right", {}).get("volume_ml", 0.0)
        row_rh[f"{vr.visit_id} (mL)"] = f"{vol:.2f}"
    primary_rows.append(row_rh)

    # Hippocampus Total
    row_th = {"Anatomical Structure": "Hippocampus (Total Bilateral)"}
    for vr in valid_results:
        row_th[f"{vr.visit_id} (mL)"] = f"{vr.volumes.hippocampus.volume_ml:.2f}"
    primary_rows.append(row_th)

    # Ventricles Total
    row_vt = {"Anatomical Structure": "Ventricular System (Total)"}
    for vr in valid_results:
        row_vt[f"{vr.visit_id} (mL)"] = f"{vr.volumes.ventricles.volume_ml:.2f}"
    primary_rows.append(row_vt)

    # Ventricle Subcomponents
    vent_sub = [
        ("3rd_ventricle", "  └─ 3rd Ventricle"),
        ("4th_ventricle", "  └─ 4th Ventricle"),
        ("left_lateral_ventricle", "  └─ Left Lateral Ventricle"),
        ("right_lateral_ventricle", "  └─ Right Lateral Ventricle"),
        ("left_inf_lat_vent", "  └─ Left Inf Lateral Ventricle"),
        ("right_inf_lat_vent", "  └─ Right Inf Lateral Ventricle"),
    ]
    for comp_key, comp_label in vent_sub:
        row_comp = {"Anatomical Structure": comp_label}
        for vr in valid_results:
            vol = vr.volumes.ventricles.components.get(comp_key, {}).get("volume_ml", 0.0)
            row_comp[f"{vr.visit_id} (mL)"] = f"{vol:.2f}"
        primary_rows.append(row_comp)

    # Whole Brain
    row_wb = {"Anatomical Structure": "Whole Brain Tissue (Parenchyma)"}
    for vr in valid_results:
        row_wb[f"{vr.visit_id} (mL)"] = f"{vr.volumes.whole_brain.volume_ml:.1f}"
    primary_rows.append(row_wb)

    df_primary = pd.DataFrame(primary_rows)
    st.dataframe(df_primary, use_container_width=True, hide_index=True)

    st.markdown("---")

    # 2. Secondary ROIs Table
    st.markdown("### 🧩 Secondary Neuroanatomical ROIs")

    secondary_rows = []
    # Collect all secondary ROI keys
    first_vols = valid_results[0].volumes.secondary_rois
    for roi_name in sorted(first_vols.keys()):
        row = {"Anatomical Region": roi_name}
        for vr in valid_results:
            sec_res = vr.volumes.secondary_rois.get(roi_name)
            if sec_res:
                row[f"{vr.visit_id} (mL)"] = f"{sec_res.volume_ml:.2f}"
            else:
                row[f"{vr.visit_id} (mL)"] = "—"
        secondary_rows.append(row)

    df_secondary = pd.DataFrame(secondary_rows)
    st.dataframe(df_secondary, use_container_width=True, hide_index=True)

    # Voxel count breakdown expander
    with st.expander("🔍 Inspect Raw Voxel Counts & Geometry Details"):
        st.markdown("#### Native Voxel Counts per Visit")
        voxel_rows = []
        for vr in valid_results:
            v = vr.volumes
            voxel_rows.append({
                "Visit": vr.visit_id,
                "Voxel Spacing (mm)": f"{vr.mri.spacing[0]:.2f} × {vr.mri.spacing[1]:.2f} × {vr.mri.spacing[2]:.2f}",
                "Unit Voxel Vol (mm³)": f"{v.voxel_volume_mm3:.4f}",
                "Hippocampus Voxels": f"{v.hippocampus.voxel_count:,}",
                "Ventricle Voxels": f"{v.ventricles.voxel_count:,}",
                "Whole Brain Voxels": f"{v.whole_brain.voxel_count:,}",
            })
        st.dataframe(pd.DataFrame(voxel_rows), use_container_width=True, hide_index=True)

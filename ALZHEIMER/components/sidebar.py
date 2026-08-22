"""
Sidebar component for patient selection, visit filtering, uploads, and pipeline control.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import streamlit as st

from src.config import DATA_DIR
from src.io.loader import discover_patient_visits, discover_patients


def render_sidebar() -> dict:
    """
    Render the sidebar and return user selection state.

    Returns:
        dict with keys:
            - 'input_mode': 'Local OASIS Dataset' | 'Upload New MRI'
            - 'patient_id': str
            - 'patient_path': Optional[Path]
            - 'selected_visits': List[dict] (subset of discovered visits selected by user)
            - 'uploaded_files': List of uploaded file objects
            - 'device': 'cuda' | 'cpu' | None
            - 'run_analysis': bool
    """
    st.sidebar.markdown("## 🧠 Patient & Data Source")

    input_mode = st.sidebar.radio(
        "Input Mode",
        ["Local OASIS Dataset", "Upload New MRI"],
        index=0,
        help="Select pre-organized OASIS longitudinal datasets or upload external NIfTI / Analyze scans.",
    )

    patient_id = None
    patient_path = None
    selected_visits = []
    uploaded_files = []

    if input_mode == "Local OASIS Dataset":
        patients = discover_patients(DATA_DIR)
        if not patients:
            st.sidebar.error(f"No patients discovered in `{DATA_DIR}`.")
            return {"run_analysis": False}

        patient_options = {
            f"{p['patient_id']} ({p['num_visits']} visits)": p["path"]
            for p in patients
        }
        selected_label = st.sidebar.selectbox(
            "PATIENT",
            list(patient_options.keys()),
            help="Select an OASIS patient cohort directory.",
        )
        patient_path = Path(patient_options[selected_label])
        patient_id = patient_path.name

        # Dynamic visit discovery
        all_visits = discover_patient_visits(patient_path)

        st.sidebar.markdown("### VISITS")
        st.sidebar.caption("Select visits to include in analysis:")

        # Multi-visit selection checkboxes
        for v in all_visits:
            checked = st.sidebar.checkbox(
                f"Visit {v['visit_id']}",
                value=True,
                key=f"chk_visit_{patient_id}_{v['visit_id']}",
            )
            if checked:
                selected_visits.append(v)

        if not selected_visits:
            st.sidebar.warning("⚠️ Select at least one visit to proceed.")

    else:
        st.sidebar.markdown("### Upload MRI Scan(s)")
        uploaded_files = st.sidebar.file_uploader(
            "Upload .nii, .nii.gz, or .hdr/.img files",
            type=["nii", "gz", "hdr", "img"],
            accept_multiple_files=True,
            help="Support for single or multiple longitudinal NIfTI/Analyze scans.",
        )
        patient_id = st.sidebar.text_input("Patient ID", value="Uploaded_Patient")

    # Processing configuration
    st.sidebar.markdown("---")
    st.sidebar.markdown("### ⚙️ Compute Settings")
    device_opt = st.sidebar.selectbox(
        "Compute Device",
        ["cuda (Auto GPU with OOM fallback)", "cpu"],
        index=0,
        help="GPU acceleration (Quadro T2000) with automatic memory-safe fallback.",
    )
    device = "cpu" if "cpu" in device_opt.lower() else None

    st.sidebar.markdown("---")
    run_btn = st.sidebar.button(
        "🚀 Run Analysis",
        type="primary",
        use_container_width=True,
        help="Execute MNI305 alignment, UNesT 133-structure segmentation, and native volumetry.",
    )

    st.sidebar.markdown(
        """
        <div style="font-size:0.75rem; color:#94a3b8; margin-top:20px; line-height:1.4;">
            <strong>Research System</strong><br>
            Model: wholeBrainSeg_Large_UNEST<br>
            Mapping: BrainCOLOR 133 Labels<br>
            Space: Native Physical Volumetry
        </div>
        """,
        unsafe_allow_html=True,
    )

    return {
        "input_mode": input_mode,
        "patient_id": patient_id,
        "patient_path": patient_path,
        "selected_visits": selected_visits,
        "uploaded_files": uploaded_files,
        "device": device,
        "run_analysis": run_btn,
    }

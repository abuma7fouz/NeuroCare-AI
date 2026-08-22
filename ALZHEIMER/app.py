"""
🧠 Alzheimer MRI Analyzer — Production Streamlit Application

Modular Research GUI for Whole-Brain Segmentation, Native-Space Volumetry,
and Longitudinal Structural Neuroimaging Progression Analysis.
"""

from pathlib import Path

import streamlit as st

from components.debug_panel import render_debug_panel_tab
from components.history import render_patient_history_tab
from components.mri_viewer import render_mri_viewer_tab
from components.patient_selector import render_patient_analyzer_tab
from components.progression import render_progression_tab
from components.roi_dashboard import render_roi_dashboard_tab
from components.sidebar import render_sidebar
from src.config import ensure_dirs
from src.inference import PatientAnalysis, analyze_patient

# Page Configuration
st.set_page_config(
    page_title="Alzheimer MRI Analyzer",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Dark Research CSS Styling
st.markdown(
    """
    <style>
    /* Dark Research Theme */
    .stApp {
        background-color: #0b0f19;
        color: #f1f5f9;
    }
    .main-header {
        font-size: 2.1rem;
        font-weight: 700;
        color: #f8fafc;
        margin-bottom: 0.1rem;
    }
    .sub-header {
        font-size: 0.98rem;
        color: #94a3b8;
        margin-bottom: 1.2rem;
    }
    .metric-card {
        background-color: #1e293b;
        border: 1px solid #334155;
        border-radius: 8px;
        padding: 14px 18px;
        margin-bottom: 10px;
    }
    .metric-title {
        font-size: 0.8rem;
        font-weight: 600;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .metric-value {
        font-size: 1.7rem;
        font-weight: 700;
        color: #f8fafc;
    }
    .metric-sub {
        font-size: 0.78rem;
        color: #cbd5e1;
    }
    .disclaimer-box {
        background-color: #1e293b;
        border-left: 4px solid #f59e0b;
        padding: 12px 16px;
        border-radius: 4px;
        color: #fde68a;
        font-size: 0.86rem;
        margin-bottom: 18px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def main():
    ensure_dirs()

    # 1. Sidebar Component
    state = render_sidebar()

    # 2. Top Header
    st.markdown('<div class="main-header">🧠 Alzheimer MRI Analyzer</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Longitudinal Structural Brain MRI Analysis — Automated UNesT Whole-Brain Segmentation & Calibrated Native-Space Volumetry</div>',
        unsafe_allow_html=True,
    )

    # Mandatory Scientific Notice
    st.markdown(
        """
        <div class="disclaimer-box">
            <strong>⚠️ Research Notice:</strong> These MRI-derived structural measurements describe anatomical change over time 
            and are <strong>not independently diagnostic of Alzheimer's disease</strong>. Normal aging also causes structural brain changes.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Session State Initialization for cached analyses
    if "analyses_cache" not in st.session_state:
        st.session_state.analyses_cache = {}

    patient_id = state.get("patient_id", "Unknown")
    selected_visits = state.get("selected_visits", [])
    device = state.get("device")

    # Run Analysis Trigger
    if state.get("run_analysis"):
        if state["input_mode"] == "Local OASIS Dataset" and state.get("patient_path"):
            patient_path = state["patient_path"]
            with st.spinner(f"Executing UNesT 133-structure segmentation & native volumetry for {patient_id}..."):
                try:
                    # Pass the patient path to the central inference service
                    analysis_result = analyze_patient(
                        patient_path=patient_path,
                        device=device,
                    )
                    # Filter visit results to match user selection if subset was chosen
                    if selected_visits:
                        selected_ids = {v["visit_id"] for v in selected_visits}
                        analysis_result.visit_results = [
                            vr for vr in analysis_result.visit_results
                            if vr.visit_id in selected_ids
                        ]
                    st.session_state.analyses_cache[patient_id] = analysis_result
                    st.success(f"Analysis complete for {patient_id} in {analysis_result.elapsed_seconds:.1f}s!")
                except Exception as e:
                    st.error(f"❌ Analysis failed: {str(e)}")
                    with st.expander("Technical Error Details"):
                        st.exception(e)

        elif state["input_mode"] == "Upload New MRI" and state.get("uploaded_files"):
            import tempfile
            temp_root = Path(tempfile.mkdtemp(prefix="alzheimer_upload_"))
            patient_dir = temp_root / patient_id
            patient_dir.mkdir(parents=True, exist_ok=True)

            for idx, uf in enumerate(state["uploaded_files"], 1):
                v_dir = patient_dir / f"MR{idx}" / "original"
                v_dir.mkdir(parents=True, exist_ok=True)
                file_path = v_dir / uf.name
                with open(file_path, "wb") as f:
                    f.write(uf.getbuffer())

            with st.spinner(f"Processing uploaded MRI scans for {patient_id}..."):
                try:
                    analysis_result = analyze_patient(
                        patient_path=patient_dir,
                        device=device,
                    )
                    st.session_state.analyses_cache[patient_id] = analysis_result
                    st.success(f"Uploaded visits processed in {analysis_result.elapsed_seconds:.1f}s!")
                except Exception as e:
                    st.error(f"❌ Upload processing failed: {str(e)}")
                    with st.expander("Technical Error Details"):
                        st.exception(e)

    # Check for existing analysis in cache or on disk
    current_analysis: PatientAnalysis = st.session_state.analyses_cache.get(patient_id)

    # Auto-load from disk if output exists
    if current_analysis is None and state.get("patient_path"):
        out_dir = Path("outputs") / patient_id
        if (out_dir / "patient_history.json").exists():
            try:
                # Load pre-computed analysis quickly
                current_analysis = analyze_patient(
                    patient_path=state["patient_path"],
                    device=device,
                )
                if selected_visits:
                    selected_ids = {v["visit_id"] for v in selected_visits}
                    current_analysis.visit_results = [
                        vr for vr in current_analysis.visit_results
                        if vr.visit_id in selected_ids
                    ]
                st.session_state.analyses_cache[patient_id] = current_analysis
            except Exception:
                pass

    # 3. Main Navigation Tabs
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "🧠 Patient Analyzer",
        "🖼️ MRI Viewer",
        "📊 Measurements",
        "📈 Progression",
        "🗂️ Patient History",
        "⚙️ Research / Debug",
    ])

    # Render Modular Tabs
    with tab1:
        render_patient_analyzer_tab(current_analysis, patient_id, selected_visits)

    with tab2:
        render_mri_viewer_tab(current_analysis, selected_visits)

    with tab3:
        render_roi_dashboard_tab(current_analysis)

    with tab4:
        render_progression_tab(current_analysis)

    with tab5:
        render_patient_history_tab(current_analysis)

    with tab6:
        render_debug_panel_tab(current_analysis)


if __name__ == "__main__":
    main()

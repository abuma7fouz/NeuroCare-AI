"""
Stroke Lesion Analyzer — Production Web Application.
NVAUTO-BEST2 (Model 2 + Model 9) on local NVIDIA GPU.

Features:
  1. Folder-Based Case Input & Recursive NIfTI Discovery
  2. Automatic Case Validation Panel (ADC, TRACE/DWI, 3D, Spatial Compatibility)
  3. Production Inference Workflow (Lesion Detection, Volume in mL, Slice Viewer, Download)
  4. Optional Ground Truth / Research Evaluation (Dice, IoU, TP/FP/FN when GT exists)
  5. 2D MRI Image Viewer (PNG/JPG visualization with clear non-NVAUTO notice)
  6. Research Benchmark & Model Comparison Tab
"""
import os
import sys
import io
import time
import json
import uuid
import shutil
from pathlib import Path
from typing import Optional, Dict, Any, List
import pandas as pd
import numpy as np
import streamlit as st
import nibabel as nib
from PIL import Image, ImageEnhance, ImageOps
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Add project root to sys.path
PROJECT_ROOT = Path(os.path.dirname(os.path.abspath(__file__)))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    PRODUCTION_CONFIG_NAME,
    PRODUCTION_MODEL_INDICES,
    PRODUCTION_MODEL_NAMES,
    PRODUCTION_METRICS,
    CASES,
    DATA_DIR,
    BENCHMARK_DIR,
    OUTPUTS_DIR,
    get_case_paths,
)
from src.preprocessing.common import (
    load_nifti,
    squeeze_4d_to_3d,
    discover_and_validate_case_folder,
    validate_input_pair,
)
from src.models.nvauto import get_gpu_info
from src.inference import run_production_inference
from src.visualization.viewer import normalize_slice_for_display, OVERLAY_COLORS

# Streamlit Page Setup
st.set_page_config(
    page_title="Stroke Lesion Analyzer",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Styling
st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        color: #F8FAFC;
        margin-bottom: 0.1rem;
    }
    .sub-title {
        font-size: 1.02rem;
        color: #94A3B8;
        margin-bottom: 1.1rem;
    }
    .status-card {
        background: #0F172A;
        border: 1px solid #1E293B;
        border-radius: 8px;
        padding: 12px 18px;
        margin-bottom: 18px;
        display: flex;
        align-items: center;
        justify-content: space-between;
    }
    .badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 6px;
        font-weight: 600;
        font-size: 0.85rem;
        margin-right: 6px;
    }
    .badge-gpu { background-color: #065F46; color: #34D399; }
    .badge-cfg { background-color: #1E3A8A; color: #60A5FA; }
    .badge-warn { background-color: #7C2D12; color: #F87171; }
    .val-card {
        background: #0F172A;
        border: 1px solid #334155;
        border-radius: 8px;
        padding: 14px 18px;
        margin-bottom: 16px;
    }
    .val-header {
        font-size: 1.05rem;
        font-weight: 600;
        color: #F1F5F9;
        margin-bottom: 10px;
        border-bottom: 1px solid #1E293B;
        padding-bottom: 6px;
    }
    .check-item {
        margin-bottom: 6px;
        font-size: 0.92rem;
    }
    .check-pass { color: #34D399; }
    .check-fail { color: #F87171; }
    .check-opt { color: #38BDF8; }
</style>
""", unsafe_allow_html=True)

# GPU Status Info
gpu_info = get_gpu_info()

# Header
st.markdown('<div class="main-title">🧠 Stroke Lesion Analyzer</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">NVAUTO-based ischemic stroke lesion segmentation & volumetric analysis</div>', unsafe_allow_html=True)

# Telemetry Banner
gpu_badge = f'<span class="badge badge-gpu">⚡ GPU: {gpu_info["name"]} ({gpu_info["total_vram_gb"]} GB)</span>' if gpu_info["available"] else '<span class="badge badge-warn">⚠️ CPU Mode (CUDA Unavailable)</span>'
cuda_badge = f'<span class="badge badge-gpu">CUDA {gpu_info["cuda_version"]}</span>' if gpu_info["available"] else ''
cfg_badge = f'<span class="badge badge-cfg">Config: {PRODUCTION_CONFIG_NAME} ({"+".join(PRODUCTION_MODEL_NAMES)})</span>'

st.markdown(f"""
<div class="status-card">
    <div>
        {gpu_badge}
        {cuda_badge}
        {cfg_badge}
    </div>
    <div style="color: #64748B; font-size: 0.85rem;">
        PyTorch {gpu_info["pytorch_version"]} | Resolution: 1.0mm isotropic | Overlap: 0.625
    </div>
</div>
""", unsafe_allow_html=True)

# Main Navigation Tabs
tab_production, tab_2d_viewer, tab_benchmark = st.tabs([
    "🔬 Stroke Lesion Analyzer (Production)",
    "🖼️ MRI Image Viewer (2D Inspection)",
    "📊 Research Benchmark & Comparisons",
])


# =============================================================================
# TAB 1: PRODUCTION FOLDER-BASED INFERENCE WORKFLOW
# =============================================================================
with tab_production:
    st.markdown("### 📁 1. Select MRI Case Folder")
    st.info("Production inference requires **3D ADC** and **3D TRACE / DWI** NIfTI volumes (`.nii` or `.nii.gz`). The application will recursively scan the selected folder and automatically identify required modalities.")

    col_choice, col_picker = st.columns([1.5, 2.5])

    with col_choice:
        input_method = st.radio(
            "Case Selection Method",
            [
                "Preloaded SOOP Case Folder",
                "Custom Folder Path on Disk",
                "Upload Case Files Bundle",
            ],
            index=0,
        )

    case_folder_path = None
    upload_bundle_dir = None

    if input_method == "Preloaded SOOP Case Folder":
        with col_picker:
            selected_soop = st.selectbox(
                "Select Case Folder",
                CASES,
                index=0,
                format_func=lambda c: f"📁 SOOP_4_cases/{c}  ({get_case_paths(c)['dwi'].name})",
            )
            case_folder_path = str(DATA_DIR / selected_soop)

    elif input_method == "Custom Folder Path on Disk":
        with col_picker:
            custom_path_input = st.text_input(
                "Enter absolute or relative path to case folder",
                value=str(DATA_DIR / "sub-100"),
                help="Folder containing ADC and TRACE/DWI NIfTI volumes (e.g. sub-100/)",
            )
            if custom_path_input and custom_path_input.strip():
                case_folder_path = custom_path_input.strip()

    elif input_method == "Upload Case Files Bundle":
        with col_picker:
            uploaded_files = st.file_uploader(
                "Upload all files in case folder (drag & drop entire case files)",
                type=["nii", "gz"],
                accept_multiple_files=True,
                help="Upload ADC and TRACE/DWI NIfTI files together",
            )
            if uploaded_files:
                upload_run_id = f"upload_{uuid.uuid4().hex[:6]}"
                upload_bundle_dir = OUTPUTS_DIR / "temp_uploads" / upload_run_id
                upload_bundle_dir.mkdir(parents=True, exist_ok=True)

                for uf in uploaded_files:
                    save_path = upload_bundle_dir / uf.name
                    with open(str(save_path), "wb") as f:
                        f.write(uf.getbuffer())
                case_folder_path = str(upload_bundle_dir)

    # -------------------------------------------------------------------------
    # Case Validation Panel
    # -------------------------------------------------------------------------
    st.write("")
    validation_res = None

    if case_folder_path is not None:
        validation_res = discover_and_validate_case_folder(case_folder_path)

        st.markdown("### 🔍 2. Case Validation Panel")
        val_status_class = "check-pass" if validation_res["valid"] else "check-fail"
        val_status_icon = "✓ VALID CASE" if validation_res["valid"] else "✗ VALIDATION FAILED"

        val_html = f"""
        <div class="val-card">
            <div class="val-header">
                Case: <code style="color:#38BDF8;">{validation_res['case_name']}</code> &nbsp;|&nbsp;
                <span class="{val_status_class}"><b>{val_status_icon}</b></span>
            </div>
        """

        for item in validation_res["checklist"]:
            if item.get("optional", False):
                icon = "✓" if item["passed"] else "ℹ"
                cls = "check-opt"
            else:
                icon = "✓" if item["passed"] else "✗"
                cls = "check-pass" if item["passed"] else "check-fail"

            val_html += f"""
            <div class="check-item {cls}">
                <b>{icon} {item['item']}:</b> {item['detail']}
            </div>
            """

        val_html += "</div>"
        st.markdown(val_html, unsafe_allow_html=True)

        if not validation_res["valid"]:
            st.error(f"❌ **Validation Error:** {validation_res['error']}")

    # -------------------------------------------------------------------------
    # Analyze Button & Inference Execution
    # -------------------------------------------------------------------------
    can_analyze = validation_res is not None and validation_res["valid"]
    st.write("")
    analyze_btn = st.button(
        "🚀 ANALYZE CASE",
        type="primary",
        disabled=not can_analyze,
        use_container_width=True,
    )

    case_key = validation_res["case_name"] if validation_res else "none"
    session_result_key = f"prod_res_{case_key}"

    if analyze_btn and can_analyze:
        progress_bar = st.progress(0.0)
        status_box = st.empty()

        def update_progress(msg: str, frac: float):
            progress_bar.progress(frac)
            status_box.markdown(f"⏳ **{msg}**")

        try:
            target_out_dir = OUTPUTS_DIR / validation_res["case_name"]
            gt_arg = validation_res["gt_path"] if validation_res["gt_path"] else None

            res = run_production_inference(
                adc_path=validation_res["adc_path"],
                trace_path=validation_res["trace_path"],
                output_dir=str(target_out_dir),
                output_mask_filename="prediction.nii.gz",
                model_indices=PRODUCTION_MODEL_INDICES,
                configuration_name=PRODUCTION_CONFIG_NAME,
                ground_truth_path=gt_arg,
                device_str="cuda" if gpu_info["available"] else "cpu",
                progress_callback=update_progress,
            )

            st.session_state[session_result_key] = res
            status_box.success("✅ Case analysis completed successfully.")
            time.sleep(0.5)
            progress_bar.empty()
            status_box.empty()
        except Exception as e:
            progress_bar.empty()
            status_box.error(f"❌ Analysis failed: {str(e)}")

    # -------------------------------------------------------------------------
    # Results Display & Volumetric Findings
    # -------------------------------------------------------------------------
    active_result = st.session_state.get(session_result_key, None)

    # Check disk if previous run exists
    if active_result is None and can_analyze:
        existing_mask = OUTPUTS_DIR / validation_res["case_name"] / "prediction.nii.gz"
        existing_meta = OUTPUTS_DIR / validation_res["case_name"] / "metadata.json"
        if existing_mask.exists() and existing_meta.exists():
            with open(str(existing_meta), "r") as f:
                active_result = json.load(f)

    if active_result is not None:
        st.markdown("---")
        st.markdown("### 📋 3. Volumetric Findings & Clinical Results")

        c_r1, c_r2, c_r3, c_r4, c_r5 = st.columns(5)
        lesion_det = active_result["lesion_detected"]
        c_r1.metric("Lesion Detected", "YES" if lesion_det else "NO", delta="Infarct Identified" if lesion_det else "None", delta_color="inverse" if lesion_det else "normal")
        c_r2.metric("Predicted Lesion Volume", f"{active_result['lesion_volume_ml']:.2f} mL")
        c_r3.metric("Lesion Voxels", f"{active_result['voxel_count']:,} voxels")
        c_r4.metric("Inference Latency", f"{active_result['inference_time_sec']} s")
        c_r5.metric("Models Used", f"{'+'.join(active_result['models'])}")

        # ---------------------------------------------------------------------
        # Optional Research Evaluation (Only shown when Ground Truth exists)
        # ---------------------------------------------------------------------
        if "metrics" in active_result and active_result["metrics"] is not None:
            m = active_result["metrics"]
            with st.expander("🔬 Research Evaluation vs Ground Truth (Ground Truth Mask Detected)", expanded=True):
                st.markdown(f"""
                <div style="background:#0F172A; padding:12px 18px; border-radius:8px; border:1px solid #1E293B;">
                    <div style="display:grid; grid-template-columns: repeat(4, 1fr); gap:12px; margin-bottom:12px;">
                        <div><span style="color:#94A3B8;">Dice Score:</span> <b style="color:#34D399; font-size:1.15rem;">{m['dice']:.4f}</b></div>
                        <div><span style="color:#94A3B8;">IoU (Jaccard):</span> <b style="color:#38BDF8; font-size:1.15rem;">{m['iou']:.4f}</b></div>
                        <div><span style="color:#94A3B8;">Ground Truth Volume:</span> <b style="color:#F1F5F9;">{m['ground_truth_volume_ml']:.2f} mL</b></div>
                        <div><span style="color:#94A3B8;">Absolute Volume Error:</span> <b style="color:#F59E0B;">{m['absolute_volume_error_ml']:.2f} mL</b></div>
                    </div>
                    <div style="color:#64748B; font-size:0.85rem;">
                        True Positives (TP): <b>{m['tp']:,}</b> | False Positives (FP): <b>{m['fp']:,}</b> | False Negatives (FN): <b>{m['fn']:,}</b>
                    </div>
                </div>
                """, unsafe_allow_html=True)

        # ---------------------------------------------------------------------
        # 3D MRI Axial Slice Viewer
        # ---------------------------------------------------------------------
        st.markdown("---")
        st.markdown("### 🩻 4. 3D MRI Axial Slice Viewer")

        trace_nii = squeeze_4d_to_3d(load_nifti(active_result["input_trace"]))
        adc_nii = squeeze_4d_to_3d(load_nifti(active_result["input_adc"]))
        pred_nii = squeeze_4d_to_3d(load_nifti(active_result["mask_file"]))

        trace_data = trace_nii.get_fdata().astype(np.float32)
        adc_data = adc_nii.get_fdata().astype(np.float32)
        pred_data = (pred_nii.get_fdata() > 0).astype(np.uint8)

        gt_data = None
        if validation_res and validation_res.get("gt_path") and Path(validation_res["gt_path"]).exists():
            gt_nii = squeeze_4d_to_3d(load_nifti(validation_res["gt_path"]))
            gt_data = (gt_nii.get_fdata() > 0).astype(np.uint8)

        max_z = trace_data.shape[2] - 1
        lesion_zs = [z for z in range(max_z + 1) if np.sum(pred_data[:, :, z]) > 0]
        default_z = lesion_zs[len(lesion_zs) // 2] if lesion_zs else max_z // 2

        col_slider, col_opt1, col_opt2, col_opt3 = st.columns([2, 1, 1, 1])
        with col_slider:
            slice_z = st.slider("Axial Slice (Z-Axis)", 0, max_z, default_z)
        with col_opt1:
            st.write("")
            show_pred = st.checkbox("Predicted Lesion (Red)", value=True)
        with col_opt2:
            st.write("")
            show_gt = st.checkbox("Ground Truth (Green)", value=(gt_data is not None), disabled=(gt_data is None))
        with col_opt3:
            st.write("")
            display_mode = st.selectbox("View Layout", ["Side-by-Side (TRACE & ADC)", "TRACE Only", "ADC Only"])

        # Slice rendering
        pred_slice = pred_data[:, :, slice_z]
        gt_slice = gt_data[:, :, slice_z] if gt_data is not None else None
        trace_s = normalize_slice_for_display(trace_data[:, :, slice_z])
        adc_s = normalize_slice_for_display(adc_data[:, :, slice_z])

        # RGBA Overlay map
        rgba = np.zeros((*trace_s.shape, 4), dtype=np.float32)
        if show_gt and gt_slice is not None and np.any(gt_slice > 0):
            rgba[gt_slice > 0] = OVERLAY_COLORS["ground_truth"]
        if show_pred and np.any(pred_slice > 0):
            rgba[pred_slice > 0] = OVERLAY_COLORS["prediction"]

        if display_mode == "Side-by-Side (TRACE & ADC)":
            c_v1, c_v2 = st.columns(2)
            with c_v1:
                st.markdown(f"**TRACE / DWI — Slice {slice_z} / {max_z}**")
                fig, ax = plt.subplots(figsize=(5.5, 5.5), facecolor='black')
                ax.imshow(trace_s.T, cmap='gray', origin='lower', aspect='equal')
                if np.any(rgba > 0):
                    ax.imshow(rgba.transpose(1, 0, 2), origin='lower', aspect='equal')
                ax.axis('off')
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

            with c_v2:
                st.markdown(f"**ADC (Apparent Diffusion Coefficient) — Slice {slice_z} / {max_z}**")
                fig, ax = plt.subplots(figsize=(5.5, 5.5), facecolor='black')
                ax.imshow(adc_s.T, cmap='gray', origin='lower', aspect='equal')
                if np.any(rgba > 0):
                    ax.imshow(rgba.transpose(1, 0, 2), origin='lower', aspect='equal')
                ax.axis('off')
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

        elif display_mode == "TRACE Only":
            fig, ax = plt.subplots(figsize=(7, 7), facecolor='black')
            ax.imshow(trace_s.T, cmap='gray', origin='lower', aspect='equal')
            if np.any(rgba > 0):
                ax.imshow(rgba.transpose(1, 0, 2), origin='lower', aspect='equal')
            ax.axis('off')
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        else:
            fig, ax = plt.subplots(figsize=(7, 7), facecolor='black')
            ax.imshow(adc_s.T, cmap='gray', origin='lower', aspect='equal')
            if np.any(rgba > 0):
                ax.imshow(rgba.transpose(1, 0, 2), origin='lower', aspect='equal')
            ax.axis('off')
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        # ---------------------------------------------------------------------
        # Download Prediction Mask
        # ---------------------------------------------------------------------
        st.markdown("---")
        with open(active_result["mask_file"], "rb") as f:
            mask_bytes = f.read()

        st.download_button(
            label="💾 Download Prediction Mask (prediction.nii.gz)",
            data=mask_bytes,
            file_name=f"{active_result.get('case_id', validation_res['case_name'])}_prediction.nii.gz",
            mime="application/gzip",
            type="primary",
        )


# =============================================================================
# TAB 2: 2D MRI IMAGE VIEWER (PNG / JPG VISUALIZATION ONLY)
# =============================================================================
with tab_2d_viewer:
    st.markdown("### 🖼️ Ordinary 2D MRI Image Viewer & Inspection")
    
    st.warning("""
    ⚠️ **Notice:** NVAUTO production inference requires **3D ADC + TRACE/DWI NIfTI volumes** (`.nii` or `.nii.gz`).
    This viewer supports **2D PNG / JPG / JPEG** files **strictly for visual inspection, contrast enhancement, and exploratory analysis**.
    2D images cannot and will not be passed into the 3D NVAUTO segmentation pipeline.
    """)

    uploaded_img_file = st.file_uploader(
        "Upload 2D MRI Image (.png, .jpg, .jpeg)",
        type=["png", "jpg", "jpeg"],
        help="Inspect standard 2D medical images or screenshots",
    )

    if uploaded_img_file is not None:
        pil_image = Image.open(uploaded_img_file)
        
        c_ctrl1, c_ctrl2, c_ctrl3 = st.columns(3)
        with c_ctrl1:
            brightness = st.slider("Brightness", 0.2, 3.0, 1.0, 0.1)
        with c_ctrl2:
            contrast = st.slider("Contrast", 0.2, 3.0, 1.0, 0.1)
        with c_ctrl3:
            colormap_choice = st.selectbox(
                "Colormap / Display",
                ["Grayscale", "Bone", "Viridis", "Plasma", "Inverted Grayscale", "Original RGB"],
            )

        # Apply enhancements
        enh_img = pil_image.copy()
        if brightness != 1.0:
            enh_img = ImageEnhance.Brightness(enh_img).enhance(brightness)
        if contrast != 1.0:
            enh_img = ImageEnhance.Contrast(enh_img).enhance(contrast)

        np_img = np.array(enh_img)
        if np_img.ndim == 3 and np_img.shape[-1] in (3, 4):
            gray_array = np.mean(np_img[:, :, :3], axis=-1)
        else:
            gray_array = np_img.astype(np.float32)

        c_im1, c_im2 = st.columns([2, 1])
        with c_im1:
            st.markdown(f"**Image: `{uploaded_img_file.name}` ({pil_image.width} × {pil_image.height} px)**")
            fig, ax = plt.subplots(figsize=(6, 6), facecolor='black')

            if colormap_choice == "Original RGB" and np_img.ndim == 3:
                ax.imshow(np_img)
            elif colormap_choice == "Inverted Grayscale":
                ax.imshow(gray_array, cmap='gray_r')
            elif colormap_choice == "Bone":
                ax.imshow(gray_array, cmap='bone')
            elif colormap_choice == "Viridis":
                ax.imshow(gray_array, cmap='viridis')
            elif colormap_choice == "Plasma":
                ax.imshow(gray_array, cmap='plasma')
            else:
                ax.imshow(gray_array, cmap='gray')

            ax.axis('off')
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        with c_im2:
            st.markdown("**Image Metadata & Intensity Profile**")
            st.markdown(f"""
            - **Format:** {pil_image.format or 'Unknown'}
            - **Mode:** {pil_image.mode}
            - **Resolution:** {pil_image.width} × {pil_image.height}
            - **Min Intensity:** {np.min(gray_array):.1f}
            - **Max Intensity:** {np.max(gray_array):.1f}
            - **Mean Intensity:** {np.mean(gray_array):.1f}
            """)

            # Intensity Histogram
            fig_hist, ax_hist = plt.subplots(figsize=(4, 2.5), facecolor='#0F172A')
            ax_hist.hist(gray_array.ravel(), bins=50, color='#38BDF8', alpha=0.8)
            ax_hist.set_title("Voxel Intensity Histogram", color='#94A3B8', fontsize=10)
            ax_hist.tick_params(colors='#94A3B8', labelsize=8)
            for spine in ax_hist.spines.values():
                spine.set_color('#334155')
            ax_hist.set_facecolor('#0F172A')
            plt.tight_layout()
            st.pyplot(fig_hist)
            plt.close(fig_hist)
    else:
        st.info("Upload a 2D PNG or JPG MRI scan above to inspect.")


# =============================================================================
# TAB 3: RESEARCH BENCHMARK & COMPARISONS
# =============================================================================
with tab_benchmark:
    st.subheader("📊 NVAUTO Comprehensive Benchmark & Configuration Study")
    st.markdown("Exhaustive evaluation of all 15 TorchScript models, 105 pairwise combinations, and 455 triplet combinations on real SOOP cases.")

    ranking_csv = BENCHMARK_DIR / "model_ranking.csv"
    pair_csv = BENCHMARK_DIR / "pair_ranking.csv"
    triplet_csv = BENCHMARK_DIR / "triplet_ranking.csv"
    summary_json = BENCHMARK_DIR / "benchmark_summary.json"

    if summary_json.exists():
        with open(str(summary_json), "r") as f:
            summary = json.load(f)
        rec = summary.get("recommendation", {})
        st.markdown(f"""
        <div style="background: linear-gradient(135deg, #064E3B 0%, #0F766E 100%); padding: 18px 24px; border-radius: 10px; border: 1px solid #34D399; margin-bottom: 25px;">
            <div style="font-size: 1.25rem; font-weight: 700; color: #FFFFFF; margin-bottom: 6px;">
                🎯 Selected Production Configuration: {rec.get('configuration', 'NVAUTO-BEST2')}
            </div>
            <div style="color: #A7F3D0; font-size: 0.95rem; margin-bottom: 10px;">
                <b>Selected Models:</b> <code>{', '.join(rec.get('models', []))}</code> &nbsp;|&nbsp;
                <b>Mean Dice:</b> 0.7569 &nbsp;|&nbsp;
                <b>Worst-Case Dice:</b> 0.6675 &nbsp;|&nbsp;
                <b>Speedup vs 15-Model Ensemble:</b> 8.2x
            </div>
            <div style="color: #E6FFFA; font-size: 0.92rem; line-height: 1.5;">
                {rec.get('reason', '')}
            </div>
        </div>
        """, unsafe_allow_html=True)

    b_tab1, b_tab2, b_tab3, b_tab4, b_tab5 = st.tabs([
        "🏆 Final Trade-off Comparison",
        "👥 2-Model Pair Combinations (105 Pairs)",
        "🔢 3-Model Triplet Combinations",
        "🥇 Individual 15 Models",
        "📑 Per-Case Results",
    ])

    with b_tab1:
        if summary_json.exists():
            comp_list = summary.get("configurations_comparison", [])
            if comp_list:
                comp_df = pd.DataFrame(comp_list)
                st.dataframe(
                    comp_df.style.highlight_max(axis=0, subset=["Mean Dice", "Median Dice", "Mean IoU", "Speedup vs 15-Model"], color="#065F46")
                                 .highlight_min(axis=0, subset=["Mean Vol Err (mL)", "Approx Time (s)"], color="#1E3A8A"),
                    use_container_width=True,
                )

                st.markdown("### 📈 Accuracy vs Latency Frontier")
                chart_df = pd.DataFrame({
                    "Configuration": [c["Configuration"] for c in comp_list],
                    "Mean Dice": [c["Mean Dice"] for c in comp_list],
                    "Inference Time (s)": [c["Approx Time (s)"] for c in comp_list],
                })
                st.scatter_chart(
                    chart_df,
                    x="Inference Time (s)",
                    y="Mean Dice",
                    color="Configuration",
                    size=20,
                )

    with b_tab2:
        if pair_csv.exists():
            pdf = pd.read_csv(str(pair_csv))
            st.markdown("**All 105 2-Model Pair Combinations Ranked by Mean Dice**")
            st.dataframe(pdf.style.highlight_max(axis=0, subset=["mean_dice", "median_dice"], color="#065F46"),
                         use_container_width=True)

    with b_tab3:
        if triplet_csv.exists():
            tdf = pd.read_csv(str(triplet_csv))
            st.markdown("**Top 3-Model Triplet Combinations Ranked by Mean Dice**")
            st.dataframe(tdf.head(30).style.highlight_max(axis=0, subset=["mean_dice", "median_dice"], color="#065F46"),
                         use_container_width=True)

    with b_tab4:
        if ranking_csv.exists():
            rdf = pd.read_csv(str(ranking_csv))
            st.markdown("**15 Individual NVAUTO Models Ranked by Mean Dice**")
            st.dataframe(rdf.style.highlight_max(axis=0, subset=["mean_dice", "median_dice", "mean_iou"], color="#065F46")
                                  .highlight_min(axis=0, subset=["mean_volume_error_ml", "mean_inference_time_sec"], color="#1E3A8A"),
                         use_container_width=True)

    with b_tab5:
        pcase_csv = BENCHMARK_DIR / "individual_models_per_case.csv"
        if pcase_csv.exists():
            pcdf = pd.read_csv(str(pcase_csv))
            case_sel = st.selectbox("Filter Case", ["All Cases"] + CASES)
            if case_sel != "All Cases":
                pcdf = pcdf[pcdf["case_id"] == case_sel]
            st.dataframe(pcdf, use_container_width=True)

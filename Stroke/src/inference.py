"""
Unified Production & Research Inference Service for Stroke MRI Lesion Segmentation.
Single source of truth used by FastAPI, Streamlit, and the CLI.

Production Default: NVAUTO-BEST2 (Model 2 + Model 9)
Contract: 3D [ADC, TRACE/DWI] NIfTI volumes
"""
import os
import sys
import io
import time
import json
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Callable
import numpy as np
import torch
import nibabel as nib

# Force UTF-8 on standard streams for Windows console compatibility
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

# Ensure project root is in sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import (
    PRODUCTION_CONFIG_NAME,
    PRODUCTION_MODEL_INDICES,
    PRODUCTION_MODEL_NAMES,
    OUTPUTS_DIR,
    get_case_paths,
    get_output_dir,
)
from src.preprocessing.common import (
    load_nifti,
    squeeze_4d_to_3d,
    validate_input_pair,
)
from src.models.nvauto import (
    run_single_model,
    ensemble_probabilities,
    save_mask_nifti,
    get_gpu_info,
)
from src.postprocessing.lesion import extract_lesion_properties, calculate_lesion_volume
from src.evaluation.metrics import compute_metrics
from src.visualization.viewer import save_case_overview_figure


def run_production_inference(
    adc_path: str,
    trace_path: str,
    output_dir: Optional[str] = None,
    output_mask_filename: str = "prediction.nii.gz",
    model_indices: List[int] = PRODUCTION_MODEL_INDICES,
    configuration_name: str = PRODUCTION_CONFIG_NAME,
    ground_truth_path: Optional[str] = None,
    device_str: str = "cuda",
    save_viz: bool = True,
    progress_callback: Optional[Callable[[str, float], None]] = None,
) -> Dict[str, Any]:
    """
    Execute the production stroke lesion inference pipeline.

    Args:
        adc_path: Absolute or relative path to 3D ADC NIfTI volume (.nii or .nii.gz)
        trace_path: Absolute or relative path to 3D TRACE / DWI NIfTI volume (.nii or .nii.gz)
        output_dir: Directory where prediction.nii.gz and metadata.json will be saved
        output_mask_filename: Name of the output segmentation NIfTI mask
        model_indices: List of TorchScript model indices to run (default: [2, 9])
        configuration_name: Name of the configuration (default: 'NVAUTO-BEST2')
        ground_truth_path: Optional path to GT mask for research/benchmark validation
        device_str: 'cuda' or 'cpu' (default: 'cuda')
        save_viz: Whether to generate an overview PNG visualization
        progress_callback: Optional callback func(status_message: str, progress_fraction: float)

    Returns:
        Dict with status, configuration, models, lesion_volume_ml, inference_time_sec, device, mask_file, etc.
    """
    t_start = time.time()

    def report_progress(msg: str, frac: float):
        if progress_callback:
            progress_callback(msg, frac)

    # -------------------------------------------------------------------------
    # 1. Validate Input Pair
    # -------------------------------------------------------------------------
    report_progress("Validating input MRI volumes...", 0.05)
    val_res = validate_input_pair(adc_path, trace_path)
    if not val_res["valid"]:
        raise ValueError(f"Input validation failed: {val_res['error']}")

    voxel_spacing = val_res["voxel_spacing"]

    # -------------------------------------------------------------------------
    # 2. Setup Device & GPU Verification
    # -------------------------------------------------------------------------
    report_progress("Configuring inference device...", 0.10)
    if device_str == "cuda" and not torch.cuda.is_available():
        device = torch.device("cpu")
        print("[WARNING] CUDA was requested but is not available. Falling back to CPU.")
    else:
        device = torch.device(device_str if (device_str == "cuda" and torch.cuda.is_available()) else "cpu")

    gpu_info = get_gpu_info(device)

    # -------------------------------------------------------------------------
    # 3. Setup Output Directory
    # -------------------------------------------------------------------------
    if output_dir is None:
        out_p = get_output_dir("inference_run")
    else:
        out_p = Path(output_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------------------
    # 4. Sequential Model Inference (Sequential GPU -> CPU accumulation)
    # -------------------------------------------------------------------------
    num_models = len(model_indices)
    prob_list = []
    total_model_time = 0.0
    max_peak_vram = 0.0
    dwi_metadata = None

    for i, m_idx in enumerate(model_indices):
        prog = 0.15 + (0.65 * (i / num_models))
        report_progress(f"Running NVAUTO Model {m_idx} on {gpu_info['name']}...", prog)
        
        m_res = run_single_model(
            adc_path=str(adc_path),
            dwi_path=str(trace_path),
            model_idx=m_idx,
            device=device,
        )
        prob_list.append(m_res["prob"])
        total_model_time += m_res["inference_time"]
        max_peak_vram = max(max_peak_vram, m_res["peak_vram_mb"])
        dwi_metadata = m_res["dwi_metadata"]

    # -------------------------------------------------------------------------
    # 5. Average Probabilities & Argmax Segmentation
    # -------------------------------------------------------------------------
    report_progress("Combining model predictions (probability averaging)...", 0.85)
    final_mask = ensemble_probabilities(prob_list)

    # -------------------------------------------------------------------------
    # 6. Restore Native Physical Space & Save NIfTI
    # -------------------------------------------------------------------------
    report_progress("Restoring native physical space...", 0.90)
    mask_out_path = out_p / output_mask_filename
    save_mask_nifti(final_mask, dwi_metadata, str(mask_out_path))

    # -------------------------------------------------------------------------
    # 7. Postprocessing: Lesion Volume & Morphology
    # -------------------------------------------------------------------------
    report_progress("Calculating lesion volume and spatial properties...", 0.95)
    lesion_props = extract_lesion_properties(final_mask, voxel_spacing)
    overall_time = time.time() - t_start

    # -------------------------------------------------------------------------
    # 8. Research Benchmark Evaluation (Only if Ground Truth is provided)
    # -------------------------------------------------------------------------
    metrics = None
    if ground_truth_path is not None and Path(ground_truth_path).exists():
        gt_img = load_nifti(str(ground_truth_path))
        gt_data = gt_img.get_fdata()
        if gt_data.ndim == 4 and gt_data.shape[-1] == 1:
            gt_data = gt_data[:, :, :, 0]
        gt_spacing = gt_img.header.get_zooms()[:3]
        metrics = compute_metrics(final_mask, gt_data, gt_spacing)

        # Overview visualization if GT is present
        if save_viz:
            viz_path = out_p / f"{Path(output_mask_filename).stem}_overview.png"
            dwi_vol = squeeze_4d_to_3d(load_nifti(str(trace_path))).get_fdata()
            adc_vol = squeeze_4d_to_3d(load_nifti(str(adc_path))).get_fdata()
            save_case_overview_figure(
                dwi_volume=dwi_vol,
                adc_volume=adc_vol,
                gt_volume=gt_data,
                pred_volume=final_mask,
                output_path=str(viz_path),
            )

    report_progress("Inference complete.", 1.0)

    # -------------------------------------------------------------------------
    # 9. Assemble and Export JSON Metadata
    # -------------------------------------------------------------------------
    result_payload = {
        "status": "success",
        "configuration": configuration_name,
        "models": [f"model{m}" for m in model_indices],
        "lesion_detected": lesion_props["lesion_detected"],
        "lesion_volume_ml": lesion_props["lesion_volume_ml"],
        "voxel_count": lesion_props["voxel_count"],
        "lesion_properties": lesion_props,
        "inference_time_sec": round(overall_time, 2),
        "device": gpu_info["name"],
        "peak_vram_mb": round(max_peak_vram, 1),
        "mask_file": str(mask_out_path),
        "input_adc": str(adc_path),
        "input_trace": str(trace_path),
        "voxel_spacing_mm": [round(float(s), 4) for s in voxel_spacing],
    }

    if metrics is not None:
        result_payload["metrics"] = metrics

    metadata_path = out_p / "metadata.json"
    with open(str(metadata_path), "w") as f:
        json.dump(result_payload, f, indent=2)

    result_payload["metadata_file"] = str(metadata_path)
    return result_payload


def cli_main():
    """CLI entrypoint for stroke lesion segmentation."""
    parser = argparse.ArgumentParser(description="Stroke MRI Lesion Segmentation (Production NVAUTO-BEST2)")
    parser.add_argument("--adc", type=str, default=None, help="Path to ADC NIfTI volume (.nii/.nii.gz)")
    parser.add_argument("--trace", type=str, default=None, help="Path to TRACE/DWI NIfTI volume (.nii/.nii.gz)")
    parser.add_argument("--dwi", type=str, default=None, help="Alias for --trace")
    parser.add_argument("--case", type=str, default=None, help="Convenience shortcut for SOOP benchmark cases (e.g. sub-1)")
    parser.add_argument("--output", type=str, default=None, help="Output directory for predictions")
    parser.add_argument("--models", type=str, default=None, help="Comma-separated model indices (default: 2,9 for production)")
    parser.add_argument("--device", type=str, default="cuda", help="Inference device (cuda or cpu)")
    parser.add_argument("--gt", type=str, default=None, help="Optional ground truth mask for research evaluation")
    args = parser.parse_args()

    # Determine input files
    if args.case is not None:
        paths = get_case_paths(args.case)
        adc_path = str(paths["adc"])
        trace_path = str(paths["dwi"])
        gt_path = str(paths["ground_truth"]) if paths["ground_truth"].exists() else None
        output_dir = args.output or str(OUTPUTS_DIR / args.case)
        case_label = args.case
    else:
        adc_path = args.adc
        trace_path = args.trace or args.dwi
        gt_path = args.gt
        output_dir = args.output or str(OUTPUTS_DIR / "custom_case")
        case_label = "custom_case"

    if adc_path is None or trace_path is None:
        print("[ERROR] Please provide --adc and --trace (or use --case <case_id>).")
        sys.exit(1)

    # Parse model indices
    if args.models is not None:
        model_indices = [int(x.strip().replace("model", "")) for x in args.models.split(",")]
        config_name = f"NVAUTO-CUSTOM ({'+'.join(f'model{m}' for m in model_indices)})"
    else:
        model_indices = PRODUCTION_MODEL_INDICES
        config_name = PRODUCTION_CONFIG_NAME

    print(f"\n{'='*70}")
    print(f"  STROKE MRI LESION ANALYZER: {case_label}")
    print(f"  Configuration: {config_name}")
    print(f"  Models: {[f'model{m}' for m in model_indices]}")
    print(f"{'='*70}\n")

    result = run_production_inference(
        adc_path=adc_path,
        trace_path=trace_path,
        output_dir=output_dir,
        model_indices=model_indices,
        configuration_name=config_name,
        ground_truth_path=gt_path,
        device_str=args.device,
    )

    print(f"\n{'-'*70}")
    print(f"  INFERENCE RESULTS")
    print(f"{'-'*70}")
    print(f"  Configuration:         {result['configuration']}")
    print(f"  Models Used:           {', '.join(result['models'])}")
    print(f"  Device:                {result['device']}")
    print(f"  Lesion Detected:       {'YES' if result['lesion_detected'] else 'NO'}")
    print(f"  Predicted Volume:      {result['lesion_volume_ml']} mL ({result['voxel_count']} voxels)")
    print(f"  Inference Time:        {result['inference_time_sec']} seconds")
    print(f"  Peak VRAM:             {result['peak_vram_mb']} MB")
    print(f"  Output Mask:           {result['mask_file']}")
    print(f"  Output Metadata:       {result['metadata_file']}")

    if "metrics" in result and result["metrics"] is not None:
        m = result["metrics"]
        print(f"\n{'-'*70}")
        print(f"  RESEARCH EVALUATION vs GROUND TRUTH")
        print(f"{'-'*70}")
        print(f"  Dice Score:            {m['dice']:.4f}")
        print(f"  IoU (Jaccard):         {m['iou']:.4f}")
        print(f"  True Positives (TP):   {m['tp']}")
        print(f"  False Positives (FP):  {m['fp']}")
        print(f"  False Negatives (FN):  {m['fn']}")
        print(f"  Ground Truth Volume:   {m['ground_truth_volume_ml']} mL")
        print(f"  Absolute Volume Error: {m['absolute_volume_error_ml']} mL")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    cli_main()

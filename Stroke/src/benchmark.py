"""
Comprehensive Benchmark Runner for NVAUTO (15 Individual Models × 4 SOOP Cases).

Executes sequential GPU inference, records per-model/case metrics, caches probability maps,
and outputs model rankings and comparison tables.

Usage:
  python src/benchmark.py --case sub-1
  python src/benchmark.py --case all
"""
import os
import sys
import io
import time
import json
import argparse
import pandas as pd
import numpy as np
import torch
import nibabel as nib

# Force UTF-8 on standard streams for Windows console compatibility
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

# Ensure project root is in sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import CASES, get_case_paths, get_case_benchmark_dir, BENCHMARK_DIR, get_cache_dir
from src.preprocessing.common import load_nifti
from src.models.nvauto import run_single_model, save_mask_nifti, get_gpu_info
from src.evaluation.metrics import compute_metrics


def run_benchmark_on_case(case_id: str, device: torch.device = None, cache_probs: bool = True):
    """
    Run all 15 NVAUTO models on a single case.
    Saves individual prediction masks and caches raw probability maps.
    """
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    paths = get_case_paths(case_id)
    if not paths["adc"].exists() or not paths["dwi"].exists():
        raise FileNotFoundError(f"Case {case_id} missing ADC or DWI")
    if not paths["ground_truth"].exists():
        raise FileNotFoundError(f"Case {case_id} missing Ground Truth")

    # Load ground truth
    gt_img = load_nifti(str(paths["ground_truth"]))
    gt_data = gt_img.get_fdata()
    if gt_data.ndim == 4 and gt_data.shape[-1] == 1:
        gt_data = gt_data[:, :, :, 0]
    spacing = gt_img.header.get_zooms()[:3]

    case_out_dir = get_case_benchmark_dir(case_id)
    cache_dir = get_cache_dir() / case_id
    cache_dir.mkdir(parents=True, exist_ok=True)

    results = []
    print(f"\n>>> Benchmarking Case: {case_id} (15 Models)")

    for m_idx in range(15):
        t0 = time.time()
        res = run_single_model(
            adc_path=str(paths["adc"]),
            dwi_path=str(paths["dwi"]),
            model_idx=m_idx,
            device=device,
        )
        total_time = time.time() - t0

        # Save individual mask
        mask_filename = f"model_{m_idx:02d}_mask.nii.gz"
        mask_path = case_out_dir / mask_filename
        save_mask_nifti(res["mask"], res["dwi_metadata"], str(mask_path))

        # Cache probability map for rapid ensemble evaluation
        if cache_probs:
            prob_cache_path = cache_dir / f"model_{m_idx:02d}_prob.npy"
            np.save(str(prob_cache_path), res["prob"])

        # Compute metrics against GT
        metrics = compute_metrics(res["mask"], gt_data, spacing)

        record = {
            "case_id": case_id,
            "model": f"model{m_idx}",
            "model_idx": m_idx,
            "dice": metrics["dice"],
            "iou": metrics["iou"],
            "tp": metrics["tp"],
            "fp": metrics["fp"],
            "fn": metrics["fn"],
            "predicted_volume_ml": metrics["predicted_volume_ml"],
            "ground_truth_volume_ml": metrics["ground_truth_volume_ml"],
            "absolute_volume_error_ml": metrics["absolute_volume_error_ml"],
            "relative_volume_error": metrics["relative_volume_error"],
            "load_time_sec": res["load_time"],
            "inference_time_sec": res["inference_time"],
            "total_time_sec": res["total_time"],
            "peak_vram_mb": res["peak_vram_mb"],
            "mask_path": str(mask_path),
        }
        results.append(record)

        print(f"  [Model {m_idx:2d}] Dice: {metrics['dice']:.4f} | IoU: {metrics['iou']:.4f} | "
              f"Pred Vol: {metrics['predicted_volume_ml']:.2f}mL (GT: {metrics['ground_truth_volume_ml']:.2f}mL) | "
              f"Time: {res['total_time']:.2f}s | VRAM: {res['peak_vram_mb']:.1f}MB")

    return results


def run_full_benchmark(cases_to_run: list = None, device_str: str = "cuda"):
    """
    Run benchmark across all specified cases, generate model ranking summary.
    """
    if cases_to_run is None or "all" in cases_to_run:
        cases_to_run = CASES

    if device_str == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested for benchmark but torch.cuda.is_available() is False!")
    device = torch.device(device_str if (device_str == "cuda" and torch.cuda.is_available()) else "cpu")

    gpu_info = get_gpu_info(device)
    print(f"\n{'='*70}")
    print(f"  NVAUTO FULL BENCHMARK: {len(cases_to_run)} Cases x 15 Models")
    print(f"  Device: {gpu_info['name']} ({gpu_info['total_vram_gb']} GB VRAM) | PyTorch: {gpu_info['pytorch_version']}")
    print(f"{'='*70}")

    all_case_results = []
    t_start = time.time()

    for case_id in cases_to_run:
        case_records = run_benchmark_on_case(case_id, device=device)
        all_case_results.extend(case_records)

    # Convert to DataFrame
    df = pd.DataFrame(all_case_results)
    
    # Save per-case results
    per_case_csv = BENCHMARK_DIR / "individual_models_per_case.csv"
    df.to_csv(str(per_case_csv), index=False)
    print(f"\n[SAVED] Per-case individual results: {per_case_csv}")

    # Compute aggregate statistics per model
    summary_rows = []
    for m_idx in range(15):
        m_name = f"model{m_idx}"
        m_df = df[df["model_idx"] == m_idx]

        dice_vals = m_df["dice"].values
        iou_vals = m_df["iou"].values
        vol_err_vals = m_df["absolute_volume_error_ml"].values
        time_vals = m_df["total_time_sec"].values
        vram_vals = m_df["peak_vram_mb"].values

        summary_rows.append({
            "model": m_name,
            "model_idx": m_idx,
            "mean_dice": round(float(np.mean(dice_vals)), 4),
            "median_dice": round(float(np.median(dice_vals)), 4),
            "std_dice": round(float(np.std(dice_vals)), 4),
            "worst_case_dice": round(float(np.min(dice_vals)), 4),
            "best_case_dice": round(float(np.max(dice_vals)), 4),
            "mean_iou": round(float(np.mean(iou_vals)), 4),
            "mean_volume_error_ml": round(float(np.mean(vol_err_vals)), 3),
            "mean_inference_time_sec": round(float(np.mean(time_vals)), 2),
            "peak_vram_mb": round(float(np.max(vram_vals)), 1),
        })

    summary_df = pd.DataFrame(summary_rows)
    summary_df = summary_df.sort_values(by="mean_dice", ascending=False).reset_index(drop=True)

    ranking_csv = BENCHMARK_DIR / "model_ranking.csv"
    summary_df.to_csv(str(ranking_csv), index=False)
    print(f"[SAVED] Aggregated model ranking: {ranking_csv}")

    print(f"\n{'='*70}")
    print(f"  INDIVIDUAL MODEL RANKING SUMMARY (Sorted by Mean Dice)")
    print(f"{'='*70}")
    print(summary_df.to_string(index=False))
    print(f"\nTotal benchmark duration: {time.time() - t_start:.1f}s")
    print(f"{'='*70}\n")

    return summary_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NVAUTO 15-Model Benchmark Runner")
    parser.add_argument("--case", type=str, default="all", help="Case to benchmark (sub-1, sub-10, sub-100, sub-1000, or all)")
    parser.add_argument("--device", type=str, default="cuda", help="Inference device")
    args = parser.parse_args()

    cases = [args.case] if args.case != "all" else CASES
    run_full_benchmark(cases_to_run=cases, device_str=args.device)

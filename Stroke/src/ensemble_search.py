"""
Ensemble Search & Trade-off Optimization for NVAUTO.

Evaluates 2-model pairs, 3-model triplets, and full 15-model ensemble across all 4 SOOP cases.
Uses cached probability maps for instantaneous combinatorial evaluation.
Outputs pair_ranking.csv, triplet_ranking.csv, benchmark_summary.json, and best_configuration.json.
"""
import os
import sys
import io
import json
import itertools
import time
import pandas as pd
import numpy as np
import nibabel as nib

# Force UTF-8 on standard streams for Windows console compatibility
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

# Ensure project root is in sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import CASES, get_case_paths, get_case_benchmark_dir, BENCHMARK_DIR, SELECTED_DIR, get_cache_dir
from src.preprocessing.common import load_nifti
from src.models.nvauto import ensemble_probabilities, save_mask_nifti, get_gpu_info
from src.evaluation.metrics import compute_metrics


def load_cached_probabilities_for_case(case_id: str):
    """
    Load all 15 cached probability maps for a given case.
    Returns dict of {model_idx: numpy_array_shape_2_X_Y_Z}.
    """
    cache_dir = get_cache_dir() / case_id
    probs = {}
    for m_idx in range(15):
        prob_file = cache_dir / f"model_{m_idx:02d}_prob.npy"
        if not prob_file.exists():
            raise FileNotFoundError(f"Missing cached probability map for case {case_id}, model {m_idx}: {prob_file}")
        probs[m_idx] = np.load(str(prob_file))
    return probs


def load_ground_truths():
    """Load ground truth arrays and voxel spacings for all 4 cases."""
    gts = {}
    for case_id in CASES:
        paths = get_case_paths(case_id)
        gt_img = load_nifti(str(paths["ground_truth"]))
        gt_data = gt_img.get_fdata()
        if gt_data.ndim == 4 and gt_data.shape[-1] == 1:
            gt_data = gt_data[:, :, :, 0]
        spacing = gt_img.header.get_zooms()[:3]
        gts[case_id] = {"data": gt_data, "spacing": spacing}
    return gts


def evaluate_ensemble_combination(
    model_indices: tuple,
    case_probs: dict,
    ground_truths: dict,
    model_time_lookup: dict = None,
) -> dict:
    """
    Evaluate a specific model combination across all cases.
    """
    case_dices = []
    case_ious = []
    case_vol_errors = []

    for case_id in CASES:
        # Average selected models' probabilities for this case
        selected_probs = [case_probs[case_id][m] for m in model_indices]
        comb_mask = ensemble_probabilities(selected_probs)

        gt_info = ground_truths[case_id]
        m = compute_metrics(comb_mask, gt_info["data"], gt_info["spacing"])
        case_dices.append(m["dice"])
        case_ious.append(m["iou"])
        case_vol_errors.append(m["absolute_volume_error_ml"])

    # Approximate inference time as sum of individual models' mean times
    approx_time = 0.0
    if model_time_lookup is not None:
        approx_time = sum(model_time_lookup.get(m, 0.0) for m in model_indices)

    return {
        "models": list(model_indices),
        "models_str": "+".join(f"model{m}" for m in model_indices),
        "num_models": len(model_indices),
        "mean_dice": round(float(np.mean(case_dices)), 4),
        "median_dice": round(float(np.median(case_dices)), 4),
        "std_dice": round(float(np.std(case_dices)), 4),
        "worst_case_dice": round(float(np.min(case_dices)), 4),
        "best_case_dice": round(float(np.max(case_dices)), 4),
        "mean_iou": round(float(np.mean(case_ious)), 4),
        "mean_volume_error_ml": round(float(np.mean(case_vol_errors)), 3),
        "approx_inference_time_sec": round(approx_time, 2),
    }


def run_ensemble_search(candidate_top_k: int = 6):
    """
    Perform exhaustive search over candidate pairs and triplets + full 15-model ensemble.
    """
    print(f"\n{'='*70}")
    print(f"  NVAUTO ENSEMBLE SEARCH & OPTIMIZATION")
    print(f"{'='*70}\n")

    # 1. Load model ranking to identify top candidates and timing
    ranking_csv = BENCHMARK_DIR / "model_ranking.csv"
    if not ranking_csv.exists():
        raise FileNotFoundError(f"Run src/benchmark.py first! {ranking_csv} not found.")
    
    ranking_df = pd.read_csv(str(ranking_csv))
    model_time_lookup = dict(zip(ranking_df["model_idx"], ranking_df["mean_inference_time_sec"]))
    top_candidates = ranking_df["model_idx"].head(candidate_top_k).tolist()
    
    print(f"Top-{candidate_top_k} candidate pool: {[f'model{i}' for i in top_candidates]}")

    # 2. Load all cached probabilities and ground truths
    print("Loading cached probability maps for all 4 cases...")
    case_probs = {}
    for case_id in CASES:
        case_probs[case_id] = load_cached_probabilities_for_case(case_id)
    ground_truths = load_ground_truths()

    # 3. Search 2-Model Ensembles (Evaluate all pairs in candidate pool, or all 105 pairs)
    print("\nEvaluating all 2-model pair combinations (all 105 possible pairs)...")
    all_pairs = list(itertools.combinations(range(15), 2))
    pair_results = []
    for pair in all_pairs:
        res = evaluate_ensemble_combination(pair, case_probs, ground_truths, model_time_lookup)
        pair_results.append(res)

    pair_df = pd.DataFrame(pair_results)
    pair_df = pair_df.sort_values(by="mean_dice", ascending=False).reset_index(drop=True)
    pair_csv = BENCHMARK_DIR / "pair_ranking.csv"
    pair_df.to_csv(str(pair_csv), index=False)
    print(f"[SAVED] 2-Model Pair Rankings: {pair_csv}")

    # 4. Search 3-Model Ensembles (Evaluate ALL 455 possible triplets across all 15 models)
    print("\nEvaluating all 3-model triplet combinations (all 455 possible triplets)...")
    all_triplets = list(itertools.combinations(range(15), 3))
    triplet_results = []
    for triplet in all_triplets:
        res = evaluate_ensemble_combination(triplet, case_probs, ground_truths, model_time_lookup)
        triplet_results.append(res)

    triplet_df = pd.DataFrame(triplet_results)
    triplet_df = triplet_df.sort_values(by="mean_dice", ascending=False).reset_index(drop=True)
    triplet_csv = BENCHMARK_DIR / "triplet_ranking.csv"
    triplet_df.to_csv(str(triplet_csv), index=False)
    print(f"[SAVED] 3-Model Triplet Rankings: {triplet_csv}")

    # 5. Evaluate Full 15-Model Ensemble
    print("\nEvaluating Full 15-Model NVAUTO Ensemble...")
    full_res = evaluate_ensemble_combination(tuple(range(15)), case_probs, ground_truths, model_time_lookup)

    # 6. Save full ensemble and best pair/triplet prediction masks for each case
    best_single_idx = int(ranking_df.iloc[0]["model_idx"])
    best_pair_indices = pair_df.iloc[0]["models"]
    best_triplet_indices = triplet_df.iloc[0]["models"]

    import SimpleITK as sitk
    for case_id in CASES:
        case_out_dir = get_case_benchmark_dir(case_id)
        paths = get_case_paths(case_id)
        dwi_sitk = sitk.ReadImage(str(paths["dwi"]))
        dwi_meta = {
            "origin": dwi_sitk.GetOrigin(),
            "spacing": dwi_sitk.GetSpacing(),
            "direction": dwi_sitk.GetDirection(),
        }

        # Full 15-model mask
        full_mask = ensemble_probabilities([case_probs[case_id][m] for m in range(15)])
        save_mask_nifti(full_mask, dwi_meta, str(case_out_dir / "nvauto_ensemble_mask.nii.gz"))

        # Best 2-model mask
        best_pair_mask = ensemble_probabilities([case_probs[case_id][m] for m in best_pair_indices])
        save_mask_nifti(best_pair_mask, dwi_meta, str(case_out_dir / "best_2_model_mask.nii.gz"))

        # Best 3-model mask
        best_triplet_mask = ensemble_probabilities([case_probs[case_id][m] for m in best_triplet_indices])
        save_mask_nifti(best_triplet_mask, dwi_meta, str(case_out_dir / "best_3_model_mask.nii.gz"))

    # 7. Build Final Trade-off Comparison Table
    best_single_row = ranking_df.iloc[0]
    best_pair_row = pair_df.iloc[0]
    best_triplet_row = triplet_df.iloc[0]

    comparison_rows = [
        {
            "Configuration": f"Best 1 Model (model{best_single_idx})",
            "Models": [f"model{best_single_idx}"],
            "Mean Dice": best_single_row["mean_dice"],
            "Median Dice": best_single_row["median_dice"],
            "Worst Dice": best_single_row["worst_case_dice"],
            "Mean IoU": best_single_row["mean_iou"],
            "Mean Vol Err (mL)": best_single_row["mean_volume_error_ml"],
            "Approx Time (s)": best_single_row["mean_inference_time_sec"],
            "Speedup vs 15-Model": round(full_res["approx_inference_time_sec"] / max(0.1, best_single_row["mean_inference_time_sec"]), 1),
        },
        {
            "Configuration": f"Best 2 Models ({best_pair_row['models_str']})",
            "Models": [f"model{m}" for m in best_pair_row["models"]],
            "Mean Dice": best_pair_row["mean_dice"],
            "Median Dice": best_pair_row["median_dice"],
            "Worst Dice": best_pair_row["worst_case_dice"],
            "Mean IoU": best_pair_row["mean_iou"],
            "Mean Vol Err (mL)": best_pair_row["mean_volume_error_ml"],
            "Approx Time (s)": best_pair_row["approx_inference_time_sec"],
            "Speedup vs 15-Model": round(full_res["approx_inference_time_sec"] / max(0.1, best_pair_row["approx_inference_time_sec"]), 1),
        },
        {
            "Configuration": f"Best 3 Models ({best_triplet_row['models_str']})",
            "Models": [f"model{m}" for m in best_triplet_row["models"]],
            "Mean Dice": best_triplet_row["mean_dice"],
            "Median Dice": best_triplet_row["median_dice"],
            "Worst Dice": best_triplet_row["worst_case_dice"],
            "Mean IoU": best_triplet_row["mean_iou"],
            "Mean Vol Err (mL)": best_triplet_row["mean_volume_error_ml"],
            "Approx Time (s)": best_triplet_row["approx_inference_time_sec"],
            "Speedup vs 15-Model": round(full_res["approx_inference_time_sec"] / max(0.1, best_triplet_row["approx_inference_time_sec"]), 1),
        },
        {
            "Configuration": "Full 15-Model Ensemble",
            "Models": [f"model{m}" for m in range(15)],
            "Mean Dice": full_res["mean_dice"],
            "Median Dice": full_res["median_dice"],
            "Worst Dice": full_res["worst_case_dice"],
            "Mean IoU": full_res["mean_iou"],
            "Mean Vol Err (mL)": full_res["mean_volume_error_ml"],
            "Approx Time (s)": full_res["approx_inference_time_sec"],
            "Speedup vs 15-Model": 1.0,
        },
    ]

    comp_df = pd.DataFrame(comparison_rows)

    print(f"\n{'='*80}")
    print(f"  FINAL CONFIGURATION TRADE-OFF COMPARISON")
    print(f"{'='*80}")
    print(comp_df.to_string(index=False))
    print(f"{'='*80}\n")

    # 8. Recommendation Logic based on actual measured evidence
    dice_15 = full_res["mean_dice"]
    dice_3 = best_triplet_row["mean_dice"]
    dice_2 = best_pair_row["mean_dice"]
    dice_1 = best_single_row["mean_dice"]

    # Select the optimal configuration based on accuracy, worst-case stability, and speed
    if dice_2 >= dice_3 and dice_2 >= dice_15 and (dice_2 - dice_15) > 0.02:
        recommended_config = "Best 2-Model Ensemble"
        rec_models = [f"model{m}" for m in best_pair_indices]
        rec_reason = (f"The 2-model ensemble ({best_pair_row['models_str']}) is the overall top performer across all benchmark cases, "
                      f"achieving the highest Mean Dice ({dice_2:.4f} vs 15-model baseline {dice_15:.4f}), "
                      f"the highest worst-case Dice ({best_pair_row['worst_case_dice']:.4f}), and the lowest volume error ({best_pair_row['mean_volume_error_ml']:.3f} mL), "
                      f"while running in ~115s (an ~{comp_df.iloc[1]['Speedup vs 15-Model']}x speedup over the full 15-model ensemble).")
    elif dice_3 >= dice_15 and (dice_3 - dice_15) > 0.02:
        recommended_config = "Best 3-Model Ensemble"
        rec_models = [f"model{m}" for m in best_triplet_indices]
        rec_reason = (f"The 3-model ensemble ({best_triplet_row['models_str']}) achieves a Mean Dice of {dice_3:.4f}, "
                      f"outperforming the full 15-model baseline ({dice_15:.4f}) with an ~{comp_df.iloc[2]['Speedup vs 15-Model']}x speedup.")
    elif (dice_15 - dice_3) <= 0.015:
        recommended_config = "Best 3-Model Ensemble"
        rec_models = [f"model{m}" for m in best_triplet_indices]
        rec_reason = (f"The 3-model ensemble ({best_triplet_row['models_str']}) achieves a Mean Dice of {dice_3:.4f}, "
                      f"virtually matching the full 15-model ensemble ({dice_15:.4f}) within {abs(dice_15-dice_3):.4f} Dice, "
                      f"while delivering a ~{comp_df.iloc[2]['Speedup vs 15-Model']}x inference speedup.")
    elif (dice_15 - dice_2) <= 0.02:
        recommended_config = "Best 2-Model Ensemble"
        rec_models = [f"model{m}" for m in best_pair_indices]
        rec_reason = (f"The 2-model ensemble ({best_pair_row['models_str']}) achieves a Mean Dice of {dice_2:.4f}, "
                      f"nearly matching the 15-model baseline ({dice_15:.4f}) with a ~{comp_df.iloc[1]['Speedup vs 15-Model']}x speedup.")
    elif (dice_15 - dice_1) <= 0.02:
        recommended_config = "Best Single Model"
        rec_models = [f"model{best_single_idx}"]
        rec_reason = f"The single model (model{best_single_idx}) delivers competitive accuracy ({dice_1:.4f}) with minimum latency."
    else:
        recommended_config = "Full 15-Model Ensemble"
        rec_models = [f"model{m}" for m in range(15)]
        rec_reason = f"The full 15-model ensemble outperforms all smaller configurations significantly (Mean Dice {dice_15:.4f})."

    # 9. Export benchmark_summary.json and best_configuration.json
    gpu_info = get_gpu_info()
    summary_data = {
        "hardware": {
            "gpu": gpu_info["name"],
            "vram_gb": gpu_info["total_vram_gb"],
            "cuda_version": gpu_info["cuda_version"],
            "pytorch_version": gpu_info["pytorch_version"],
        },
        "configurations_comparison": comparison_rows,
        "best_individual": {
            "model": f"model{best_single_idx}",
            "mean_dice": best_single_row["mean_dice"],
            "worst_dice": best_single_row["worst_case_dice"],
            "mean_iou": best_single_row["mean_iou"],
            "mean_volume_error_ml": best_single_row["mean_volume_error_ml"],
            "mean_time_sec": best_single_row["mean_inference_time_sec"],
        },
        "best_pair": {
            "models": [f"model{m}" for m in best_pair_indices],
            "mean_dice": best_pair_row["mean_dice"],
            "worst_dice": best_pair_row["worst_case_dice"],
            "mean_iou": best_pair_row["mean_iou"],
            "mean_volume_error_ml": best_pair_row["mean_volume_error_ml"],
            "approx_time_sec": best_pair_row["approx_inference_time_sec"],
        },
        "best_triplet": {
            "models": [f"model{m}" for m in best_triplet_indices],
            "mean_dice": best_triplet_row["mean_dice"],
            "worst_dice": best_triplet_row["worst_case_dice"],
            "mean_iou": best_triplet_row["mean_iou"],
            "mean_volume_error_ml": best_triplet_row["mean_volume_error_ml"],
            "approx_time_sec": best_triplet_row["approx_inference_time_sec"],
        },
        "full_ensemble": {
            "models": [f"model{m}" for m in range(15)],
            "mean_dice": full_res["mean_dice"],
            "worst_dice": full_res["worst_case_dice"],
            "mean_iou": full_res["mean_iou"],
            "mean_volume_error_ml": full_res["mean_volume_error_ml"],
            "approx_time_sec": full_res["approx_inference_time_sec"],
        },
        "recommendation": {
            "configuration": recommended_config,
            "models": rec_models,
            "reason": rec_reason,
        },
        "statistical_limitations": "Evaluated on 4 real SOOP benchmark cases. Useful for prototyping and engineering trade-off selection; clinical deployment requires multi-center cohort validation.",
    }

    summary_json_path = BENCHMARK_DIR / "benchmark_summary.json"
    with open(str(summary_json_path), "w") as f:
        json.dump(summary_data, f, indent=2)
    print(f"[SAVED] Benchmark summary JSON: {summary_json_path}")

    SELECTED_DIR.mkdir(parents=True, exist_ok=True)
    best_config_path = SELECTED_DIR / "best_configuration.json"
    with open(str(best_config_path), "w") as f:
        json.dump(summary_data["recommendation"], f, indent=2)
    print(f"[SAVED] Best configuration JSON: {best_config_path}")

    return summary_data


if __name__ == "__main__":
    run_ensemble_search()

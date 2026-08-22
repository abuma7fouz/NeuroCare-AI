"""
Evaluation metrics for stroke lesion segmentation.
Computes Dice, IoU, TP, FP, FN, volumes, and volume errors.
"""
import numpy as np


def compute_metrics(prediction: np.ndarray, ground_truth: np.ndarray, voxel_spacing_mm: tuple) -> dict:
    """
    Compute segmentation metrics between prediction and ground truth binary masks.

    Args:
        prediction: binary mask (0/1), 3D numpy array
        ground_truth: binary mask (0/1), 3D numpy array
        voxel_spacing_mm: tuple of (sx, sy, sz) voxel spacing in mm

    Returns:
        dict with all metrics
    """
    pred = (prediction > 0).astype(np.bool_)
    gt = (ground_truth > 0).astype(np.bool_)

    # Basic counts
    tp = int(np.sum(pred & gt))
    fp = int(np.sum(pred & ~gt))
    fn = int(np.sum(~pred & gt))
    tn = int(np.sum(~pred & ~gt))

    # Dice coefficient
    dice_denom = 2 * tp + fp + fn
    dice = (2.0 * tp / dice_denom) if dice_denom > 0 else 0.0

    # IoU (Jaccard)
    iou_denom = tp + fp + fn
    iou = (float(tp) / iou_denom) if iou_denom > 0 else 0.0

    # Voxel counts
    pred_lesion_voxels = int(np.sum(pred))
    gt_lesion_voxels = int(np.sum(gt))

    # Volume computation
    voxel_volume_mm3 = float(np.prod(voxel_spacing_mm))
    pred_volume_ml = pred_lesion_voxels * voxel_volume_mm3 / 1000.0
    gt_volume_ml = gt_lesion_voxels * voxel_volume_mm3 / 1000.0

    # Volume errors
    abs_volume_error_ml = abs(pred_volume_ml - gt_volume_ml)
    rel_volume_error = (abs_volume_error_ml / gt_volume_ml) if gt_volume_ml > 0 else float('inf')

    return {
        "dice": round(dice, 6),
        "iou": round(iou, 6),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "predicted_lesion_voxels": pred_lesion_voxels,
        "ground_truth_lesion_voxels": gt_lesion_voxels,
        "predicted_volume_ml": round(pred_volume_ml, 4),
        "ground_truth_volume_ml": round(gt_volume_ml, 4),
        "absolute_volume_error_ml": round(abs_volume_error_ml, 4),
        "relative_volume_error": round(rel_volume_error, 4),
        "voxel_volume_mm3": round(voxel_volume_mm3, 6),
    }


def compute_lesion_volume(mask: np.ndarray, voxel_spacing_mm: tuple) -> float:
    """Compute lesion volume in mL from a binary mask."""
    lesion_voxels = int(np.sum(mask > 0))
    voxel_volume_mm3 = float(np.prod(voxel_spacing_mm))
    return lesion_voxels * voxel_volume_mm3 / 1000.0

import os
import sys
import numpy as np
import pandas as pd
import nibabel as nib

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import CASES, get_case_paths
from src.evaluation.metrics import compute_metrics
from src.models.nvauto import ensemble_probabilities

case_probs = {c: [np.load(f'results/benchmark/cache/{c}/model_{i:02d}_prob.npy') for i in range(15)] for c in CASES}
gts = {}
for c in CASES:
    gt_img = nib.load(str(get_case_paths(c)['ground_truth']))
    d = gt_img.get_fdata()
    if d.ndim == 4 and d.shape[-1] == 1:
        d = d[:, :, :, 0]
    gts[c] = (d, gt_img.header.get_zooms()[:3])

configs = {
    'Best 1 Model (model14)': [14],
    'Best 2 Models (model2 + model9)': [2, 9],
    'Best 3 Models (model8 + model11 + model14)': [8, 11, 14],
    'Alternative 3 Models (model2 + model9 + model14)': [2, 9, 14],
    'Full 15-Model Ensemble': list(range(15)),
}

for name, idxs in configs.items():
    print(f"\n{'='*75}")
    print(f"  {name}")
    print(f"{'='*75}")
    dices = []
    vol_errs = []
    for c in CASES:
        m = ensemble_probabilities([case_probs[c][i] for i in idxs])
        res = compute_metrics(m, gts[c][0], gts[c][1])
        dices.append(res['dice'])
        vol_errs.append(res['absolute_volume_error_ml'])
        print(f"  {c:8s}: Dice = {res['dice']:.4f} | IoU = {res['iou']:.4f} | Pred Vol = {res['predicted_volume_ml']:6.2f} mL (GT: {res['ground_truth_volume_ml']:6.2f} mL) | TP={res['tp']:5d} FP={res['fp']:5d} FN={res['fn']:5d}")
    print(f"  -> SUMMARY: Mean Dice = {np.mean(dices):.4f} | Median Dice = {np.median(dices):.4f} | Worst Dice = {np.min(dices):.4f} | Mean Vol Err = {np.mean(vol_errs):.3f} mL")

"""
Validate a SOOP case: report shapes, spacing, affine, orientation, statistics.
Usage: python src/validate_case.py --case sub-1
"""
import argparse
import sys
import os
import io

# Force UTF-8 encoding on standard output for Windows console compatibility
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import get_case_paths, validate_case_files
from src.preprocessing.common import load_nifti, get_nifti_info, squeeze_4d_to_3d, check_physical_space_match, compute_physical_fov

import numpy as np


def validate_case(case_id: str):
    """Run full validation on a case and print a detailed report."""
    print(f"\n{'='*60}")
    print(f"  CASE VALIDATION: {case_id}")
    print(f"{'='*60}\n")

    # 1. Check file existence
    file_status = validate_case_files(case_id)
    print("File Availability:")
    all_exist = True
    for key, info in file_status.items():
        status = "[OK]" if info["exists"] else "[MISSING]"
        if not info["exists"]:
            all_exist = False
        print(f"  {key:15s}: {status}  ({info['path']})")

    if not all_exist:
        print("\n[ERROR] Not all required files exist. Cannot proceed.")
        return False

    # 2. Load and inspect each modality
    paths = {k: v["path"] for k, v in file_status.items()}
    modalities = {}

    for mod_name, path in paths.items():
        print(f"\n{'-'*60}")
        print(f"  {mod_name.upper()}")
        print(f"{'-'*60}")

        img = load_nifti(path)
        info = get_nifti_info(img)

        print(f"  Shape:        {info['shape']}")
        print(f"  Dtype:        {info['dtype']}")
        print(f"  Voxel spacing: {info['voxel_spacing']} mm")
        print(f"  Orientation:  {info['orientation']}")
        print(f"  Min:          {info['min']:.4f}")
        print(f"  Max:          {info['max']:.4f}")
        print(f"  Mean:         {info['mean']:.4f}")
        print(f"  Std:          {info['std']:.4f}")

        fov = compute_physical_fov(img)
        print(f"  FOV (mm):     {tuple(round(f, 1) for f in fov['fov_mm'])}")

        print(f"  Affine (row0): {[round(a, 4) for a in info['affine'][0]]}")
        print(f"  Affine (row1): {[round(a, 4) for a in info['affine'][1]]}")
        print(f"  Affine (row2): {[round(a, 4) for a in info['affine'][2]]}")

        # Check for 4D
        if len(info['shape']) == 4:
            print(f"  [NOTE] 4D volume detected (shape[-1] = {info['shape'][-1]})")
            if info['shape'][-1] == 1:
                print(f"  [INFO] Singleton 4th dim -- can be squeezed to 3D")

        modalities[mod_name] = {"img": img, "info": info}

    # 3. Spatial comparisons
    print(f"\n{'='*60}")
    print(f"  SPATIAL COMPARISONS")
    print(f"{'='*60}")

    # ADC vs TRACE
    adc_img = squeeze_4d_to_3d(modalities["adc"]["img"])
    dwi_img = squeeze_4d_to_3d(modalities["dwi"]["img"])
    gt_img = modalities["ground_truth"]["img"]
    flair_img = modalities["flair"]["img"]

    comparisons = [
        ("ADC vs TRACE/DWI", adc_img, dwi_img),
        ("Ground Truth vs TRACE/DWI", gt_img, dwi_img),
        ("FLAIR vs TRACE/DWI", flair_img, dwi_img),
    ]

    for name, img1, img2 in comparisons:
        result = check_physical_space_match(img1, img2)
        match_str = "[MATCH]" if result["fully_matched"] else "[MISMATCH]"
        print(f"\n  {name}: {match_str}")
        print(f"    Shape:       {result['img1_shape']} vs {result['img2_shape']} -- {'[MATCH]' if result['shape_match'] else '[MISMATCH]'}")
        print(f"    Spacing:     {result['img1_spacing']} vs {result['img2_spacing']} -- {'[MATCH]' if result['spacing_match'] else '[MISMATCH]'}")
        print(f"    Orientation: {result['img1_orientation']} vs {result['img2_orientation']} -- {'[MATCH]' if result['orientation_match'] else '[MISMATCH]'}")
        print(f"    Affine:      {'[MATCH]' if result['affine_match'] else '[MISMATCH]'}")

    # 4. Ground truth statistics
    print(f"\n{'='*60}")
    print(f"  GROUND TRUTH ANALYSIS")
    print(f"{'='*60}")

    gt_data = gt_img.get_fdata()
    unique_vals = np.unique(gt_data)
    lesion_voxels = int(np.sum(gt_data > 0))
    total_voxels = int(np.prod(gt_data.shape[:3]))

    gt_spacing = gt_img.header.get_zooms()[:3]
    voxel_volume_mm3 = float(np.prod(gt_spacing))
    lesion_volume_ml = lesion_voxels * voxel_volume_mm3 / 1000.0

    print(f"  Unique values:     {unique_vals}")
    print(f"  Lesion voxels:     {lesion_voxels}")
    print(f"  Total voxels:      {total_voxels}")
    print(f"  Lesion fraction:   {lesion_voxels/total_voxels:.6f}")
    print(f"  Voxel volume:      {voxel_volume_mm3:.4f} mm3")
    print(f"  Lesion volume:     {lesion_volume_ml:.4f} mL")

    print(f"\n{'='*60}")
    print(f"  VALIDATION COMPLETE: {case_id}")
    print(f"{'='*60}\n")

    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate a SOOP case")
    parser.add_argument("--case", type=str, required=True, help="Case ID (e.g. sub-1)")
    args = parser.parse_args()
    success = validate_case(args.case)
    sys.exit(0 if success else 1)

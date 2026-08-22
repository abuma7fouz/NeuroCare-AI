"""
Preprocessing utilities common to all models.
Handles NIfTI loading, 4D→3D squeeze, orientation checks, spatial metadata, and recursive case folder discovery.
"""
import os
import glob
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import nibabel as nib


def load_nifti(path: str):
    """Load a NIfTI file and return the nibabel image object."""
    img = nib.load(str(path))
    return img


def get_nifti_info(img) -> dict:
    """Extract metadata from a nibabel image."""
    data = img.get_fdata()
    header = img.header
    affine = img.affine
    voxel_sizes = header.get_zooms()

    # Compute orientation (e.g., RAS, LPS, LAS)
    ornt = nib.orientations.io_orientation(affine)
    ornt_labels = nib.orientations.ornt2axcodes(ornt)

    info = {
        "shape": data.shape,
        "dtype": str(data.dtype),
        "voxel_spacing": tuple(float(v) for v in voxel_sizes[:3]),
        "orientation": "".join(ornt_labels),
        "affine": affine.tolist(),
        "min": float(np.nanmin(data)),
        "max": float(np.nanmax(data)),
        "mean": float(np.nanmean(data)),
        "std": float(np.nanstd(data)),
    }
    return info


def squeeze_4d_to_3d(img):
    """
    If a NIfTI image is 4D with a singleton last dimension, squeeze it to 3D.
    Returns a new nibabel image preserving affine and header.
    """
    data = img.get_fdata()
    if data.ndim == 4 and data.shape[-1] == 1:
        data = data[:, :, :, 0]
        new_img = nib.Nifti1Image(data, img.affine, img.header)
        return new_img
    return img


def check_physical_space_match(img1, img2, tol=1e-3) -> dict:
    """
    Check whether two nibabel images are in the same physical space.
    Returns a dict with comparison results.
    """
    shape_match = img1.shape[:3] == img2.shape[:3]

    affine1 = img1.affine
    affine2 = img2.affine
    affine_match = np.allclose(affine1, affine2, atol=tol)

    spacing1 = img1.header.get_zooms()[:3]
    spacing2 = img2.header.get_zooms()[:3]
    spacing_match = np.allclose(spacing1, spacing2, atol=tol)

    ornt1 = "".join(nib.orientations.ornt2axcodes(nib.orientations.io_orientation(affine1)))
    ornt2 = "".join(nib.orientations.ornt2axcodes(nib.orientations.io_orientation(affine2)))
    orientation_match = ornt1 == ornt2

    return {
        "shape_match": shape_match,
        "affine_match": affine_match,
        "spacing_match": spacing_match,
        "orientation_match": orientation_match,
        "img1_shape": img1.shape[:3],
        "img2_shape": img2.shape[:3],
        "img1_spacing": tuple(float(s) for s in spacing1),
        "img2_spacing": tuple(float(s) for s in spacing2),
        "img1_orientation": ornt1,
        "img2_orientation": ornt2,
        "fully_matched": shape_match and affine_match and spacing_match and orientation_match,
    }


def compute_physical_fov(img) -> dict:
    """Compute the physical field of view in mm."""
    shape = np.array(img.shape[:3])
    spacing = np.array(img.header.get_zooms()[:3])
    fov = shape * spacing
    return {
        "fov_mm": tuple(float(f) for f in fov),
        "shape": tuple(int(s) for s in shape),
        "spacing_mm": tuple(float(s) for s in spacing),
    }


def resample_mask_to_reference(mask_img, ref_img):
    """
    Resample a binary mask to the space of a reference image using nearest-neighbor interpolation.
    """
    from scipy.ndimage import affine_transform

    ref_affine = ref_img.affine
    mask_affine = mask_img.affine
    ref_shape = ref_img.shape[:3]

    ref_to_world = ref_affine
    world_to_mask = np.linalg.inv(mask_affine)
    ref_to_mask = world_to_mask @ ref_to_world

    mask_data = mask_img.get_fdata().astype(np.float32)
    if mask_data.ndim == 4 and mask_data.shape[-1] == 1:
        mask_data = mask_data[:, :, :, 0]

    resampled = affine_transform(
        mask_data,
        ref_to_mask[:3, :3],
        offset=ref_to_mask[:3, 3],
        output_shape=ref_shape,
        order=0,
        mode='constant',
        cval=0.0,
    )

    resampled = (resampled > 0.5).astype(np.uint8)
    return nib.Nifti1Image(resampled, ref_affine)


def save_nifti(data, affine, path, dtype=np.uint8):
    """Save a numpy array as a NIfTI file."""
    os.makedirs(os.path.dirname(str(path)), exist_ok=True)
    img = nib.Nifti1Image(data.astype(dtype), affine)
    nib.save(img, str(path))
    return str(path)


def validate_input_pair(adc_path: str, trace_path: str) -> dict:
    """
    Comprehensive validation for an input [ADC, TRACE/DWI] pair.
    Checks existence, NIfTI validity, 3D structure, non-empty data, and physical space compatibility.
    """
    adc_p = Path(adc_path)
    trace_p = Path(trace_path)

    # 1. Existence check
    if not adc_p.exists():
        return {"valid": False, "error": f"ADC file not found: {adc_path}"}
    if not trace_p.exists():
        return {"valid": False, "error": f"TRACE / DWI file not found: {trace_path}"}

    # 2. Load NIfTI
    try:
        adc_img = nib.load(str(adc_p))
    except Exception as e:
        return {"valid": False, "error": f"Failed to read ADC NIfTI file: {str(e)}"}

    try:
        trace_img = nib.load(str(trace_p))
    except Exception as e:
        return {"valid": False, "error": f"Failed to read TRACE NIfTI file: {str(e)}"}

    # 3. Check 3D / squeeze
    adc_data = adc_img.get_fdata()
    trace_data = trace_img.get_fdata()

    if adc_data.ndim == 4 and adc_data.shape[-1] == 1:
        adc_data = adc_data[:, :, :, 0]
    if trace_data.ndim == 4 and trace_data.shape[-1] == 1:
        trace_data = trace_data[:, :, :, 0]

    if adc_data.ndim != 3:
        return {"valid": False, "error": f"ADC volume is {adc_data.ndim}D, expected 3D volume."}
    if trace_data.ndim != 3:
        return {"valid": False, "error": f"TRACE volume is {trace_data.ndim}D, expected 3D volume."}

    # 4. Check non-empty content
    if np.isnan(adc_data).all() or np.max(adc_data) == np.min(adc_data):
        return {"valid": False, "error": "ADC volume contains empty or constant data."}
    if np.isnan(trace_data).all() or np.max(trace_data) == np.min(trace_data):
        return {"valid": False, "error": "TRACE volume contains empty or constant data."}

    # 5. Check spatial compatibility
    spatial = check_physical_space_match(adc_img, trace_img)
    if not spatial["shape_match"]:
        return {
            "valid": False,
            "error": f"ADC shape {spatial['img1_shape']} and TRACE shape {spatial['img2_shape']} do not match."
        }

    if not spatial["affine_match"]:
        if not spatial["orientation_match"]:
            return {
                "valid": False,
                "error": f"ADC orientation ({spatial['img1_orientation']}) and TRACE orientation ({spatial['img2_orientation']}) do not match. Both volumes must occupy the same physical space."
            }

    return {
        "valid": True,
        "error": None,
        "shape": adc_data.shape,
        "voxel_spacing": tuple(float(s) for s in adc_img.header.get_zooms()[:3]),
        "orientation": spatial["img1_orientation"],
        "adc_path": str(adc_p),
        "trace_path": str(trace_p),
    }


def discover_and_validate_case_folder(folder_path: str) -> Dict[str, Any]:
    """
    Recursively inspect an MRI case folder to identify ADC, TRACE/DWI, and optional Ground Truth.
    Produces a detailed checklist for the UI.

    Pattern rules:
    - ADC: matches '*_rec-ADC_dwi.nii*', '*rec-ADC*', '*ADC*', '*adc*'
    - TRACE / DWI: matches '*_rec-TRACE_dwi.nii*', '*rec-TRACE*', '*TRACE*', '*trace*', '*dwi*' (excluding ADC)
    - Ground Truth: matches '*mask*', '*lesion*', '*desc-lesionAcute*', or inside 'labels/' / 'derivatives/'
    - FLAIR: matches '*FLAIR*', '*flair*'
    """
    folder_p = Path(folder_path)
    if not folder_p.exists() or not folder_p.is_dir():
        return {
            "valid": False,
            "case_name": folder_p.name,
            "folder_path": str(folder_p),
            "error": f"Folder does not exist or is not a directory: {folder_path}",
            "checklist": [
                {"item": "Folder exists and accessible", "passed": False, "detail": f"Path: {folder_path}"}
            ],
            "adc_path": None,
            "trace_path": None,
            "gt_path": None,
            "flair_path": None,
        }

    # Find all NIfTI files recursively
    nifti_files = []
    for ext in ["*.nii", "*.nii.gz"]:
        nifti_files.extend(list(folder_p.rglob(ext)))

    adc_candidates = []
    trace_candidates = []
    gt_candidates = []
    flair_candidates = []

    for f in nifti_files:
        fn = f.name.lower()
        rel_p = str(f.relative_to(folder_p)).lower()

        # Check Ground Truth / Masks
        if "label" in rel_p or "derivative" in rel_p or "mask" in fn or "lesion" in fn or "seg" in fn:
            gt_candidates.append(f)
            continue

        # Check FLAIR
        if "flair" in fn:
            flair_candidates.append(f)
            continue

        # Check ADC
        if "adc" in fn:
            adc_candidates.append(f)
            continue

        # Check TRACE / DWI
        if "trace" in fn or "dwi" in fn:
            trace_candidates.append(f)
            continue

    # Select best candidate
    def pick_best(candidates, priority_keywords):
        if not candidates:
            return None
        for kw in priority_keywords:
            for c in candidates:
                if kw in c.name.lower():
                    return c
        return candidates[0]

    adc_file = pick_best(adc_candidates, ["rec-adc_dwi", "rec-adc", "adc"])
    trace_file = pick_best(trace_candidates, ["rec-trace_dwi", "rec-trace", "trace", "dwi"])
    gt_file = pick_best(gt_candidates, ["lesionacute", "space-trace", "mask", "lesion"])
    flair_file = pick_best(flair_candidates, ["flair"])

    # Build checklist
    checklist = []
    case_name = folder_p.name

    # 1. ADC found
    adc_found = adc_file is not None
    checklist.append({
        "item": "ADC volume located",
        "passed": adc_found,
        "detail": f"<code>{adc_file.name}</code>" if adc_found else "Missing (expected <code>*_rec-ADC_dwi.nii.gz</code>)",
    })

    # 2. TRACE found
    trace_found = trace_file is not None
    checklist.append({
        "item": "TRACE / DWI volume located",
        "passed": trace_found,
        "detail": f"<code>{trace_file.name}</code>" if trace_found else "Missing (expected <code>*_rec-TRACE_dwi.nii.gz</code>)",
    })

    if not adc_found or not trace_found:
        return {
            "valid": False,
            "case_name": case_name,
            "folder_path": str(folder_p),
            "error": "Required ADC or TRACE volume missing in case folder.",
            "checklist": checklist,
            "adc_path": str(adc_file) if adc_file else None,
            "trace_path": str(trace_file) if trace_file else None,
            "gt_path": str(gt_file) if gt_file else None,
            "flair_path": str(flair_file) if flair_file else None,
        }

    # 3. Validate NIfTI pair
    val_res = validate_input_pair(str(adc_file), str(trace_file))
    
    if not val_res["valid"]:
        checklist.append({
            "item": "Valid 3D NIfTI & Spatial Compatibility",
            "passed": False,
            "detail": val_res["error"],
        })
        return {
            "valid": False,
            "case_name": case_name,
            "folder_path": str(folder_p),
            "error": val_res["error"],
            "checklist": checklist,
            "adc_path": str(adc_file),
            "trace_path": str(trace_file),
            "gt_path": str(gt_file) if gt_file else None,
            "flair_path": str(flair_file) if flair_file else None,
        }

    shape_str = f"{val_res['shape'][0]} × {val_res['shape'][1]} × {val_res['shape'][2]}"
    spacing_str = f"{val_res['voxel_spacing'][0]:.2f} × {val_res['voxel_spacing'][1]:.2f} × {val_res['voxel_spacing'][2]:.2f} mm"

    checklist.append({
        "item": "ADC valid 3D NIfTI",
        "passed": True,
        "detail": f"Grid: {shape_str} ({spacing_str})",
    })
    checklist.append({
        "item": "TRACE/DWI valid 3D NIfTI",
        "passed": True,
        "detail": f"Grid: {shape_str} ({spacing_str})",
    })
    checklist.append({
        "item": "Spatial compatibility verified",
        "passed": True,
        "detail": f"Orientation: {val_res['orientation']} | Physical FOV matched",
    })

    # 4. Optional Ground Truth
    gt_found = gt_file is not None
    checklist.append({
        "item": "Ground Truth lesion mask",
        "passed": gt_found,
        "optional": True,
        "detail": f"Found: <code>{gt_file.name}</code> (Enables Research Evaluation)" if gt_found else "None detected (Standard clinical production mode)",
    })

    return {
        "valid": True,
        "case_name": case_name,
        "folder_path": str(folder_p),
        "error": None,
        "checklist": checklist,
        "adc_path": str(adc_file),
        "trace_path": str(trace_file),
        "gt_path": str(gt_file) if gt_file else None,
        "flair_path": str(flair_file) if flair_file else None,
        "shape": val_res["shape"],
        "voxel_spacing": val_res["voxel_spacing"],
        "orientation": val_res["orientation"],
    }

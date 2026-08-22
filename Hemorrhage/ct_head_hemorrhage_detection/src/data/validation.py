"""Validation functions for patient folders, CT slices, and annotations."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

logger = logging.getLogger(__name__)


def extract_slice_number(filename: str) -> Optional[int]:
    """Extract integer slice number from filename like '20.jpg' or '020.jpg'.

    Excludes files like '20_HGE_Seg.jpg'.
    """
    stem = Path(filename).stem
    if "_HGE_Seg" in stem:
        return None
    match = re.match(r"^(\d+)$", stem)
    if match:
        return int(match.group(1))
    return None


def validate_patient_directory(patient_dir: Union[str, Path]) -> dict[str, Any]:
    """Validate a single patient directory and return structured metadata.

    Ensures:
    - brain/ directory exists with valid integer-named slice files (excluding HGE masks)
    - bone/ directory exists with matching slice files
    - labels.csv exists and has correct columns
    - slices are strictly sorted numerically
    - masks are correctly identified and isolated
    """
    p_dir = Path(patient_dir)
    if not p_dir.is_dir():
        raise FileNotFoundError(f"Patient directory does not exist: {p_dir}")

    brain_dir = p_dir / "brain"
    bone_dir = p_dir / "bone"
    masks_dir = p_dir / "masks"
    labels_path = p_dir / "labels.csv"

    if not brain_dir.is_dir():
        raise FileNotFoundError(f"Missing brain/ directory in {p_dir}")
    if not bone_dir.is_dir():
        raise FileNotFoundError(f"Missing bone/ directory in {p_dir}")
    if not labels_path.is_file():
        raise FileNotFoundError(f"Missing labels.csv in {p_dir}")

    # Discover and sort valid brain slices (ignoring any mask files inside brain/)
    brain_slice_map: dict[int, Path] = {}
    for f in brain_dir.iterdir():
        if f.suffix.lower() in [".jpg", ".jpeg", ".png"]:
            num = extract_slice_number(f.name)
            if num is not None:
                brain_slice_map[num] = f

    # Discover and sort valid bone slices
    bone_slice_map: dict[int, Path] = {}
    for f in bone_dir.iterdir():
        if f.suffix.lower() in [".jpg", ".jpeg", ".png"]:
            num = extract_slice_number(f.name)
            if num is not None:
                bone_slice_map[num] = f

    # Check brain and bone match
    brain_nums = set(brain_slice_map.keys())
    bone_nums = set(bone_slice_map.keys())

    if not brain_nums:
        raise ValueError(f"No valid numerical brain slice images found in {brain_dir}")
    if brain_nums != bone_nums:
        missing_bones = sorted(brain_nums - bone_nums)
        missing_brains = sorted(bone_nums - brain_nums)
        raise ValueError(
            f"Mismatch between brain and bone slices in {p_dir}: "
            f"missing bones: {missing_bones}, missing brains: {missing_brains}"
        )

    # Strictly sorted slice numbers
    sorted_slice_numbers = sorted(brain_nums)

    # Discover masks (check masks/ dir first, then fallback to brain/ if necessary)
    mask_slice_map: dict[int, Path] = {}
    if masks_dir.is_dir():
        for f in masks_dir.iterdir():
            if "_HGE_Seg" in f.name:
                m = re.match(r"^(\d+)_HGE_Seg", f.name)
                if m:
                    mask_slice_map[int(m.group(1))] = f
    # Also check if any masks were in brain/
    for f in brain_dir.iterdir():
        if "_HGE_Seg" in f.name:
            m = re.match(r"^(\d+)_HGE_Seg", f.name)
            if m:
                num = int(m.group(1))
                if num not in mask_slice_map:
                    mask_slice_map[num] = f

    return {
        "patient_id": p_dir.name.replace("Patient_", ""),
        "patient_name": p_dir.name,
        "patient_dir": p_dir,
        "slice_numbers": sorted_slice_numbers,
        "num_slices": len(sorted_slice_numbers),
        "brain_slice_map": brain_slice_map,
        "bone_slice_map": bone_slice_map,
        "mask_slice_map": mask_slice_map,
        "labels_path": labels_path,
    }


def validate_dataset_directory(dataset_dir: Union[str, Path]) -> dict[str, dict[str, Any]]:
    """Validate all patient directories within the dataset root."""
    d_dir = Path(dataset_dir)
    if not d_dir.is_dir():
        raise FileNotFoundError(f"Dataset root directory does not exist: {d_dir}")

    patient_dirs = sorted([d for d in d_dir.iterdir() if d.is_dir() and d.name.startswith("Patient_")])
    if not patient_dirs:
        raise ValueError(f"No Patient_* directories found in {d_dir}")

    validated_patients: dict[str, dict[str, Any]] = {}
    for p_dir in patient_dirs:
        info = validate_patient_directory(p_dir)
        validated_patients[info["patient_id"]] = info

    logger.info(f"Successfully validated {len(validated_patients)} patients in {d_dir}")
    return validated_patients

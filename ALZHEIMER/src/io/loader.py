"""
NIfTI / Analyze image loader with validation.

Supports:
- .nii, .nii.gz (NIfTI)
- .nifti.hdr / .nifti.img (Analyze pair — OASIS format)
- .hdr / .img (standard Analyze pair)

Uses nibabel for all loading.
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Tuple

import nibabel as nib
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class MRIImage:
    """Container for a loaded MRI image with metadata."""
    data: np.ndarray               # 3D numpy array (squeezed)
    affine: np.ndarray             # 4x4 affine matrix
    header: object                 # nibabel header
    spacing: Tuple[float, ...]     # Voxel spacing (mm)
    shape: Tuple[int, ...]         # 3D spatial shape
    path: str                      # Source file path
    orientation: str               # RAS orientation code
    dtype: np.dtype                # Original data type
    voxel_volume_mm3: float        # spacing_x * spacing_y * spacing_z
    physical_dimensions_mm: Tuple[float, ...]  # shape * spacing

    def __repr__(self):
        return (
            f"MRIImage(shape={self.shape}, spacing={self.spacing}, "
            f"voxel_vol={self.voxel_volume_mm3:.4f}mm³, path='{self.path}')"
        )


def _resolve_analyze_path(path: Path) -> Path:
    """
    For Analyze-format files, resolve to the .hdr file.
    Handles .nifti.hdr/.nifti.img and .hdr/.img pairs.
    """
    path_str = str(path)

    # If user provides the .img file, find the .hdr
    if path_str.endswith(".nifti.img"):
        hdr_path = Path(path_str.replace(".nifti.img", ".nifti.hdr"))
        if hdr_path.exists():
            return hdr_path
        raise FileNotFoundError(
            f"Analyze .img file provided but matching .hdr not found: {hdr_path}"
        )
    if path_str.endswith(".img") and not path_str.endswith(".nifti.img"):
        hdr_path = Path(path_str.replace(".img", ".hdr"))
        if hdr_path.exists():
            return hdr_path
        raise FileNotFoundError(
            f"Analyze .img file provided but matching .hdr not found: {hdr_path}"
        )

    return path


def find_mri_in_directory(directory: Path) -> Optional[Path]:
    """
    Find MRI file in a directory, checking common patterns.
    Priority: .nii.gz > .nii > .nifti.hdr > .hdr
    """
    directory = Path(directory)

    # Check for 'original' subdirectory (OASIS structure)
    original_dir = directory / "original"
    search_dirs = [original_dir, directory] if original_dir.exists() else [directory]

    for search_dir in search_dirs:
        # Try NIfTI first
        for ext in [".nii.gz", ".nii"]:
            candidates = list(search_dir.glob(f"*{ext}"))
            if candidates:
                return candidates[0]

        # Try Analyze format (.nifti.hdr for OASIS)
        candidates = list(search_dir.glob("*.nifti.hdr"))
        if candidates:
            return candidates[0]

        # Standard Analyze
        candidates = list(search_dir.glob("*.hdr"))
        if candidates:
            return candidates[0]

    return None


def load_mri(path: str | Path) -> MRIImage:
    """
    Load an MRI image from NIfTI or Analyze format.

    Args:
        path: Path to the MRI file (.nii, .nii.gz, .hdr, .nifti.hdr)
              or a directory containing MRI files.

    Returns:
        MRIImage with 3D data, affine, spacing, and metadata.

    Raises:
        FileNotFoundError: If file does not exist.
        ValueError: If file is invalid or unsupported.
    """
    path = Path(path)

    # If directory, find the MRI file inside
    if path.is_dir():
        found = find_mri_in_directory(path)
        if found is None:
            raise FileNotFoundError(
                f"No supported MRI file found in directory: {path}"
            )
        path = found

    if not path.exists():
        raise FileNotFoundError(f"MRI file not found: {path}")

    # Resolve Analyze pairs
    path = _resolve_analyze_path(path)

    logger.info(f"Loading MRI from: {path}")

    try:
        img = nib.load(str(path))
    except Exception as e:
        raise ValueError(f"Failed to load NIfTI/Analyze file '{path}': {e}")

    data = np.asarray(img.dataobj, dtype=np.float32)
    affine = img.affine.copy()
    header = img.header

    # Squeeze singleton dimensions (e.g., 256x256x128x1 → 256x256x128)
    while data.ndim > 3 and data.shape[-1] == 1:
        data = data.squeeze(axis=-1)

    if data.ndim != 3:
        raise ValueError(
            f"Expected 3D MRI volume, got shape {data.shape} "
            f"(ndim={data.ndim}) from '{path}'"
        )

    # Extract spacing
    zooms = header.get_zooms()
    spacing = tuple(float(z) for z in zooms[:3])

    # Validate spacing
    if any(s <= 0 for s in spacing):
        raise ValueError(f"Invalid voxel spacing {spacing} in '{path}'")

    # Calculate physical properties
    voxel_volume = float(np.prod(spacing))
    physical_dims = tuple(s * d for s, d in zip(spacing, data.shape))

    # Get orientation
    try:
        orient_codes = nib.aff2axcodes(affine)
        orientation = "".join(orient_codes)
    except Exception:
        orientation = "Unknown"

    # Validate data
    if not np.isfinite(data).all():
        logger.warning(f"Non-finite values detected in '{path}', replacing with 0")
        data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)

    if data.max() == data.min():
        raise ValueError(f"Constant-value MRI volume from '{path}' — likely corrupt")

    logger.info(
        f"Loaded MRI: shape={data.shape}, spacing={spacing}, "
        f"range=[{data.min():.2f}, {data.max():.2f}], orient={orientation}"
    )

    return MRIImage(
        data=data,
        affine=affine,
        header=header,
        spacing=spacing,
        shape=data.shape,
        path=str(path),
        orientation=orientation,
        dtype=data.dtype,
        voxel_volume_mm3=voxel_volume,
        physical_dimensions_mm=physical_dims,
    )


def discover_patient_visits(patient_dir: str | Path) -> list:
    """
    Discover MRI visits in a patient directory.

    Looks for directories named MR1, MR2, MR3, etc. and sorts them numerically.

    Args:
        patient_dir: Path to patient directory (e.g., OASIS_UNEST_DATA/OAS2_0001)

    Returns:
        List of dicts with 'visit_id', 'visit_number', 'path', 'mri_path', 'preview_path'.
    """
    patient_dir = Path(patient_dir)
    if not patient_dir.is_dir():
        raise FileNotFoundError(f"Patient directory not found: {patient_dir}")

    visits = []

    for item in sorted(patient_dir.iterdir()):
        if not item.is_dir():
            continue

        # Match MR1, MR2, MR3, ... or visit1, visit2, ...
        name = item.name.upper()
        visit_number = None

        if name.startswith("MR"):
            try:
                visit_number = int(name[2:])
            except ValueError:
                continue
        elif name.startswith("VISIT"):
            try:
                visit_number = int(name[5:])
            except ValueError:
                continue
        else:
            # Try to extract any trailing number
            import re
            match = re.search(r"(\d+)$", name)
            if match:
                visit_number = int(match.group(1))

        if visit_number is None:
            continue

        # Find MRI file in the visit directory
        mri_path = find_mri_in_directory(item)
        if mri_path is None:
            logger.warning(f"No MRI file found in visit directory: {item}")
            continue

        # Find preview if exists
        preview_path = None
        preview_dir = item / "preview"
        if preview_dir.exists():
            pngs = list(preview_dir.glob("*.png"))
            if pngs:
                preview_path = str(pngs[0])

        visits.append({
            "visit_id": item.name,
            "visit_number": visit_number,
            "path": str(item),
            "mri_path": str(mri_path),
            "preview_path": preview_path,
        })

    # Sort by visit number
    visits.sort(key=lambda v: v["visit_number"])

    if not visits:
        raise ValueError(
            f"No valid MRI visits found in patient directory: {patient_dir}"
        )

    logger.info(
        f"Discovered {len(visits)} visits in {patient_dir.name}: "
        f"{[v['visit_id'] for v in visits]}"
    )

    return visits


def discover_patients(data_dir: str | Path) -> list:
    """
    Discover all patients in a dataset directory.

    Args:
        data_dir: Path to dataset root (e.g., OASIS_UNEST_DATA/)

    Returns:
        List of dicts with 'patient_id', 'path', 'num_visits'.
    """
    data_dir = Path(data_dir)
    patients = []

    for item in sorted(data_dir.iterdir()):
        if not item.is_dir():
            continue

        # Check if it contains visit subdirectories
        try:
            visits = discover_patient_visits(item)
            patients.append({
                "patient_id": item.name,
                "path": str(item),
                "num_visits": len(visits),
            })
        except (ValueError, FileNotFoundError):
            continue

    return patients

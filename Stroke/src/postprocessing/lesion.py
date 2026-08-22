"""
Postprocessing and lesion analysis utilities for Stroke MRI Segmentation.
Computes volumetric, spatial, and morphological properties of predicted stroke lesions.
"""
from typing import Dict, Tuple, List, Optional, Any
import numpy as np
from scipy import ndimage


def calculate_lesion_volume(mask: np.ndarray, voxel_spacing: Tuple[float, float, float]) -> Dict[str, Any]:
    """
    Calculate volumetric statistics from a binary segmentation mask.

    Args:
        mask: 3D binary numpy array (X, Y, Z) or (H, W, D)
        voxel_spacing: (sx, sy, sz) voxel dimensions in millimeters

    Returns:
        Dict with voxel_count, voxel_volume_mm3, voxel_volume_ml, and lesion_volume_ml
    """
    voxel_count = int(np.sum(mask > 0))
    voxel_volume_mm3 = float(voxel_spacing[0] * voxel_spacing[1] * voxel_spacing[2])
    voxel_volume_ml = float(voxel_volume_mm3 / 1000.0)
    lesion_volume_ml = float(voxel_count * voxel_volume_ml)

    return {
        "lesion_detected": voxel_count > 0,
        "voxel_count": voxel_count,
        "voxel_spacing_mm": [round(float(s), 4) for s in voxel_spacing],
        "voxel_volume_mm3": round(voxel_volume_mm3, 4),
        "lesion_volume_ml": round(lesion_volume_ml, 3),
        "lesion_volume_cm3": round(lesion_volume_ml, 3),
    }


def extract_lesion_properties(mask: np.ndarray, voxel_spacing: Tuple[float, float, float]) -> Dict[str, Any]:
    """
    Extract detailed anatomical, spatial, and morphological properties of the segmented lesion.

    Args:
        mask: 3D binary numpy array
        voxel_spacing: (sx, sy, sz) voxel dimensions in mm

    Returns:
        Dict containing volume, bounding box, slices affected, component counts, and center of mass.
    """
    vol_stats = calculate_lesion_volume(mask, voxel_spacing)
    if not vol_stats["lesion_detected"]:
        return {
            **vol_stats,
            "num_lesion_components": 0,
            "affected_slices_z": [],
            "affected_slice_count": 0,
            "bounding_box": None,
            "center_of_mass_voxel": None,
        }

    # Connected component analysis
    labeled_mask, num_features = ndimage.label(mask > 0)

    # Coordinates of positive voxels
    coords = np.argwhere(mask > 0)
    x_coords, y_coords, z_coords = coords[:, 0], coords[:, 1], coords[:, 2]

    # Slices with lesion
    unique_z = sorted([int(z) for z in np.unique(z_coords)])

    # Bounding box
    bbox = {
        "x_min": int(np.min(x_coords)),
        "x_max": int(np.max(x_coords)),
        "y_min": int(np.min(y_coords)),
        "y_max": int(np.max(y_coords)),
        "z_min": int(np.min(z_coords)),
        "z_max": int(np.max(z_coords)),
    }

    # Center of mass
    center_of_mass = ndimage.center_of_mass(mask > 0)
    com_voxel = [round(float(c), 1) for c in center_of_mass]

    # Individual component sizes
    component_sizes_voxels = ndimage.sum(mask > 0, labeled_mask, range(1, num_features + 1))
    if isinstance(component_sizes_voxels, float):
        component_sizes_voxels = [component_sizes_voxels]
    else:
        component_sizes_voxels = list(component_sizes_voxels)

    voxel_vol_ml = vol_stats["voxel_volume_mm3"] / 1000.0
    components = [
        {
            "id": i + 1,
            "voxel_count": int(size),
            "volume_ml": round(float(size * voxel_vol_ml), 3),
        }
        for i, size in enumerate(component_sizes_voxels)
    ]
    components = sorted(components, key=lambda c: c["volume_ml"], reverse=True)

    return {
        **vol_stats,
        "num_lesion_components": int(num_features),
        "affected_slices_z": unique_z,
        "affected_slice_count": len(unique_z),
        "bounding_box": bbox,
        "center_of_mass_voxel": com_voxel,
        "components": components,
    }

"""
Anatomical volume calculation from segmentation data.

Volumes are calculated using physical voxel spacing.
All calculations are documented and transparent.

IMPORTANT:
- Volumes are computed from segmentation in the space where it was produced.
- If segmentation is in MNI305 space, volumes reflect MNI305-space geometry.
- The measurement space is always recorded in the output.
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.segmentation.extractor import ExtractionResult, ROIResult

logger = logging.getLogger(__name__)


@dataclass
class VolumeResult:
    """Volume measurements for a single ROI."""
    name: str
    voxel_count: int
    volume_mm3: float
    volume_ml: float       # 1 mL = 1000 mm³
    components: Dict[str, dict] = field(default_factory=dict)
    # components maps e.g. {"left": {"voxel_count": N, "volume_mm3": X, "volume_ml": Y}}


@dataclass
class VisitVolumes:
    """Complete volume measurements for a single visit."""
    visit_id: str
    voxel_spacing: Tuple[float, float, float]
    voxel_volume_mm3: float
    measurement_space: str  # "MNI305" or "native"

    # Primary ROIs
    hippocampus: VolumeResult
    ventricles: VolumeResult
    whole_brain: VolumeResult

    # Secondary ROIs
    secondary_rois: Dict[str, VolumeResult] = field(default_factory=dict)

    # All individual labels
    all_label_volumes: Dict[int, float] = field(default_factory=dict)


def calculate_volumes(
    extraction: ExtractionResult,
    voxel_spacing: Tuple[float, float, float],
    visit_id: str = "unknown",
    measurement_space: str = "MNI305",
) -> VisitVolumes:
    """
    Calculate physical volumes from ROI extraction results.

    Volume (mm³) = voxel_count × voxel_volume
    Volume (mL)  = Volume (mm³) / 1000

    Args:
        extraction: ROI extraction results with voxel counts.
        voxel_spacing: (spacing_x, spacing_y, spacing_z) in mm.
        visit_id: Visit identifier.
        measurement_space: "MNI305" or "native".

    Returns:
        VisitVolumes with all measurements.
    """
    voxel_vol = float(np.prod(voxel_spacing))

    logger.info(
        f"Calculating volumes: spacing={voxel_spacing}, "
        f"voxel_vol={voxel_vol:.4f} mm³, space={measurement_space}"
    )

    # Helper function
    def _roi_to_volume(roi: ROIResult) -> VolumeResult:
        vol_mm3 = roi.voxel_count * voxel_vol
        vol_ml = vol_mm3 / 1000.0

        components = {}
        for comp_name, comp_count in roi.components.items():
            comp_mm3 = comp_count * voxel_vol
            components[comp_name] = {
                "voxel_count": comp_count,
                "volume_mm3": round(comp_mm3, 2),
                "volume_ml": round(comp_mm3 / 1000.0, 4),
            }

        return VolumeResult(
            name=roi.name,
            voxel_count=roi.voxel_count,
            volume_mm3=round(vol_mm3, 2),
            volume_ml=round(vol_ml, 4),
            components=components,
        )

    # Primary ROIs
    hippocampus_vol = _roi_to_volume(extraction.primary_rois["Hippocampus"])
    ventricle_vol = _roi_to_volume(extraction.primary_rois["Ventricles"])

    # Whole brain
    wb_mm3 = extraction.whole_brain_voxels * voxel_vol
    whole_brain_vol = VolumeResult(
        name="Whole Brain",
        voxel_count=extraction.whole_brain_voxels,
        volume_mm3=round(wb_mm3, 2),
        volume_ml=round(wb_mm3 / 1000.0, 4),
    )

    # Secondary ROIs
    secondary = {}
    for roi_name, roi_result in extraction.secondary_rois.items():
        secondary[roi_name] = _roi_to_volume(roi_result)

    # All labels
    all_label_vols = {}
    for label_id, count in extraction.all_label_counts.items():
        all_label_vols[label_id] = round(count * voxel_vol, 2)

    result = VisitVolumes(
        visit_id=visit_id,
        voxel_spacing=voxel_spacing,
        voxel_volume_mm3=round(voxel_vol, 6),
        measurement_space=measurement_space,
        hippocampus=hippocampus_vol,
        ventricles=ventricle_vol,
        whole_brain=whole_brain_vol,
        secondary_rois=secondary,
        all_label_volumes=all_label_vols,
    )

    logger.info(
        f"Volumes: hippocampus={hippocampus_vol.volume_ml:.2f}mL, "
        f"ventricles={ventricle_vol.volume_ml:.2f}mL, "
        f"whole_brain={whole_brain_vol.volume_ml:.2f}mL"
    )

    return result


def volumes_to_dict(volumes: VisitVolumes) -> dict:
    """Serialize VisitVolumes to a JSON-compatible dictionary."""
    def _vol_to_dict(v: VolumeResult) -> dict:
        d = {
            "name": v.name,
            "voxel_count": v.voxel_count,
            "volume_mm3": v.volume_mm3,
            "volume_ml": v.volume_ml,
        }
        if v.components:
            d["components"] = v.components
        return d

    return {
        "visit_id": volumes.visit_id,
        "voxel_spacing_mm": list(volumes.voxel_spacing),
        "voxel_volume_mm3": volumes.voxel_volume_mm3,
        "measurement_space": volumes.measurement_space,
        "hippocampus": _vol_to_dict(volumes.hippocampus),
        "ventricles": _vol_to_dict(volumes.ventricles),
        "whole_brain": _vol_to_dict(volumes.whole_brain),
        "secondary_rois": {
            name: _vol_to_dict(v) for name, v in volumes.secondary_rois.items()
        },
    }


def audit_roi_volume(
    segmentation: np.ndarray,
    voxel_spacing: Tuple[float, float, float],
    roi_name: str,
    label_ids: List[int],
    measurement_space: str = "native",
) -> dict:
    """
    Diagnostic audit returning detailed volume breakdown and metadata for a specific ROI.
    """
    voxel_vol_mm3 = float(np.prod(voxel_spacing))
    seg = np.asarray(segmentation, dtype=np.int16)

    unique_present = np.unique(seg).tolist()
    labels_present = [lid for lid in label_ids if lid in unique_present]

    mask = np.isin(seg, label_ids)
    voxel_count = int(mask.sum())
    volume_mm3 = voxel_count * voxel_vol_mm3
    volume_ml = volume_mm3 / 1000.0

    return {
        "roi_name": roi_name,
        "labels_used": label_ids,
        "labels_present": labels_present,
        "voxel_count": voxel_count,
        "voxel_spacing_mm": list(voxel_spacing),
        "voxel_volume_mm3": round(voxel_vol_mm3, 6),
        "volume_mm3": round(volume_mm3, 2),
        "volume_ml": round(volume_ml, 4),
        "measurement_space": measurement_space,
    }


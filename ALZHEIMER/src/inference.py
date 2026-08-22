"""
End-to-End Alzheimer MRI Longitudinal Analysis Orchestration.

Pipeline:
  1. Load & validate native T1 MRI
  2. Register native MRI to MNI305 for UNesT model input
  3. UNesT sliding-window inference (133 classes) in MNI305 space
  4. Inverse affine transform (Label-safe nearest-neighbor) to native space (RAW)
  5. Anatomical intracranial mask constraint & conservative hippocampal post-processing (VALIDATED)
  6. Extract ROIs on validated native segmentation
  7. Compute primary physical volumes in native space
  8. Longitudinal registration & image similarity QC (for spatial comparison)
  9. Multi-visit longitudinal progression & Research Structural Change Score
  10. Structured patient history generation & visualization
"""

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import nibabel as nib
import numpy as np

from src.analysis.history import PatientHistory, build_patient_history, save_patient_history
from src.analysis.progression import (
    ProgressionAnalysis,
    ProgressionPair,
    analyze_patient_progression,
    progression_to_dict,
)
from src.analysis.volumes import VisitVolumes, calculate_volumes, volumes_to_dict
from src.config import OUTPUT_DIR
from src.io.loader import MRIImage, discover_patient_visits, load_mri
from src.models.unest import run_inference
from src.preprocessing.mni305 import (
    inverse_transform_segmentation_to_native,
    register_to_mni305,
)
from src.preprocessing.validation import validate_mri_data
from src.registration.longitudinal import register_longitudinal
from src.segmentation.extractor import ExtractionResult, extract_rois
from src.segmentation.quality import (
    evaluate_segmentation_quality,
    quality_report_to_dict,
    validate_and_postprocess_segmentation,
)
from src.visualization.viewer import save_visualization

logger = logging.getLogger(__name__)


@dataclass
class VisitResult:
    """Complete analysis results for a single visit."""
    visit_id: str
    visit_number: int
    mri: MRIImage
    mri_path: str
    preview_path: Optional[str]

    # Preprocessing
    mni305_registered_path: Optional[str] = None
    mni305_data: Optional[np.ndarray] = None
    mni305_affine: Optional[np.ndarray] = None

    # Segmentation in both spaces (Raw and Validated)
    segmentation_mni305: Optional[np.ndarray] = None
    segmentation_mni305_path: Optional[str] = None
    segmentation_native_raw: Optional[np.ndarray] = None
    segmentation_native_raw_path: Optional[str] = None
    segmentation_native_validated: Optional[np.ndarray] = None
    segmentation_native_validated_path: Optional[str] = None
    segmentation_native: Optional[np.ndarray] = None
    segmentation_native_path: Optional[str] = None
    segmentation_metadata: Optional[dict] = None
    quality_report: Optional[dict] = None

    # Extraction & Volumes (Native Space Primary)
    extraction: Optional[ExtractionResult] = None
    volumes: Optional[VisitVolumes] = None

    # Visualization
    visualization_path: Optional[str] = None


@dataclass
class PatientAnalysis:
    """Complete analysis results for a patient."""
    patient_id: str
    visit_results: List[VisitResult]
    progression: Optional[ProgressionAnalysis] = None
    history: Optional[PatientHistory] = None
    registration_results: Dict[str, dict] = field(default_factory=dict)
    output_dir: Optional[str] = None
    elapsed_seconds: float = 0.0


def analyze_visit(
    visit_info: dict,
    patient_output_dir: Path,
    device: Optional[str] = None,
    skip_segmentation: bool = False,
) -> VisitResult:
    """
    Analyze a single MRI visit in Native Space with Raw vs Validated segmentation tracking.
    """
    visit_id = visit_info["visit_id"]
    visit_number = visit_info["visit_number"]
    mri_path = visit_info["mri_path"]
    preview_path = visit_info.get("preview_path")

    visit_output = patient_output_dir / visit_id
    visit_output.mkdir(parents=True, exist_ok=True)

    logger.info(f"=== Analyzing visit: {visit_id} ===")

    # 1. Load Original Native T1 MRI
    mri = load_mri(mri_path)

    # 2. Validate
    validate_mri_data(mri.data, mri.spacing, mri.path)

    result = VisitResult(
        visit_id=visit_id,
        visit_number=visit_number,
        mri=mri,
        mri_path=mri_path,
        preview_path=preview_path,
    )

    if skip_segmentation:
        return result

    seg_dir = visit_output / "segmentation"
    seg_dir.mkdir(parents=True, exist_ok=True)
    seg_mni_path = seg_dir / "segmentation_mni305.nii.gz"
    seg_native_raw_path = seg_dir / "segmentation_native_raw.nii.gz"
    seg_native_validated_path = seg_dir / "segmentation_native_validated.nii.gz"
    seg_native_path = seg_dir / "segmentation_native.nii.gz"
    meta_path = seg_dir / "segmentation_metadata.json"

    # Check for cached results
    if seg_native_validated_path.exists() and meta_path.exists():
        logger.info(f"Using cached validated native segmentation: {seg_native_validated_path}")
        val_img = nib.load(str(seg_native_validated_path))
        result.segmentation_native_validated = np.asarray(val_img.dataobj, dtype=np.int16)
        while result.segmentation_native_validated.ndim > 3 and result.segmentation_native_validated.shape[-1] == 1:
            result.segmentation_native_validated = result.segmentation_native_validated.squeeze(-1)
        result.segmentation_native_validated_path = str(seg_native_validated_path)
        result.segmentation_native = result.segmentation_native_validated
        result.segmentation_native_path = str(seg_native_path)

        if seg_native_raw_path.exists():
            raw_img = nib.load(str(seg_native_raw_path))
            result.segmentation_native_raw = np.asarray(raw_img.dataobj, dtype=np.int16)
            while result.segmentation_native_raw.ndim > 3 and result.segmentation_native_raw.shape[-1] == 1:
                result.segmentation_native_raw = result.segmentation_native_raw.squeeze(-1)
            result.segmentation_native_raw_path = str(seg_native_raw_path)

        if seg_mni_path.exists():
            mni_img = nib.load(str(seg_mni_path))
            result.segmentation_mni305 = np.asarray(mni_img.dataobj, dtype=np.int16)
            result.segmentation_mni305_path = str(seg_mni_path)
            result.mni305_affine = mni_img.affine.copy()

        with open(meta_path) as f:
            result.segmentation_metadata = json.load(f)
            result.quality_report = result.segmentation_metadata.get("segmentation_quality")

    else:
        # 3. Register to MNI305 for UNesT model input
        preproc_dir = visit_output / "preprocessing"
        mni_result = register_to_mni305(
            input_path=mri_path,
            output_dir=preproc_dir,
            input_data=mri.data,
            input_affine=mri.affine,
        )
        result.mni305_registered_path = mni_result["registered_path"]
        result.mni305_data = mni_result["registered_data"]
        result.mni305_affine = mni_result["registered_affine"]

        # 4. UNesT Inference in MNI305 space (EXACT UNTOUCHED WEIGHTS)
        seg_mni, seg_metadata = run_inference(
            image_data=result.mni305_data,
            image_affine=result.mni305_affine,
            device=device,
            output_path=seg_mni_path,
        )
        result.segmentation_mni305 = seg_mni
        result.segmentation_mni305_path = str(seg_mni_path)

        # 5. Inverse Transform MNI305 Segmentation back to Native Space (Label-safe nearest-neighbor)
        seg_native_raw = inverse_transform_segmentation_to_native(
            seg_mni305=seg_mni,
            mni_affine=result.mni305_affine,
            native_shape=mri.shape,
            native_affine=mri.affine,
            output_path=seg_native_raw_path,
        )
        result.segmentation_native_raw = seg_native_raw
        result.segmentation_native_raw_path = str(seg_native_raw_path)

        # 6. Anatomical Constraint & Conservative Post-Processing
        seg_native_val, postproc_stats, rem_extracranial = validate_and_postprocess_segmentation(
            seg_native_raw=seg_native_raw,
            mri_data=mri.data,
            spacing=mri.spacing,
        )
        result.segmentation_native_validated = seg_native_val
        result.segmentation_native_validated_path = str(seg_native_validated_path)
        result.segmentation_native = seg_native_val
        result.segmentation_native_path = str(seg_native_path)

        # Save validated segmentation to disk
        val_img = nib.Nifti1Image(seg_native_val, mri.affine)
        nib.save(val_img, str(seg_native_validated_path))
        # Also save as primary segmentation_native.nii.gz for seamless compatibility
        nib.save(val_img, str(seg_native_path))

        # Evaluate initial quality report
        q_report = evaluate_segmentation_quality(
            stats=postproc_stats,
            rem_extracranial=rem_extracranial,
        )
        result.quality_report = quality_report_to_dict(q_report)

        # Save metadata
        seg_metadata["patient_visit"] = visit_id
        seg_metadata["original_mri"] = mri_path
        seg_metadata["measurement_space"] = "native"
        seg_metadata["native_spacing"] = list(mri.spacing)
        seg_metadata["native_shape"] = list(mri.shape)
        seg_metadata["native_voxel_volume_mm3"] = mri.voxel_volume_mm3
        seg_metadata["raw_segmentation_path"] = str(seg_native_raw_path)
        seg_metadata["validated_segmentation_path"] = str(seg_native_validated_path)
        seg_metadata["segmentation_quality"] = result.quality_report
        result.segmentation_metadata = seg_metadata

        with open(meta_path, "w") as f:
            json.dump(seg_metadata, f, indent=2)

    # 7. Extract ROIs on Validated Native Segmentation
    result.extraction = extract_rois(result.segmentation_native)

    # 8. Calculate Primary Physical Volumes in Native Space
    result.volumes = calculate_volumes(
        extraction=result.extraction,
        voxel_spacing=mri.spacing,
        visit_id=visit_id,
        measurement_space="native",
    )

    # Save measurements directory
    meas_dir = visit_output / "measurements"
    meas_dir.mkdir(parents=True, exist_ok=True)
    meas_dict = volumes_to_dict(result.volumes)
    meas_dict["segmentation_quality"] = result.quality_report
    with open(meas_dir / "roi_volumes.json", "w") as f:
        json.dump(meas_dict, f, indent=2)

    # 9. Save visualization (Native overlay)
    viz_path = visit_output / "visualization.png"
    result.visualization_path = save_visualization(
        mri_data=mri.data,
        seg_data=result.segmentation_native,
        output_path=viz_path,
    )

    logger.info(
        f"Visit {visit_id} complete (Native Space): "
        f"Hippocampus={result.volumes.hippocampus.volume_ml:.2f} mL, "
        f"Brain={result.volumes.whole_brain.volume_ml:.1f} mL"
    )

    return result


def analyze_patient(
    patient_path: str | Path,
    output_dir: Optional[str | Path] = None,
    device: Optional[str] = None,
    skip_registration: bool = False,
    visit_dates: Optional[Dict[str, str]] = None,
    force_recompute: bool = False,
) -> PatientAnalysis:
    """
    Run complete longitudinal analysis for a patient across all discovered visits.
    """
    start_time = time.time()
    patient_path = Path(patient_path)
    patient_id = patient_path.name

    if output_dir is None:
        patient_output_dir = OUTPUT_DIR / patient_id
    else:
        patient_output_dir = Path(output_dir)
    patient_output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info(f"ANALYZING PATIENT: {patient_id} (NATIVE SPACE PRIMARY)")
    logger.info("=" * 60)

    # 1. Discover visits
    visits = discover_patient_visits(patient_path)
    if not visits:
        logger.warning(f"No visits found in {patient_path}")
        return PatientAnalysis(
            patient_id=patient_id,
            visit_results=[],
            output_dir=str(patient_output_dir),
        )

    # 2. Analyze each visit independently
    visit_results = []
    for v_info in visits:
        vr = analyze_visit(
            visit_info=v_info,
            patient_output_dir=patient_output_dir,
            device=device,
        )
        visit_results.append(vr)

    # 3. Longitudinal Registration (Spatial Comparison / Alignment QC)
    reg_results = {}
    if not skip_registration and len(visit_results) >= 2:
        reg_dir = patient_output_dir / "registration"
        for i in range(len(visit_results) - 1):
            fixed_vr = visit_results[i]
            moving_vr = visit_results[i + 1]
            pair_key = f"{fixed_vr.visit_id}_to_{moving_vr.visit_id}"
            pair_dir = reg_dir / pair_key

            reg_res = register_longitudinal(
                fixed_path=fixed_vr.mri_path,
                moving_path=moving_vr.mri_path,
                output_dir=pair_dir,
                fixed_id=fixed_vr.visit_id,
                moving_id=moving_vr.visit_id,
            )
            reg_results[pair_key] = reg_res

        # If 3+ visits, also register first-to-last
        if len(visit_results) >= 3:
            first_vr = visit_results[0]
            last_vr = visit_results[-1]
            pair_key = f"{first_vr.visit_id}_to_{last_vr.visit_id}"
            pair_dir = reg_dir / pair_key
            reg_res = register_longitudinal(
                fixed_path=first_vr.mri_path,
                moving_path=last_vr.mri_path,
                output_dir=pair_dir,
                fixed_id=first_vr.visit_id,
                moving_id=last_vr.visit_id,
            )
            reg_results[pair_key] = reg_res

    # 4. Longitudinal Progression Analysis & QC Layer
    valid_volumes = [vr.volumes for vr in visit_results if vr.volumes is not None]
    progression = None
    if len(valid_volumes) >= 2:
        progression = analyze_patient_progression(
            patient_id=patient_id,
            visit_volumes=valid_volumes,
            visit_dates=visit_dates,
            registration_results=reg_results,
        )

        # Save progression.json to patient output dir
        prog_path = patient_output_dir / "progression.json"
        with open(prog_path, "w") as f:
            json.dump(progression_to_dict(progression), f, indent=2)

    # 5. Build and Save Complete Structured Patient History
    history = build_patient_history(
        patient_id=patient_id,
        visit_volumes=valid_volumes,
        progression=progression,
        visit_dates=visit_dates,
    )
    save_patient_history(history, patient_output_dir)

    elapsed = time.time() - start_time

    return PatientAnalysis(
        patient_id=patient_id,
        visit_results=visit_results,
        progression=progression,
        history=history,
        registration_results=reg_results,
        output_dir=str(patient_output_dir),
        elapsed_seconds=round(elapsed, 2),
    )

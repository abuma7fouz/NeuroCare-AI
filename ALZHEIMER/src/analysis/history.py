"""
Patient history builder.

Assembles per-visit volumes and progression metrics into a
structured patient history object for serialization and display.
"""

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from src.analysis.progression import (
    ProgressionAnalysis,
    progression_pair_to_dict,
)
from src.analysis.volumes import VisitVolumes, volumes_to_dict

logger = logging.getLogger(__name__)


@dataclass
class PatientHistory:
    """Complete longitudinal patient history."""
    patient_id: str
    num_visits: int
    analysis_timestamp: str
    model_name: str
    model_version: str
    measurement_space: str

    visits: List[dict]
    progression: List[dict]
    first_to_last: Optional[dict]

    disclaimer: str = (
        "These measurements describe longitudinal structural brain changes "
        "derived from MRI segmentation. They are not, by themselves, a "
        "diagnosis of Alzheimer's disease or any other condition. "
        "Brain volume naturally changes with age. Clinical interpretation "
        "requires correlation with clinical history, cognitive assessments, "
        "and other diagnostic modalities."
    )


def build_patient_history(
    patient_id: str,
    visit_volumes: List[VisitVolumes],
    progression: Optional[ProgressionAnalysis] = None,
    visit_dates: Optional[Dict[str, str]] = None,
) -> PatientHistory:
    """
    Build a complete patient history object.

    Args:
        patient_id: Patient identifier.
        visit_volumes: List of per-visit volume measurements.
        progression: Progression analysis results (if available).
        visit_dates: Optional mapping of visit_id → date string.

    Returns:
        PatientHistory ready for serialization.
    """
    # Build visit entries
    visits = []
    for vol in visit_volumes:
        visit_dict = volumes_to_dict(vol)
        if visit_dates and vol.visit_id in visit_dates:
            visit_dict["date"] = visit_dates[vol.visit_id]
        visits.append(visit_dict)

    # Build progression entries
    prog_list = []
    first_to_last = None

    if progression is not None:
        for pair in progression.consecutive_pairs:
            prog_list.append(progression_pair_to_dict(pair))

        if progression.first_to_last is not None:
            first_to_last = progression_pair_to_dict(progression.first_to_last)

    history = PatientHistory(
        patient_id=patient_id,
        num_visits=len(visit_volumes),
        analysis_timestamp=datetime.now().isoformat(),
        model_name="wholeBrainSeg_Large_UNEST_segmentation",
        model_version="0.2.7",
        measurement_space=visit_volumes[0].measurement_space if visit_volumes else "unknown",
        visits=visits,
        progression=prog_list,
        first_to_last=first_to_last,
    )

    logger.info(
        f"Patient history built: {patient_id}, "
        f"{len(visits)} visits, {len(prog_list)} progression pairs"
    )

    return history


def save_patient_history(
    history: PatientHistory,
    output_dir: str | Path,
) -> dict:
    """
    Save patient history and progression to JSON files.

    Saves:
    - patient_history.json — complete history
    - progression.json — progression analysis only

    Args:
        history: PatientHistory object.
        output_dir: Output directory.

    Returns:
        Dict with paths to saved files.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Full history
    history_dict = {
        "patient_id": history.patient_id,
        "num_visits": history.num_visits,
        "analysis_timestamp": history.analysis_timestamp,
        "model": history.model_name,
        "model_version": history.model_version,
        "measurement_space": history.measurement_space,
        "visits": history.visits,
        "progression": history.progression,
        "first_to_last": history.first_to_last,
        "disclaimer": history.disclaimer,
    }

    history_path = output_dir / "patient_history.json"
    with open(history_path, "w") as f:
        json.dump(history_dict, f, indent=2)

    # Progression only
    progression_dict = {
        "patient_id": history.patient_id,
        "consecutive": history.progression,
        "first_to_last": history.first_to_last,
        "disclaimer": history.disclaimer,
    }

    progression_path = output_dir / "progression.json"
    with open(progression_path, "w") as f:
        json.dump(progression_dict, f, indent=2)

    logger.info(f"Patient history saved to: {output_dir}")

    return {
        "history_path": str(history_path),
        "progression_path": str(progression_path),
    }

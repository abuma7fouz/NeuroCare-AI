"""Dataset management for CT-ICH patient series and slices."""

from dataclasses import dataclass, field
import csv
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np

from src.config import DATASET_DIR, IMAGE_SIZE
from src.data.preprocessing import preprocess_patient_series, preprocess_single_slice
from src.data.slice_loader import SliceLoader
from src.data.validation import validate_dataset_directory, validate_patient_directory
from src.model.labels import CLASS_NAMES, GT_COLUMN_TO_LABEL, LABEL_TO_GT_COLUMN, map_gt_to_model

logger = logging.getLogger(__name__)


@dataclass
class SliceData:
    """Represents a single axial CT slice belonging to a patient."""

    patient_id: str
    slice_number: int
    brain_path: Path
    bone_path: Path
    mask_path: Optional[Path] = None
    ground_truth: dict[str, int] = field(default_factory=dict)
    hemorrhage_types: list[str] = field(default_factory=list)
    raw_labels_row: dict[str, Any] = field(default_factory=dict)

    @property
    def is_positive_gt(self) -> bool:
        """True if ground truth indicates any hemorrhage subtype."""
        return self.ground_truth.get("any", 0) == 1

    @property
    def has_mask(self) -> bool:
        """True if a ground truth segmentation mask file exists."""
        return self.mask_path is not None and self.mask_path.exists()

    def load_brain_image(self, loader: Optional[SliceLoader] = None) -> np.ndarray:
        """Load 2D brain CT image."""
        l = loader or SliceLoader()
        return l.load_image(self.brain_path)

    def load_bone_image(self, loader: Optional[SliceLoader] = None) -> np.ndarray:
        """Load 2D bone CT image."""
        l = loader or SliceLoader()
        return l.load_image(self.bone_path)

    def load_mask_image(self, loader: Optional[SliceLoader] = None) -> Optional[np.ndarray]:
        """Load 2D segmentation mask if available."""
        if self.mask_path is None:
            return None
        l = loader or SliceLoader()
        return l.load_mask(self.mask_path)


@dataclass
class PatientData:
    """Represents a patient series consisting of multiple ordered CT slices."""

    patient_id: str
    patient_dir: Path
    slices: list[SliceData]
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def num_slices(self) -> int:
        return len(self.slices)

    @property
    def positive_gt_slices_count(self) -> int:
        return sum(1 for s in self.slices if s.is_positive_gt)

    @property
    def negative_gt_slices_count(self) -> int:
        return sum(1 for s in self.slices if not s.is_positive_gt)

    @property
    def mask_count(self) -> int:
        return sum(1 for s in self.slices if s.has_mask)

    @property
    def gt_hemorrhage_types_present(self) -> list[str]:
        types_set = set()
        for s in self.slices:
            for t in s.hemorrhage_types:
                if t and t != "No_Hemorrhage":
                    types_set.add(t)
        return sorted(list(types_set))

    def get_slice(self, slice_number: int) -> SliceData:
        """Retrieve slice by integer slice number."""
        for s in self.slices:
            if s.slice_number == slice_number:
                return s
        raise KeyError(f"Slice number {slice_number} not found for patient {self.patient_id}")

    def get_slice_by_index(self, index: int) -> SliceData:
        """Retrieve slice by 0-based sequence index."""
        if 0 <= index < len(self.slices):
            return self.slices[index]
        raise IndexError(f"Index {index} out of range for patient {self.patient_id} ({len(self.slices)} slices)")

    def get_adjacent_slices(self, slice_number: int) -> tuple[Optional[SliceData], SliceData, Optional[SliceData]]:
        """Get (previous_slice, current_slice, next_slice) with boundary checking."""
        current_idx = None
        for idx, s in enumerate(self.slices):
            if s.slice_number == slice_number:
                current_idx = idx
                break
        if current_idx is None:
            raise KeyError(f"Slice {slice_number} not found for patient {self.patient_id}")

        prev_s = self.slices[current_idx - 1] if current_idx > 0 else None
        curr_s = self.slices[current_idx]
        next_s = self.slices[current_idx + 1] if current_idx < len(self.slices) - 1 else None
        return prev_s, curr_s, next_s

    def build_slice_slab(self, slice_number: int, target_size: int = IMAGE_SIZE) -> np.ndarray:
        """Build the 9-channel slab for a single slice in this patient."""
        prev_s, curr_s, next_s = self.get_adjacent_slices(slice_number)
        return preprocess_single_slice(
            brain_path=curr_s.brain_path,
            bone_path=curr_s.bone_path,
            prev_brain_path=prev_s.brain_path if prev_s else None,
            prev_bone_path=prev_s.bone_path if prev_s else None,
            next_brain_path=next_s.brain_path if next_s else None,
            next_bone_path=next_s.bone_path if next_s else None,
            target_size=target_size,
        )

    def build_series_slabs(self, target_size: int = IMAGE_SIZE, loader: Optional[SliceLoader] = None) -> np.ndarray:
        """Build full series of 9-channel slabs (N, 9, 512, 512) for all slices."""
        l = loader or SliceLoader()
        slice_image_pairs = [
            (s.load_brain_image(l), s.load_bone_image(l))
            for s in self.slices
        ]
        return preprocess_patient_series(slice_image_pairs, target_size=target_size)


class DatasetManager:
    """Manager for discovering, caching, and querying patients in the prepared dataset."""

    def __init__(self, dataset_dir: Union[str, Path] = DATASET_DIR) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.loader = SliceLoader()
        self._patient_cache: dict[str, PatientData] = {}
        self._discover_and_load_patients()

    def _discover_and_load_patients(self) -> None:
        """Scan dataset directory, validate structure, and construct PatientData objects."""
        logger.info(f"Scanning dataset at {self.dataset_dir}")
        validated = validate_dataset_directory(self.dataset_dir)

        for pid, p_info in validated.items():
            labels_by_slice: dict[int, dict[str, Any]] = {}
            with open(p_info["labels_path"], "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    s_num = int(row["slice_number"])
                    labels_by_slice[s_num] = dict(row)

            slices: list[SliceData] = []
            for s_num in p_info["slice_numbers"]:
                brain_path = p_info["brain_slice_map"][s_num]
                bone_path = p_info["bone_slice_map"][s_num]
                mask_path = p_info["mask_slice_map"].get(s_num)

                row_dict = labels_by_slice.get(s_num, {})
                gt_dict = map_gt_to_model(row_dict)

                # Parse hemorrhage types string if available
                types_str = str(row_dict.get("hemorrhage_types", ""))
                types_list = [t.strip() for t in types_str.split("|") if t.strip()]

                slice_obj = SliceData(
                    patient_id=pid,
                    slice_number=s_num,
                    brain_path=brain_path,
                    bone_path=bone_path,
                    mask_path=mask_path,
                    ground_truth=gt_dict,
                    hemorrhage_types=types_list,
                    raw_labels_row=row_dict,
                )
                slices.append(slice_obj)

            # Check metadata.json if present
            meta_file = p_info["patient_dir"] / "metadata.json"
            metadata = {}
            if meta_file.is_file():
                try:
                    with open(meta_file, "r") as f:
                        metadata = json.load(f)
                except Exception as e:
                    logger.warning(f"Could not load {meta_file}: {e}")

            patient_obj = PatientData(
                patient_id=pid,
                patient_dir=p_info["patient_dir"],
                slices=slices,
                metadata=metadata,
            )
            self._patient_cache[pid] = patient_obj

        logger.info(f"Loaded {len(self._patient_cache)} patients: {list(self._patient_cache.keys())}")

    def list_patient_ids(self) -> list[str]:
        """List all available patient IDs."""
        return sorted(list(self._patient_cache.keys()))

    def get_patient(self, patient_id: str) -> PatientData:
        """Get PatientData by patient ID (e.g. '092' or 'Patient_092')."""
        pid = patient_id.replace("Patient_", "")
        if pid in self._patient_cache:
            return self._patient_cache[pid]
        raise KeyError(f"Patient ID {patient_id!r} not found. Available: {self.list_patient_ids()}")

    def get_all_patients(self) -> list[PatientData]:
        """Return list of all PatientData objects."""
        return [self._patient_cache[pid] for pid in self.list_patient_ids()]

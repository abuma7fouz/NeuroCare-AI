"""Tests for data discovery, slice ordering, matching, and validation."""

from pathlib import Path
import pytest

from src.config import DATASET_DIR
from src.data.dataset import DatasetManager
from src.data.validation import extract_slice_number, validate_dataset_directory, validate_patient_directory
from src.model.labels import CLASS_NAMES, DISPLAY_NAMES, LABEL_TO_DISPLAY


def test_extract_slice_number():
    """Verify numeric slice extraction and exclusion of HGE masks."""
    assert extract_slice_number("1.jpg") == 1
    assert extract_slice_number("20.jpg") == 20
    assert extract_slice_number("031.png") == 31
    assert extract_slice_number("15_HGE_Seg.jpg") is None
    assert extract_slice_number("sample_text.jpg") is None


def test_patient_validation():
    """Verify patient discovery and numeric slice ordering for all 4 patients."""
    validated = validate_dataset_directory(DATASET_DIR)
    assert len(validated) == 4
    for pid in ["074", "092", "094", "125"]:
        assert pid in validated
        info = validated[pid]
        nums = info["slice_numbers"]
        # Strictly sorted numerically
        assert nums == sorted(nums)
        # Brain and bone maps have equal sizes and match
        assert len(info["brain_slice_map"]) == len(info["bone_slice_map"])
        assert set(info["brain_slice_map"].keys()) == set(info["bone_slice_map"].keys())


def test_dataset_manager():
    """Verify DatasetManager loading and query methods."""
    mgr = DatasetManager(dataset_dir=DATASET_DIR)
    pids = mgr.list_patient_ids()
    assert set(pids) == {"074", "092", "094", "125"}

    # Check Patient 092
    p92 = mgr.get_patient("092")
    assert p92.num_slices == 31
    assert p92.positive_gt_slices_count == 11
    assert p92.negative_gt_slices_count == 20
    assert p92.mask_count == 11
    assert "Intraparenchymal" in p92.gt_hemorrhage_types_present

    # Check Patient 125 (Normal control)
    p125 = mgr.get_patient("125")
    assert p125.num_slices == 40
    assert p125.positive_gt_slices_count == 0
    assert p125.negative_gt_slices_count == 40
    assert p125.mask_count == 0

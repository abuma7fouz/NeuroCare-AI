"""
Automated Production Regression Test Suite for NVAUTO-BEST2.
Verifies the production inference pipeline on all 4 SOOP benchmark cases (sub-1, sub-10, sub-100, sub-1000).
"""
import os
import sys
import io
import time
import json
import unittest
from pathlib import Path
import numpy as np
import torch
import nibabel as nib

# Force UTF-8 standard streams on Windows
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

# Ensure project root is in sys.path
PROJECT_ROOT = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    PRODUCTION_CONFIG_NAME,
    PRODUCTION_MODEL_INDICES,
    CASES,
    get_case_paths,
    OUTPUTS_DIR,
)
from src.preprocessing.common import validate_input_pair, load_nifti
from src.models.nvauto import get_gpu_info
from src.inference import run_production_inference
from src.evaluation.metrics import compute_metrics


class TestProductionInference(unittest.TestCase):
    """Regression test suite for production NVAUTO-BEST2 pipeline."""

    @classmethod
    def setUpClass(cls):
        cls.device_str = "cuda" if torch.cuda.is_available() else "cpu"
        cls.gpu_info = get_gpu_info()
        print(f"\n{'='*70}")
        print(f"  PRODUCTION REGRESSION TEST SUITE (NVAUTO-BEST2)")
        print(f"  Device: {cls.gpu_info['name']} | CUDA: {cls.gpu_info['cuda_version']} | VRAM: {cls.gpu_info['total_vram_gb']} GB")
        print(f"{'='*70}\n")

    def test_01_hardware_and_environment(self):
        """Verify CUDA availability and PyTorch configuration."""
        self.assertTrue(torch.cuda.is_available(), "CUDA must be available on the target GPU machine.")
        self.assertIn("Quadro T2000", self.gpu_info["name"])
        self.assertGreaterEqual(self.gpu_info["total_vram_gb"], 3.5)

    def test_02_input_validation(self):
        """Verify input validation handles valid pairs and rejects invalid files."""
        p = get_case_paths("sub-1")
        # Valid pair
        val_res = validate_input_pair(str(p["adc"]), str(p["dwi"]))
        self.assertTrue(val_res["valid"])
        self.assertIsNone(val_res["error"])

        # Non-existent file
        inv_res = validate_input_pair("non_existent_adc.nii.gz", str(p["dwi"]))
        self.assertFalse(inv_res["valid"])
        self.assertIn("not found", inv_res["error"])

    def test_02b_folder_discovery(self):
        """Verify recursive case folder discovery on all 4 SOOP cases."""
        from src.preprocessing.common import discover_and_validate_case_folder
        for case_id in ["sub-1", "sub-10", "sub-100", "sub-1000"]:
            f_res = discover_and_validate_case_folder(f"SOOP_4_cases/{case_id}")
            self.assertTrue(f_res["valid"], f"Failed folder discovery on {case_id}")
            self.assertIsNotNone(f_res["adc_path"])
            self.assertIsNotNone(f_res["trace_path"])
            self.assertIsNotNone(f_res["gt_path"])
            self.assertEqual(f_res["case_name"], case_id)

    def _run_and_validate_case(self, case_id: str, expected_dice: float, expected_vol: float, tol_dice: float = 0.05):
        """Helper to run production inference on a case and validate metrics."""
        paths = get_case_paths(case_id)
        out_dir = OUTPUTS_DIR / f"test_prod_{case_id}"

        result = run_production_inference(
            adc_path=str(paths["adc"]),
            trace_path=str(paths["dwi"]),
            output_dir=str(out_dir),
            output_mask_filename="prediction.nii.gz",
            model_indices=PRODUCTION_MODEL_INDICES,
            configuration_name=PRODUCTION_CONFIG_NAME,
            ground_truth_path=str(paths["ground_truth"]),
            device_str=self.device_str,
            save_viz=True,
        )

        self.assertEqual(result["status"], "success")
        self.assertEqual(result["configuration"], PRODUCTION_CONFIG_NAME)
        self.assertEqual(result["models"], ["model2", "model9"])
        self.assertTrue(Path(result["mask_file"]).exists())
        self.assertTrue(Path(result["metadata_file"]).exists())

        # Verify NIfTI mask geometry matches input
        trace_nii = nib.load(str(paths["dwi"]))
        mask_nii = nib.load(result["mask_file"])
        self.assertEqual(trace_nii.shape[:3], mask_nii.shape[:3])
        self.assertTrue(np.allclose(trace_nii.affine, mask_nii.affine, atol=1e-3))

        # Check metrics against benchmark expectation
        self.assertIn("metrics", result)
        m = result["metrics"]
        print(f"  [{case_id:8s}] Measured Dice: {m['dice']:.4f} (Expected ≈ {expected_dice:.4f}) | Pred Vol: {m['predicted_volume_ml']:.2f} mL (GT: {m['ground_truth_volume_ml']:.2f} mL) | Latency: {result['inference_time_sec']}s")

        self.assertAlmostEqual(m["dice"], expected_dice, delta=tol_dice, msg=f"Dice on {case_id} diverged from benchmark result!")
        return m

    def test_03_production_case_sub1(self):
        """Regression test on sub-1 (Moderate infarct)."""
        self._run_and_validate_case(case_id="sub-1", expected_dice=0.6675, expected_vol=17.10)

    def test_04_production_case_sub10(self):
        """Regression test on sub-10 (Small-moderate acute infarct)."""
        self._run_and_validate_case(case_id="sub-10", expected_dice=0.7206, expected_vol=8.50)

    def test_05_production_case_sub100(self):
        """Regression test on sub-100 (Large acute infarct)."""
        self._run_and_validate_case(case_id="sub-100", expected_dice=0.8477, expected_vol=52.01)

    def test_06_production_case_sub1000(self):
        """Regression test on sub-1000 (Tiny focal infarct, 0.21 mL)."""
        self._run_and_validate_case(case_id="sub-1000", expected_dice=0.7917, expected_vol=0.14)


if __name__ == "__main__":
    unittest.main(verbosity=2)

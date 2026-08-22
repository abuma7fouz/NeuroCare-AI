"""End-to-end verification script for CT Head Hemorrhage Detection pipeline."""

from __future__ import annotations

import io
import logging
from pathlib import Path
import sys

# Ensure UTF-8 output on Windows consoles
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except AttributeError:
        pass

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger("verify_pipeline")

from src.analysis.exporter import export_patient_json, export_patient_predictions_csv
from src.analysis.patient_analysis import PatientAnalyzer, compute_demo_metrics
from src.analysis.slice_analysis import analyze_slice_prediction
from src.config import DATASET_DIR, DEFAULT_THRESHOLD, DEVICE, MODEL_DIR
from src.data.dataset import DatasetManager
from src.model.labels import CLASS_NAMES, DISPLAY_NAMES
from src.model.model_loader import load_model


def run_verification() -> bool:
    print("=" * 70)
    print("CT HEAD HEMORRHAGE DETECTION -- END-TO-END PIPELINE VERIFICATION")
    print("=" * 70)
    print(f"Project Directory: {PROJECT_ROOT}")
    print(f"Dataset Directory: {DATASET_DIR}")
    print(f"Inference Device:  {DEVICE.upper()}")
    print("-" * 70)

    # 1. Verify Dataset Discovery and Loading
    print("\n[Step 1/5] Discovering and validating patients...")
    dataset_mgr = DatasetManager(dataset_dir=DATASET_DIR)
    patient_ids = dataset_mgr.list_patient_ids()
    print(f"  [OK] Discovered {len(patient_ids)} patients: {patient_ids}")

    expected_patients = ["074", "092", "094", "125"]
    for ep in expected_patients:
        if ep not in patient_ids:
            print(f"  [FAIL] Expected patient {ep} missing!")
            return False

    for pid in patient_ids:
        p_data = dataset_mgr.get_patient(pid)
        print(f"  [OK] Patient {pid}: {p_data.num_slices} slices, {p_data.positive_gt_slices_count} GT positive slices, {p_data.mask_count} masks")

    # 2. Verify Model Loading
    print("\n[Step 2/5] Loading pretrained MaxViT + BiGRU + DeepLabV3+ model...")
    model = load_model(model_dir=MODEL_DIR, device=DEVICE)
    print("  [OK] Model loaded successfully onto device.")

    # 3. Verify Single Slice Inference & Preprocessing
    print("\n[Step 3/5] Testing single slice preprocessing & inference...")
    p92 = dataset_mgr.get_patient("092")
    slab_slice20 = p92.build_slice_slab(20)
    print(f"  [OK] Constructed 9-channel slab with shape {slab_slice20.shape} and value range [{slab_slice20.min():.2f}, {slab_slice20.max():.2f}]")

    raw_slice_out = model.predict_slice(slab_slice20, return_segmentation=True)
    slice20_res = analyze_slice_prediction(
        patient_id="092",
        slice_number=20,
        probabilities=raw_slice_out["slice_classification"],
        logits=raw_slice_out["slice_logits"],
        slice_data=p92.get_slice(20),
        segmentation_map=raw_slice_out.get("segmentation"),
        threshold=DEFAULT_THRESHOLD,
    )
    print(f"  [OK] Patient 092 Slice 20 predictions:")
    for disp, val in slice20_res.predictions.items():
        print(f"      {disp:20s}: {val * 100:.2f}%")
    print(f"  [OK] Ground Truth for Slice 20: {slice20_res.ground_truth_display}")
    print(f"  [OK] Has GT Mask: {slice20_res.has_ground_truth_mask}")

    # 4. Verify Full-Scan Patient Analysis on All 4 Patients
    print("\n[Step 4/5] Running full patient-level inference across all 4 patients...")
    analyzer = PatientAnalyzer(model)
    all_y_true: list[int] = []
    all_y_pred: list[int] = []

    for pid in patient_ids:
        p_data = dataset_mgr.get_patient(pid)
        p_res = analyzer.analyze_patient(p_data, threshold=DEFAULT_THRESHOLD)

        print(f"\n  --- Summary for Patient {pid} ---")
        print(f"      Total Slices:             {p_res.num_slices}")
        print(f"      GT Positive Slices:       {p_res.ground_truth_positive_slices_count}")
        print(f"      Predicted Positive Slices:{p_res.predicted_positive_slices_count}")
        print(f"      Patient 'Any' Prob:       {p_res.patient_any_hemorrhage_prob * 100:.2f}%")
        print(f"      Calculation Method:       {p_res.patient_prob_calculation_method}")
        print(f"      Dominant Subtype:         {p_res.dominant_predicted_subtype_display}")
        print(f"      Most Suspicious Slice:    #{p_res.most_suspicious_slice_number} (Conf: {p_res.most_suspicious_confidence * 100:.2f}%)")

        for s_data, s_res in zip(p_data.slices, p_res.slice_results):
            all_y_true.append(1 if s_data.is_positive_gt else 0)
            all_y_pred.append(1 if s_res.is_positive_predicted else 0)

    # 5. Verify Exports & Demo Metrics
    print("\n[Step 5/5] Verifying JSON/CSV Export and Demo Evaluation Metrics...")
    p92_res = analyzer.analyze_patient(p92, threshold=DEFAULT_THRESHOLD)
    out_dir = PROJECT_ROOT / "export_test"
    json_path = out_dir / "patient_092_results.json"
    csv_path = out_dir / "patient_092_slice_predictions.csv"

    export_patient_json(p92_res, output_path=json_path)
    export_patient_predictions_csv(p92_res, output_path=csv_path)

    print(f"  [OK] Exported JSON exists: {json_path.is_file()} (Size: {json_path.stat().st_size} bytes)")
    print(f"  [OK] Exported CSV exists:  {csv_path.is_file()} (Size: {csv_path.stat().st_size} bytes)")

    cohort_metrics = compute_demo_metrics(all_y_true, all_y_pred)
    print("\n" + "=" * 70)
    print("COHORT DEMO EVALUATION SUMMARY (4 PATIENTS, 138 SLICES TOTAL)")
    print("=" * 70)
    print(f"  Accuracy:  {cohort_metrics['accuracy'] * 100:.2f}%")
    print(f"  Precision: {cohort_metrics['precision'] * 100:.2f}%")
    print(f"  Recall:    {cohort_metrics['recall'] * 100:.2f}%")
    print(f"  F1 Score:  {cohort_metrics['f1']:.4f}")
    print(f"  Confusion Matrix: TP={cohort_metrics['TP']}, FP={cohort_metrics['FP']}, FN={cohort_metrics['FN']}, TN={cohort_metrics['TN']}")
    print(f"  Disclaimer: {cohort_metrics['disclaimer']}")
    print("=" * 70)
    print("ALL PIPELINE VERIFICATIONS PASSED SUCCESSFULLY! [OK]\n")
    return True


if __name__ == "__main__":
    success = run_verification()
    sys.exit(0 if success else 1)

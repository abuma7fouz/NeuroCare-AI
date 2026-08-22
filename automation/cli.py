import os
import sys
import argparse
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from automation.router import PatientRouter
from automation.runner import ModelRunner

def main():
    parser = argparse.ArgumentParser(description="Medical AI Automation Pipeline")
    parser.add_argument("--inputs-dir", type=str, default=str(PROJECT_ROOT / "NEW_PATIENT_INPUTS"), help="Directory with patient inputs")
    parser.add_argument("--manifest", type=str, default=str(PROJECT_ROOT / "NEW_PATIENT_INPUTS" / "cohort_manifest.json"), help="Path to cohort manifest JSON")
    parser.add_argument("--output-dir", type=str, default=str(PROJECT_ROOT / "AUTOMATION_OUTPUTS"), help="Directory for automation outputs")
    args = parser.parse_args()
    
    print("========================================")
    print("MEDICAL AI AUTOMATION PIPELINE (PHASE 2A)")
    print("========================================")
    
    router = PatientRouter(
        new_patient_inputs_dir=args.inputs_dir,
        cohort_manifest_path=args.manifest
    )
    
    runner = ModelRunner(output_base_dir=args.output_dir)
    
    patients_to_run = ["P001", "P002", "P003", "P004", "P005", "P006"]
    
    for pid in patients_to_run:
        print(f"\n--- Processing Patient: {pid} ---")
        plan = router.route(pid)
        
        print(f"Validation Status: {plan.validation_status}")
        if plan.validation_status != "VALID":
            print(f"Skipping {pid} due to invalid status.")
            continue
            
        print(f"Models Required:")
        print(f"  Alzheimer:  {'YES' if plan.alzheimer_required else 'NO'}")
        print(f"  Stroke:     {'YES' if plan.stroke_required else 'NO'}")
        print(f"  Hemorrhage: {'YES' if plan.hemorrhage_required else 'NO'}")
        
        print(f"Executing models...")
        result = runner.run_plan(plan)
        
        print(f"Finished processing {pid}.")
        
    print("\n========================================")
    print("PIPELINE EXECUTION COMPLETE")
    print(f"Outputs saved to: {args.output_dir}")
    print("========================================")

if __name__ == "__main__":
    main()

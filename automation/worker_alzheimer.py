import os
import sys
import json
import argparse
from pathlib import Path

PROJECT_ROOT = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ALZ_DIR = PROJECT_ROOT / "ALZHEIMER"
if str(ALZ_DIR) not in sys.path:
    sys.path.insert(0, str(ALZ_DIR))

from src.inference import analyze_patient
from automation.adapters import normalize_alzheimer

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_path", required=True)
    parser.add_argument("--output_file", required=True)
    args = parser.parse_args()

    patient_analysis = analyze_patient(patient_path=args.dataset_path, device="cuda")
    normalized = normalize_alzheimer(patient_analysis)
    
    with open(args.output_file, 'w', encoding='utf-8') as f:
        json.dump(normalized, f)

if __name__ == "__main__":
    main()

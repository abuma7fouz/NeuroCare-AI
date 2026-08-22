import os
import sys
import json
import argparse
from pathlib import Path

PROJECT_ROOT = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HEM_DIR = PROJECT_ROOT / "Hemorrhage" / "ct_head_hemorrhage_detection"
if str(HEM_DIR) not in sys.path:
    sys.path.insert(0, str(HEM_DIR))

from src.data.dataset import DatasetManager
from src.analysis.patient_analysis import PatientAnalyzer
from src.model.model_loader import load_model
from src.config import MODEL_DIR
from automation.adapters import normalize_hemorrhage

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_dir", required=True)
    parser.add_argument("--output_file", required=True)
    args = parser.parse_args()

    dataset_mgr = DatasetManager(dataset_dir=args.dataset_dir)
    pids = dataset_mgr.list_patient_ids()
    if not pids:
        raise ValueError("No patients found in hemorrhage_current dataset")
        
    inner_pid = pids[0]
    p_data = dataset_mgr.get_patient(inner_pid)
    
    model = load_model(model_dir=MODEL_DIR, device="cuda")
    analyzer = PatientAnalyzer(model)
    p_res = analyzer.analyze_patient(p_data, threshold=0.5)
    
    normalized = normalize_hemorrhage(p_res)
    
    with open(args.output_file, 'w', encoding='utf-8') as f:
        json.dump(normalized, f)

if __name__ == "__main__":
    main()

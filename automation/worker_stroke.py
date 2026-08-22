import os
import sys
import json
import argparse
from pathlib import Path

PROJECT_ROOT = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
STROKE_DIR = PROJECT_ROOT / "Stroke"
if str(STROKE_DIR) not in sys.path:
    sys.path.insert(0, str(STROKE_DIR))

from src.inference import run_production_inference
from automation.adapters import normalize_stroke

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adc_path", required=True)
    parser.add_argument("--trace_path", required=True)
    parser.add_argument("--stroke_out_dir", required=True)
    parser.add_argument("--output_file", required=True)
    args = parser.parse_args()

    raw_res = run_production_inference(
        adc_path=args.adc_path,
        trace_path=args.trace_path,
        output_dir=args.stroke_out_dir,
        device_str="cuda"
    )
    normalized = normalize_stroke(raw_res)
    
    with open(args.output_file, 'w', encoding='utf-8') as f:
        json.dump(normalized, f)

if __name__ == "__main__":
    main()

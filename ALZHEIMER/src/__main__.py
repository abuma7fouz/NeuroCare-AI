"""
Command-Line Interface (CLI) for Alzheimer Longitudinal MRI Analyzer.

Usage:
  python -m src --patient OASIS_UNEST_DATA/OAS2_0001
  python -m src --input OASIS_UNEST_DATA/OAS2_0001/MR1/original/T1.nifti.hdr
  python -m src --patient OASIS_UNEST_DATA/OAS2_0002 --device cuda
"""

import argparse
import logging
import sys
from pathlib import Path

from src.inference import analyze_patient, analyze_visit
from src.io.loader import discover_patient_visits, load_mri
from src.config import OUTPUT_DIR, ensure_dirs


def setup_logging(verbose: bool = False):
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def main():
    parser = argparse.ArgumentParser(
        description="🧠 Alzheimer Longitudinal MRI Analyzer CLI"
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--patient",
        "-p",
        type=str,
        help="Path to patient folder containing longitudinal visits (e.g. OASIS_UNEST_DATA/OAS2_0001)",
    )
    group.add_argument(
        "--input",
        "-i",
        type=str,
        help="Path to single MRI file or single visit directory",
    )

    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default=None,
        help="Output directory (default: outputs/<patient_id>)",
    )
    parser.add_argument(
        "--device",
        "-d",
        type=str,
        default=None,
        choices=["cuda", "cpu"],
        help="Compute device (default: auto-detect)",
    )
    parser.add_argument(
        "--skip-reg",
        action="store_true",
        help="Skip longitudinal spatial registration",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable debug logging",
    )

    args = parser.parse_args()
    setup_logging(args.verbose)
    ensure_dirs()

    print("============================================================")
    print("ALZHEIMER LONGITUDINAL MRI ANALYZER")
    print("============================================================")

    if args.patient:
        patient_path = Path(args.patient)
        if not patient_path.exists():
            print(f"Error: Patient path does not exist: {patient_path}", file=sys.stderr)
            sys.exit(1)

        print(f"Analyzing Patient: {patient_path.name}")
        out_dir = Path(args.output) if args.output else OUTPUT_DIR / patient_path.name

        analysis = analyze_patient(
            patient_path=patient_path,
            output_dir=out_dir,
            device=args.device,
            skip_registration=args.skip_reg,
        )

        print("\n================ Analysis Summary ================")
        print(f"Patient ID: {analysis.patient_id}")
        print(f"Total Visits Analyzed: {len(analysis.visit_results)}")
        print(f"Elapsed Time: {analysis.elapsed_seconds:.2f}s")
        print(f"Outputs written to: {analysis.output_dir}")

        for vr in analysis.visit_results:
            if vr.volumes:
                print(f"\n--- Patient: {analysis.patient_id} | Visit: {vr.visit_id} ---")
                print(f"  Spacing:      {list(vr.volumes.voxel_spacing)} mm")
                print(f"  Hippocampus:  Left: {vr.volumes.hippocampus.components.get('left', {}).get('volume_ml', 0):.2f} mL | Right: {vr.volumes.hippocampus.components.get('right', {}).get('volume_ml', 0):.2f} mL | Total: {vr.volumes.hippocampus.volume_ml:.2f} mL")
                print(f"  Whole Brain:  {vr.volumes.whole_brain.volume_ml:.2f} mL")
                print(f"  Ventricles:   {vr.volumes.ventricles.volume_ml:.2f} mL")

        if analysis.progression and analysis.progression.consecutive_pairs:
            print("\n================ Longitudinal Structural Progression & QC ================")
            if analysis.progression.trajectory_has_unstable_visits:
                print("  [TRAJECTORY NOTICE] Intermediate visits contain unstable volume shifts / reversals.")
            for pair in analysis.progression.consecutive_pairs:
                print(f"\n--- {pair.from_visit} -> {pair.to_visit} (QC: {pair.qc_status}) ---")
                print(f"  Observed regional changes:")
                print(f"    Hippocampus: {pair.hippocampus.percentage_change:+.2f}% ({pair.hippocampus.old_volume_ml:.2f} -> {pair.hippocampus.new_volume_ml:.2f} mL)")
                print(f"    Whole Brain: {pair.whole_brain.percentage_change:+.2f}% ({pair.whole_brain.old_volume_ml:.1f} -> {pair.whole_brain.new_volume_ml:.1f} mL)")
                print(f"    Ventricles:  {pair.ventricles.percentage_change:+.2f}% ({pair.ventricles.old_volume_ml:.2f} -> {pair.ventricles.new_volume_ml:.2f} mL)")
                print(f"  Directional deterioration signals:")
                print(f"    Hippocampus: {pair.directional_signals.get('hippocampus', 0):.2f}% (atrophy direction)")
                print(f"    Whole Brain: {pair.directional_signals.get('whole_brain', 0):.2f}% (tissue loss direction)")
                print(f"    Ventricles:  {pair.directional_signals.get('ventricles', 0):.2f}% (expansion direction)")
                print(f"  Research Structural Score: {pair.structural_deterioration_percent:.1f}% ({pair.structural_deterioration_level})")
                if pair.review_required:
                    for reason in pair.review_reasons:
                        print(f"    [WARNING] {reason}")

            if analysis.progression.first_to_last and len(analysis.visit_results) > 2:
                f2l = analysis.progression.first_to_last
                print(f"\n--- FIRST-TO-LAST OBSERVED CHANGE: {f2l.from_visit} -> {f2l.to_visit} ---")
                print(f"  Research Structural Score: {f2l.structural_deterioration_percent:.1f}% ({f2l.structural_deterioration_level})")
                print(f"  Hippocampus Net Change:   {f2l.hippocampus.percentage_change:+.2f}% ({f2l.hippocampus.old_volume_ml:.2f} -> {f2l.hippocampus.new_volume_ml:.2f} mL)")
                print(f"  Whole Brain Net Change:   {f2l.whole_brain.percentage_change:+.2f}% ({f2l.whole_brain.old_volume_ml:.1f} -> {f2l.whole_brain.new_volume_ml:.1f} mL)")
                print(f"  Ventricles Net Change:    {f2l.ventricles.percentage_change:+.2f}% ({f2l.ventricles.old_volume_ml:.2f} -> {f2l.ventricles.new_volume_ml:.2f} mL)")

        print("\n[NOTE] Research Structural Change Score is a research metric based on longitudinal MRI changes.")
        print("       It is NOT clinically validated, and is NOT an Alzheimer's disease diagnostic probability.")

    elif args.input:
        input_path = Path(args.input)
        if not input_path.exists():
            print(f"Error: Input file does not exist: {input_path}", file=sys.stderr)
            sys.exit(1)

        print(f"Analyzing Single Input: {input_path}")
        out_dir = Path(args.output) if args.output else OUTPUT_DIR / "single_analysis"
        out_dir.mkdir(parents=True, exist_ok=True)

        visit_info = {
            "visit_id": input_path.stem.split(".")[0],
            "visit_number": 1,
            "mri_path": str(input_path),
            "preview_path": None,
        }
        res = analyze_visit(visit_info, out_dir, device=args.device)
        print(f"\nAnalysis completed successfully. Output at {out_dir}")
        if res.volumes:
            print(f"  Hippocampus: {res.volumes.hippocampus.volume_ml:.2f} mL")
            print(f"  Ventricles:  {res.volumes.ventricles.volume_ml:.2f} mL")
            print(f"  Whole Brain: {res.volumes.whole_brain.volume_ml:.2f} mL")


if __name__ == "__main__":
    main()

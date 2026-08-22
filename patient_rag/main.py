"""
Main Entry Point for 6-Patient RAG Evaluation Pipeline.
"""
import os
import sys

# Ensure current project directory is in python path
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from src.config import AppConfig
from src.pipeline import PatientRAGPipeline


def main():
    config_path = os.path.join(current_dir, "config.yaml")
    config = AppConfig.from_yaml(config_path)

    pipeline = PatientRAGPipeline(config)
    results = pipeline.run()

    summary = results["summary_metrics"]
    meta = results["metadata"]

    print("\n" + "=" * 52)
    print("6-PATIENT RAG EVALUATION")
    print("=" * 52)
    print()
    print(f"Patients: {meta['cohort_size']}")
    print(f"Embedding Model: {meta['embedding_model']}")
    print()
    print(f"Total Chunks: {meta['total_chunks']}")
    print(f"Evaluation Questions: {meta['total_questions']}")
    print(f"Top-K: {meta['top_k']}")
    print()
    print(f"Context Precision: {summary['context_precision']:.4f}")
    print(f"Context Recall:    {summary['context_recall']:.4f}")
    print(f"Faithfulness:      {summary['faithfulness']:.4f}")
    print()
    print("=" * 52)
    print("RAG EVALUATION COMPLETED")
    print("=" * 52)
    print(f"\nFull results saved to: {config.paths.experiment_result_file}")
    print(f"Comprehensive report available at: {config.paths.final_report_file}\n")


if __name__ == "__main__":
    main()

"""Main CLI Entrypoint: Unified RAG Embedding & Evaluation Benchmark."""
import os
import sys
import argparse
from pathlib import Path

# Critical environment variables
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
if not os.environ.get("HF_HOME"):
    os.environ["HF_HOME"] = "D:/hf_cache"
os.environ["TRANSFORMERS_CACHE"] = os.environ["HF_HOME"]

# Ensure UTF-8 console output on Windows
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

# Add project root to sys.path
root_dir = Path(__file__).resolve().parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from src.config.config import AppConfig
from src.pipelines.experiment_runner import ExperimentRunner

def parse_args():
    parser = argparse.ArgumentParser(
        description="Unified RAG Embedding & Evaluation Benchmark Engine"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to YAML configuration file (default: config.yaml)"
    )
    return parser.parse_args()

def main():
    """
    Unified RAG Benchmark Workflow:
    
    1. Load Configuration
    2. For each Pipeline [PDF, Markdown]:
         - Prepare & Chunk Documents
         - For each Embedding Model [MiniLM, E5-Large, BGE-M3]:
             a. Build / Load Vector Store
             b. Retrieve Top-5 Contexts for Evaluated Questions
             c. Generate Grounded Answers using LLM
             d. Evaluate 3 Metrics (Context Precision, Context Recall, Faithfulness)
             e. Save Individual Experiment Results
    3. Run Automatic Multi-Model & Cross-Pipeline Comparisons
    4. Save Comparison Reports (CSV, JSON, Markdown)
    5. Print Clean Benchmark Summary
    """
    args = parse_args()
    config = AppConfig.load(args.config)
    runner = ExperimentRunner(config)
    runner.run_all_experiments()

if __name__ == "__main__":
    main()

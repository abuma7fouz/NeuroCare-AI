"""Dedicated Independent Markdown RAG Pipeline Entrypoint."""
import os
import sys
import argparse
from pathlib import Path

# Ensure project root is in sys.path
_file_dir = Path(__file__).resolve().parent
_project_root = _file_dir.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from src.config.config import AppConfig
from src.pipelines.markdown_pipeline import MarkdownPipeline, run_markdown_pipeline
from src.utils.logger import setup_logger, logger

def parse_args():
    parser = argparse.ArgumentParser(
        description="Independent Markdown RAG Pipeline (Ingestion, Chunking, Embedding, Evaluation)"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to YAML configuration file (default: config.yaml)"
    )
    parser.add_argument(
        "--model",
        choices=["minilm", "multilingual_e5", "bge_m3", "all"],
        default="all",
        help="Embedding model to evaluate (default: all 3 models)"
    )
    return parser.parse_args()

if __name__ == "__main__":
    setup_logger()
    args = parse_args()
    config = AppConfig.load(args.config)
    model_keys = None if args.model == "all" else [args.model]

    logger.info("Starting Independent Markdown Pipeline Execution (python pipelines/markdown_pipeline.py)...")
    run_markdown_pipeline(config=config, model_keys=model_keys)

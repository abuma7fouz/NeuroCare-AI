"""Main CLI Entrypoint for the RAG Embedding & Evaluation System."""
import os
import sys
import argparse
from pathlib import Path

# Critical Windows OpenMP and HuggingFace Cache environment variables
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
if not os.environ.get("HF_HOME"):
    os.environ["HF_HOME"] = "D:/hf_cache"
os.environ["TRANSFORMERS_CACHE"] = os.environ["HF_HOME"]

# Ensure UTF-8 output on Windows consoles
if sys.platform == "win32":
    import codecs
    sys.stdout = codecs.getwriter("utf-8")(sys.stdout.detach())
    sys.stderr = codecs.getwriter("utf-8")(sys.stderr.detach())

# Add root project dir to sys.path
root_dir = Path(__file__).resolve().parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from src.config.config import AppConfig
from src.pipelines.pdf_pipeline import PDFPipeline, run_pdf_pipeline
from src.pipelines.markdown_pipeline import MarkdownPipeline, run_markdown_pipeline
from src.pipelines.experiment_runner import ExperimentRunner
from src.embeddings.models import EmbedderFactory
from src.retrieval.retriever import RAGRetriever
from src.generation.generator import RAGGenerator
from src.utils.logger import setup_logger, logger

def parse_args():
    parser = argparse.ArgumentParser(
        description="RAG Embedding & Evaluation Benchmark Engine"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to YAML configuration file (default: config.yaml)"
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run all 6 experiments (2 independent pipelines x 3 embedding models)"
    )
    parser.add_argument(
        "--pipeline",
        choices=["pdf", "markdown", "all"],
        default="all",
        help="Target pipeline to execute (default: all)"
    )
    parser.add_argument(
        "--model",
        choices=["minilm", "multilingual_e5", "bge_m3", "all"],
        default="all",
        help="Embedding model to evaluate (default: all)"
    )
    parser.add_argument(
        "--query",
        type=str,
        default=None,
        help="Execute single interactive question query against a specified pipeline/model"
    )
    return parser.parse_args()

def main():
    setup_logger()
    args = parse_args()
    config = AppConfig.load(args.config)
    logger.info(f"Loaded configuration from {args.config}")

    # 1. Interactive single query mode
    if args.query:
        pipeline_type = "pdf" if args.pipeline == "all" else args.pipeline
        model_type = "minilm" if args.model == "all" else args.model
        logger.info(f"Executing interactive query against [{pipeline_type}] pipeline with [{model_type}] embedding model...")
        
        embedder = EmbedderFactory.create(model_type, config.embedding_models)
        if pipeline_type == "pdf":
            pdf_pipe = PDFPipeline(config)
            vstore, _ = pdf_pipe.build_index(embedder)
        else:
            md_pipe = MarkdownPipeline(config)
            vstore, _ = md_pipe.build_index(embedder)

        retriever = RAGRetriever(embedder, vstore, top_k=config.top_k)
        generator = RAGGenerator(
            model_name=config.gen_model_name,
            max_new_tokens=config.gen_max_new_tokens,
            device=config.gen_device
        )

        ret_res = retriever.retrieve(args.query)
        gen_res = generator.generate(args.query, ret_res["retrieved_chunks"])

        print("\n" + "=" * 60)
        print(f"QUESTION: {args.query}")
        print("-" * 60)
        print(f"GENERATED ANSWER:\n{gen_res['generated_answer']}")
        print("-" * 60)
        print("RETRIEVED CONTEXTS:")
        for idx, c in enumerate(ret_res["retrieved_chunks"], start=1):
            print(f"[{idx}] (Score: {c['score']:.4f}, Source: {c['source']}, Pages: {c['pages']})")
            print(f"    {c['text'][:200]}...\n")
        print("=" * 60)
        return

    # Determine models to run
    model_keys = None if args.model == "all" else [args.model]

    # 2. PDF-only pipeline execution
    if args.pipeline == "pdf":
        logger.info("Executing ONLY PDF Pipeline Benchmark...")
        run_pdf_pipeline(config=config, model_keys=model_keys)
        return

    # 3. Markdown-only pipeline execution
    if args.pipeline == "markdown":
        logger.info("Executing ONLY Markdown Pipeline Benchmark...")
        run_markdown_pipeline(config=config, model_keys=model_keys)
        return

    # 4. Default: Run both independent pipelines and generate master comparison
    logger.info("Executing Full Benchmark across both Independent Pipelines...")
    runner = ExperimentRunner(config)
    runner.run_all_experiments(model_keys=model_keys)
    logger.info("All experiments and comparisons completed successfully!")

if __name__ == "__main__":
    main()

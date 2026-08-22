"""Independent PDF RAG Pipeline: Ingestion, Chunking, Embedding, Retrieval, Generation, Evaluation & Comparison."""
import os
import sys
import json
import time
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
from tabulate import tabulate

# Add project root to sys.path for direct execution
_file_dir = Path(__file__).resolve().parent
_project_root = _file_dir.parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from src.config.config import AppConfig
from src.data_loader.pdf_loader import PDFLoader
from src.preprocessing.chunker import DocumentChunker, DocumentChunk
from src.embeddings.base import BaseEmbedder
from src.embeddings.models import EmbedderFactory
from src.vectorstore.vector_store import ChromaVectorStore
from src.retrieval.retriever import RAGRetriever
from src.generation.generator import RAGGenerator
from src.evaluation.evaluator import RAGEvaluator
from src.utils.logger import setup_logger, logger
from src.utils.metrics_tracker import MetricsTracker

class PDFPipeline:
    """Independent PDF Pipeline:
    - Loads ONLY the 2 PDF files (Greenberg 2022 ICH + Prabhakaran 2026 AIS).
    - Never touches Markdown files.
    - Preprocesses and chunks them into ONE unified corpus of 515 chunks.
    - Evaluates 3 embedding models (MiniLM, E5-Large, BGE-M3) with persistent Chroma vector stores.
    - Runs Top-5 retrieval and FLAN-T5 generation on 9 PDF evaluation questions.
    - Evaluates Context Precision, Context Recall, and Faithfulness.
    - Saves individual experiment JSONs and compares PDF models.
    """

    def __init__(self, config: Optional[AppConfig] = None):
        self.config = config or AppConfig.load()
        self.loader = PDFLoader(data_dir=str(self.config.pdf_dir))
        self.chunker = DocumentChunker(
            target_chunk_tokens=self.config.chunk_size_tokens,
            overlap_tokens=self.config.chunk_overlap_tokens,
            min_chunk_tokens=self.config.min_chunk_size_tokens
        )
        self.evaluator = RAGEvaluator()
        self.generator: Optional[RAGGenerator] = None

    def prepare_chunks(self) -> List[DocumentChunk]:
        """Loads only the 2 PDF guidelines and chunks them into a single combined corpus."""
        logger.info("==================================================")
        logger.info("PDF PIPELINE: Ingesting & Chunking PDF Guidelines")
        logger.info("==================================================")
        all_chunks: List[DocumentChunk] = []

        for pdf_filename in self.config.pdf_files:
            pdf_path = self.config.pdf_dir / pdf_filename
            logger.info(f"Ingesting PDF: {pdf_filename}")
            loaded_pdf = self.loader.load_pdf(pdf_path)
            doc_chunks = self.chunker.chunk_pdf(loaded_pdf)
            all_chunks.extend(doc_chunks)
            logger.info(f"  -> '{pdf_filename}' produced {len(doc_chunks)} chunks (Total so far: {len(all_chunks)})")

        logger.info(f"PDF Pipeline Chunking Complete. Combined Total Chunks: {len(all_chunks)}")
        return all_chunks

    def build_index(
        self,
        embedder: BaseEmbedder,
        chunks: Optional[List[DocumentChunk]] = None
    ) -> Tuple[ChromaVectorStore, Dict[str, Any]]:
        """Embeds combined PDF chunks and persists them in a model-specific Chroma collection."""
        if chunks is None:
            chunks = self.prepare_chunks()

        model_slug = embedder.display_name.replace(" ", "_")
        logger.info(f"Building PDF Vector Index for Model: '{embedder.display_name}' ({len(chunks)} chunks)...")

        vector_store = ChromaVectorStore(
            base_dir=self.config.vectorstore_base_dir,
            pipeline="pdf",
            model_slug=model_slug
        )

        texts = [c.text for c in chunks]

        start_time = time.perf_counter()
        embeddings = embedder.embed_documents(texts)
        embed_duration_sec = time.perf_counter() - start_time

        insert_start = time.perf_counter()
        vector_store.add_chunks(chunks, embeddings)
        insert_duration_sec = time.perf_counter() - insert_start

        total_storage_bytes = vector_store.get_storage_size_bytes()
        throughput = len(chunks) / embed_duration_sec if embed_duration_sec > 0 else 0.0

        stats = {
            "pipeline": "pdf",
            "model_name": embedder.model_name,
            "display_name": embedder.display_name,
            "embedding_dimension": embedder.dimension,
            "total_chunks": len(chunks),
            "embedding_time_sec": round(embed_duration_sec, 2),
            "indexing_time_sec": round(insert_duration_sec, 2),
            "throughput_chunks_per_sec": round(throughput, 2),
            "vector_db_size_bytes": total_storage_bytes,
            "vector_db_size_formatted": MetricsTracker.format_bytes(total_storage_bytes)
        }

        logger.info(f"PDF Index Built for '{embedder.display_name}'. Stats: {stats}")
        return vector_store, stats

    def load_pdf_questions(self) -> List[Dict[str, Any]]:
        """Loads only PDF-specific evaluation questions from questions.json."""
        path = self.config.eval_dataset_path
        if not path.exists():
            raise FileNotFoundError(f"Evaluation dataset not found at: {path}")
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        pdf_questions = [q for q in data if q.get("pipeline") == "pdf"]
        logger.info(f"Loaded {len(pdf_questions)} PDF evaluation questions.")
        return pdf_questions

    def run_inference_on_questions(
        self,
        retriever: RAGRetriever,
        questions: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Executes Top-5 retrieval and LLM generation for the PDF evaluation questions."""
        if self.generator is None:
            self.generator = RAGGenerator(
                model_name=self.config.gen_model_name,
                max_new_tokens=self.config.gen_max_new_tokens,
                device=self.config.gen_device
            )

        samples = []
        for q_item in questions:
            q_text = q_item["question"]
            ret_res = retriever.retrieve(q_text, top_k=self.config.top_k)
            retrieved_chunks = ret_res["retrieved_chunks"]

            gen_res = self.generator.generate(q_text, retrieved_chunks)

            sample = {
                "id": q_item.get("id"),
                "question": q_text,
                "reference_answer": q_item.get("reference_answer", ""),
                "reference_contexts": q_item.get("reference_contexts", []),
                "source_document": q_item.get("source_document", ""),
                "topic": q_item.get("topic", ""),
                "retrieved_chunks": retrieved_chunks,
                "generated_answer": gen_res["generated_answer"],
                "prompt": gen_res["prompt"],
                "retrieval_latency_ms": ret_res["retrieval_latency_ms"],
                "generation_latency_ms": gen_res["generation_latency_ms"]
            }
            samples.append(sample)
        return samples

    def save_experiment_result(
        self,
        model_display: str,
        summary: Dict[str, Any],
        eval_res: Dict[str, Any],
        eng_stats: Dict[str, Any]
    ) -> Path:
        """Persists individual PDF experiment results in results/pdf/<model>/."""
        model_slug = model_display.replace(" ", "_")
        out_dir = self.config.results_dir / "pdf" / model_slug
        out_dir.mkdir(parents=True, exist_ok=True)

        payload = {
            "summary": summary,
            "engineering_statistics": eng_stats,
            "evaluation": eval_res
        }
        out_file = out_dir / "experiment_result.json"
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        logger.info(f"Saved PDF experiment result to: {out_file}")
        return out_file

    def run_all_models(self, model_keys: Optional[List[str]] = None) -> Dict[str, Any]:
        """Runs the complete PDF pipeline across all 3 embedding models:
        1. sentence-transformers/all-MiniLM-L6-v2
        2. intfloat/multilingual-e5-large
        3. BAAI/bge-m3
        """
        keys_to_run = model_keys or ["minilm", "multilingual_e5", "bge_m3"]
        logger.info("==================================================================")
        logger.info(f"STARTING INDEPENDENT PDF PIPELINE BENCHMARK ({len(keys_to_run)} MODELS)")
        logger.info("==================================================================")

        # 1. Prepare PDF chunks (515 chunks)
        pdf_chunks = self.prepare_chunks()

        # 2. Load PDF questions (9 questions)
        pdf_questions = self.load_pdf_questions()

        summaries = []
        raw_results = {}

        for m_key in keys_to_run:
            m_cfg = self.config.embedding_models.get(m_key)
            if not m_cfg:
                continue

            embedder = EmbedderFactory.create(m_key, self.config.embedding_models)
            model_display = embedder.display_name

            logger.info(f"\n>>> [PDF Pipeline] Running Experiment: Model [{model_display}] <<<")
            vectorstore, eng_stats = self.build_index(embedder, pdf_chunks)
            retriever = RAGRetriever(embedder, vectorstore, top_k=self.config.top_k)

            # Retrieval + Generation
            samples = self.run_inference_on_questions(retriever, pdf_questions)

            # Evaluation (Context Precision, Context Recall, Faithfulness)
            eval_res = self.evaluator.evaluate_experiment(samples)

            summary = {
                "experiment_id": f"pdf_{m_key}",
                "pipeline": "PDF",
                "embedding_model": model_display,
                "model_name": embedder.model_name,
                "embedding_dimension": embedder.dimension,
                "total_chunks": len(pdf_chunks),
                "context_precision": eval_res["summary"]["context_precision"],
                "context_recall": eval_res["summary"]["context_recall"],
                "faithfulness": eval_res["summary"]["faithfulness"],
                "avg_retrieval_latency_ms": round(float(np.mean([s["retrieval_latency_ms"] for s in samples])), 2),
                "avg_generation_latency_ms": round(float(np.mean([s["generation_latency_ms"] for s in samples])), 2),
                "embedding_generation_time_sec": eng_stats["embedding_time_sec"],
                "vector_db_size_formatted": eng_stats["vector_db_size_formatted"],
                "vector_db_size_bytes": eng_stats["vector_db_size_bytes"]
            }

            summaries.append(summary)
            raw_results[f"pdf_{m_key}"] = {
                "summary": summary,
                "engineering_stats": eng_stats,
                "evaluation_details": eval_res
            }

            self.save_experiment_result(model_display, summary, eval_res, eng_stats)

        # Print PDF Model Comparison
        self.display_pdf_comparison(summaries)

        return {
            "pipeline": "PDF",
            "total_chunks": len(pdf_chunks),
            "summaries": summaries,
            "raw_data": raw_results
        }

    def display_pdf_comparison(self, summaries: List[Dict[str, Any]]) -> None:
        """Displays formatted comparison table and best model recommendation for PDF."""
        rows = [
            [
                s["embedding_model"],
                s["embedding_dimension"],
                s["total_chunks"],
                f"{s['context_precision']:.4f}",
                f"{s['context_recall']:.4f}",
                f"{s['faithfulness']:.4f}",
                f"{s['avg_retrieval_latency_ms']:.1f} ms",
                s["vector_db_size_formatted"]
            ]
            for s in summaries
        ]
        headers = ["PDF Embedding Model", "Dim", "Chunks", "Context Precision", "Context Recall", "Faithfulness", "Ret Latency", "DB Size"]

        print("\n" + "=" * 80)
        print("PDF PIPELINE MODEL COMPARISON RESULTS")
        print("=" * 80)
        print(tabulate(rows, headers=headers, tablefmt="fancy_grid"))

        if summaries:
            # Determine best model by core metric scores
            best_model = sorted(
                summaries,
                key=lambda x: (x["context_precision"] + x["context_recall"] + x["faithfulness"]) / 3.0,
                reverse=True
            )[0]
            avg_score = (best_model["context_precision"] + best_model["context_recall"] + best_model["faithfulness"]) / 3.0
            print(f"\n🏆 BEST PDF EMBEDDING MODEL: {best_model['embedding_model']}")
            print(f"   Score Breakdown -> Precision: {best_model['context_precision']:.4f} | Recall: {best_model['context_recall']:.4f} | Faithfulness: {best_model['faithfulness']:.4f} | Avg: {avg_score:.4f}")
        print("=" * 80 + "\n")

def run_pdf_pipeline(config: Optional[AppConfig] = None, model_keys: Optional[List[str]] = None) -> Dict[str, Any]:
    """Simple functional entry point to execute the complete PDF pipeline."""
    pipeline = PDFPipeline(config)
    return pipeline.run_all_models(model_keys=model_keys)

def parse_args():
    import argparse
    parser = argparse.ArgumentParser(
        description="Independent PDF RAG Pipeline (Ingestion, Chunking, Embedding, Evaluation)"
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
    cfg = AppConfig.load(args.config)
    m_keys = None if args.model == "all" else [args.model]
    logger.info("Executing Standalone PDF RAG Pipeline...")
    run_pdf_pipeline(config=cfg, model_keys=m_keys)


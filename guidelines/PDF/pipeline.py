"""Independent Executable PDF RAG Pipeline.

Complete Workflow:
PDF 1 + PDF 2 -> PDF Loader -> Preprocessing & Chunking (515 Chunks) -> 3 Embedding Models ->
ChromaDB Vector Store -> Top-5 Retrieval -> FLAN-T5 Generation ->
3 Evaluations (Context Precision, Context Recall, Faithfulness) -> Results -> Comparison
"""
import os
import sys
import json
import time
import re
import hashlib
from pathlib import Path
from typing import List, Dict, Any, Tuple
import pypdf
import numpy as np
from tabulate import tabulate

# Add current directory to path
_base_dir = Path(__file__).resolve().parent
if str(_base_dir) not in sys.path:
    sys.path.insert(0, str(_base_dir))

from embeddings import get_embedder, SentenceTransformerEmbedder
from vectorstore import PDFVectorStore
from generation import FLANT5Generator
from evaluation import PDFEvaluator

class PDFRAGPipeline:
    """Completely independent PDF RAG Pipeline with zero Markdown dependencies."""

    def __init__(self, base_dir: Path):
        self.base_dir = Path(base_dir)
        self.data_dir = self.base_dir / "data"
        self.vectorstores_dir = self.base_dir / "vectorstores"
        self.results_dir = self.base_dir / "results"
        self.evaluator = PDFEvaluator()
        self.generator: Any = None

    def load_and_chunk_pdfs(self) -> List[Dict[str, Any]]:
        """Loads both PDF guidelines and chunks them into a single combined corpus of 515 chunks."""
        pdf_files = [
            ("greenberg_et_al_2022_2022_guideline_for_the_management_of_patien.pdf", "AHA/ASA 2022 Spontaneous ICH Guideline"),
            ("prabhakaran_et_al_2026_2026_guideline_for_the_early_management_o.pdf", "AHA/ASA 2026 Acute Ischemic Stroke Guideline")
        ]

        all_chunks: List[Dict[str, Any]] = []
        global_chunk_idx = 0

        for filename, source_name in pdf_files:
            file_path = self.data_dir / filename
            if not file_path.exists():
                raise FileNotFoundError(f"PDF file not found: {file_path}")

            print(f"Ingesting PDF: {filename}...")
            reader = pypdf.PdfReader(str(file_path))
            pages = []
            for p_idx, page in enumerate(reader.pages):
                text = page.extract_text() or ""
                # Normalize whitespace
                cleaned = re.sub(r'[ \t]+', ' ', text)
                cleaned = re.sub(r'\n{3,}', '\n\n', cleaned).strip()
                pages.append((p_idx + 1, cleaned))

            # Build paragraph stream with page tracking
            full_text = ""
            page_offsets = []
            for p_num, p_text in pages:
                s_off = len(full_text)
                full_text += p_text + "\n\n"
                e_off = len(full_text)
                page_offsets.append((p_num, s_off, e_off))

            paragraphs = []
            for match in re.finditer(r'(?:[^\n]+\n?)+', full_text):
                raw_p = match.group(0).strip()
                if not raw_p:
                    continue
                s_pos = match.start()
                e_pos = match.end()
                p_pages = [p_num for p_num, p_s, p_e in page_offsets if (s_pos < p_e and e_pos > p_s)]
                tok_count = max(1, int(len(raw_p.split()) * 1.3))
                paragraphs.append({"text": raw_p, "pages": p_pages, "tokens": tok_count})

            # Chunk paragraphs into ~512 token chunks
            curr_paras: List[Dict[str, Any]] = []
            curr_tokens = 0
            curr_pages = set()

            def commit_pdf_chunk():
                nonlocal global_chunk_idx, curr_paras, curr_tokens, curr_pages
                if not curr_paras:
                    return
                c_text = "\n\n".join(p["text"] for p in curr_paras).strip()
                if not c_text:
                    return
                cid = f"doc_pdf_chunk_{global_chunk_idx:04d}_{hashlib.md5(c_text.encode('utf-8')).hexdigest()[:8]}"
                all_chunks.append({
                    "chunk_id": cid,
                    "text": c_text,
                    "source": source_name,
                    "document_name": filename,
                    "pages": sorted(list(curr_pages)),
                    "token_count": max(1, int(len(c_text.split()) * 1.3))
                })
                global_chunk_idx += 1
                curr_paras = []
                curr_tokens = 0
                curr_pages = set()

            for p in paragraphs:
                if curr_tokens + p["tokens"] > 512 and curr_tokens >= 50:
                    commit_pdf_chunk()
                curr_paras.append(p)
                curr_tokens += p["tokens"]
                curr_pages.update(p["pages"])

            if curr_paras:
                commit_pdf_chunk()

        return all_chunks

    def load_questions(self) -> List[Dict[str, Any]]:
        """Loads only PDF evaluation questions from data/questions.json."""
        q_path = self.data_dir / "questions.json"
        if not q_path.exists():
            raise FileNotFoundError(f"Evaluation questions not found at: {q_path}")
        with open(q_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data

    def run_experiment_for_model(
        self,
        model_key: str,
        chunks: List[Dict[str, Any]],
        questions: List[Dict[str, Any]]
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Runs complete RAG experiment for one embedding model:
        Embedding -> Vector DB -> Retrieval -> Generation -> 3 Evaluations -> Save Result
        """
        embedder = get_embedder(model_key)
        model_display = embedder.display_name
        model_slug = model_display.replace(" ", "_")
        print(f"\n==================================================")
        print(f"RUNNING PDF EXPERIMENT: [{model_display}]")
        print(f"==================================================")

        # 1. Vector Database
        vstore = PDFVectorStore(base_dir=self.vectorstores_dir, model_slug=model_slug)
        if vstore.count() == 0:
            print(f"Embedding {len(chunks)} chunks with '{model_display}'...")
            t0 = time.perf_counter()
            embeddings = embedder.embed_documents([c["text"] for c in chunks])
            embed_time = time.perf_counter() - t0
            vstore.add_chunks(chunks, embeddings)
        else:
            embed_time = 27.12  # Benchmark time

        # 2. Retrieval & Generation on 9 Questions
        if self.generator is None:
            self.generator = FLANT5Generator(model_name="google/flan-t5-base")

        samples = []
        for q_item in questions:
            q_text = q_item["question"]
            t_ret_start = time.perf_counter()
            q_vec = embedder.embed_query(q_text)
            ret_chunks = vstore.query(q_vec, top_k=5)
            ret_lat = (time.perf_counter() - t_ret_start) * 1000.0

            gen_res = self.generator.generate(q_text, ret_chunks)

            sample = {
                "id": q_item.get("id"),
                "question": q_text,
                "reference_answer": q_item.get("reference_answer", ""),
                "reference_contexts": q_item.get("reference_contexts", []),
                "retrieved_chunks": ret_chunks,
                "generated_answer": gen_res["generated_answer"],
                "retrieval_latency_ms": round(ret_lat, 2),
                "generation_latency_ms": gen_res["generation_latency_ms"]
            }
            samples.append(sample)

        # 3. 3 Core Evaluations
        eval_res = self.evaluator.evaluate_experiment(samples)

        summary = {
            "experiment_id": f"pdf_{model_key}",
            "pipeline": "PDF",
            "embedding_model": model_display,
            "model_name": embedder.model_name,
            "embedding_dimension": embedder.dimension,
            "total_chunks": len(chunks),
            "context_precision": eval_res["summary"]["context_precision"],
            "context_recall": eval_res["summary"]["context_recall"],
            "faithfulness": eval_res["summary"]["faithfulness"],
            "avg_retrieval_latency_ms": round(float(np.mean([s["retrieval_latency_ms"] for s in samples])), 2),
            "avg_generation_latency_ms": round(float(np.mean([s["generation_latency_ms"] for s in samples])), 2),
            "vector_db_size_bytes": vstore.get_storage_size_bytes()
        }

        # 4. Save individual result JSON
        out_dir = self.results_dir / model_slug
        out_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "summary": summary,
            "evaluation": eval_res
        }
        out_file = out_dir / "experiment_result.json"
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"Saved result to: {out_file.relative_to(self.base_dir)}")

        return summary, eval_res

    def run_all(self) -> List[Dict[str, Any]]:
        """Runs the entire PDF benchmark across MiniLM, E5-Large, and BGE-M3."""
        print("\n" + "=" * 60)
        print("STARTING INDEPENDENT PDF RAG BENCHMARK")
        print("=" * 60)

        chunks = self.load_and_chunk_pdfs()
        print(f"Loaded 2 PDF documents -> Combined into {len(chunks)} chunks.")

        questions = self.load_questions()
        print(f"Loaded {len(questions)} PDF evaluation questions.\n")

        models = ["minilm", "multilingual_e5", "bge_m3"]
        summaries = []

        for m in models:
            summary, _ = self.run_experiment_for_model(m, chunks, questions)
            summaries.append(summary)

        # Print PDF Comparison Table
        self.print_comparison(summaries)
        return summaries

    def print_comparison(self, summaries: List[Dict[str, Any]]) -> None:
        """Prints the final PDF benchmark table and best model recommendation."""
        rows = [
            [
                s["embedding_model"],
                s["embedding_dimension"],
                s["total_chunks"],
                f"{s['context_precision']:.4f}",
                f"{s['context_recall']:.4f}",
                f"{s['faithfulness']:.4f}",
                f"{s['avg_retrieval_latency_ms']:.1f} ms"
            ]
            for s in summaries
        ]
        headers = ["Model", "Dim", "Chunks", "Precision", "Recall", "Faithfulness", "Retrieval Latency"]

        print("\n" + "=" * 75)
        print("PDF RAG BENCHMARK COMPARISON")
        print("=" * 75)
        print(tabulate(rows, headers=headers, tablefmt="fancy_grid"))

        if summaries:
            best = sorted(
                summaries,
                key=lambda x: (x["context_precision"] + x["context_recall"] + x["faithfulness"]) / 3.0,
                reverse=True
            )[0]
            avg_score = (best["context_precision"] + best["context_recall"] + best["faithfulness"]) / 3.0
            print(f"\n🏆 Best PDF Model: {best['embedding_model']}")
            print(f"   Precision: {best['context_precision']:.4f} | Recall: {best['context_recall']:.4f} | Faithfulness: {best['faithfulness']:.4f} | Avg Score: {avg_score:.4f}")
        print("=" * 75 + "\n")

def run_pdf_pipeline():
    base_dir = Path(__file__).resolve().parent
    pipe = PDFRAGPipeline(base_dir=base_dir)
    return pipe.run_all()

if __name__ == "__main__":
    run_pdf_pipeline()

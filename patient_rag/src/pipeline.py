"""
End-to-End Pipeline Orchestrator for 6-Patient RAG.
Runs dataset inspection, selective ingestion, chunking, indexing, retrieval, generation, evaluation, and reporting.
"""
import os
import json
import time
from datetime import datetime
from typing import Dict, Any, List
from tabulate import tabulate

from src.config import AppConfig
from src.loader import PatientDatasetLoader
from src.chunker import PatientChunker, PatientChunk
from src.embeddings import PatientEmbeddings
from src.vectorstore import PatientVectorStore
from src.retriever import PatientRetriever
from src.generator import PatientRAGGenerator
from src.evaluation import PatientRAGEvaluator


class PatientRAGPipeline:
    """Orchestrates the entire single-embedding RAG pipeline for the 6-patient dataset."""

    def __init__(self, config: AppConfig):
        self.config = config
        self._setup_directories()

    def _setup_directories(self) -> None:
        """Creates necessary project directories."""
        os.makedirs(self.config.paths.processed_dir, exist_ok=True)
        os.makedirs(self.config.paths.results_dir, exist_ok=True)
        os.makedirs(self.config.paths.reports_dir, exist_ok=True)
        os.makedirs(self.config.vectorstore.persist_directory, exist_ok=True)

    def run(self) -> Dict[str, Any]:
        """Executes the full RAG pipeline."""
        start_time = time.time()
        print("\n" + "=" * 60)
        print("STARTING 6-PATIENT RAG PIPELINE")
        print("=" * 60)

        # 1. Dataset Inspection & Ingestion
        print("\n[1/6] Inspecting and Selectively Ingesting PATIENT_HISTORY...")
        loader = PatientDatasetLoader(
            raw_data_dir=self.config.dataset.raw_data_dir,
            manifest_path=self.config.dataset.cohort_manifest
        )
        audit_info = loader.inspect_dataset()
        print(f"      Total Patients Discovered: {audit_info['total_patients_found']} ({', '.join(audit_info['patients'])})")
        print("      Skipping duplicates: 'medical_documents/', binary: 'previous_imaging/', artifacts: 'case_metadata.json'")

        raw_docs = loader.load_all_patients()
        print(f"      Loaded {len(raw_docs)} clinical documents across 6 patients.")

        # 2. Clinical Section-Aware Chunking
        print("\n[2/6] Chunking Clinical Documents with Provenance Tracking...")
        chunker = PatientChunker(
            max_chunk_size=self.config.chunking.max_chunk_size,
            chunk_overlap=self.config.chunking.chunk_overlap,
            include_header=self.config.chunking.include_patient_header
        )
        chunks: List[PatientChunk] = chunker.process_all_documents(raw_docs)
        print(f"      Created {len(chunks)} clinical chunks with full patient provenance.")

        # Save processed chunks
        with open(self.config.paths.processed_chunks_file, "w", encoding="utf-8") as f:
            json.dump([c.to_dict() for c in chunks], f, indent=2)
        print(f"      Saved processed chunks to: {self.config.paths.processed_chunks_file}")

        # 3. Vector Database Indexing (ONE Selected Embedding Model)
        print(f"\n[3/6] Initializing Selected Embedding Model: {self.config.embedding.model_name}...")
        embeddings_engine = PatientEmbeddings(
            model_name=self.config.embedding.model_name,
            device=self.config.embedding.device,
            normalize=self.config.embedding.normalize_embeddings,
            batch_size=self.config.embedding.batch_size
        )

        print(f"      Building Persistent ChromaDB Vector Store at: {self.config.vectorstore.persist_directory}...")
        vectorstore = PatientVectorStore(
            persist_dir=self.config.vectorstore.persist_directory,
            collection_name=self.config.vectorstore.collection_name,
            distance_metric=self.config.vectorstore.distance_metric
        )
        vectorstore.reset_collection()
        indexed_count = vectorstore.add_chunks(chunks, embeddings_engine)
        print(f"      Indexed {indexed_count} chunks into ChromaDB.")

        # 4. Retriever & Generator Initialization
        print("\n[4/6] Initializing Retriever & FLAN-T5 Generator...")
        retriever = PatientRetriever(
            vectorstore=vectorstore,
            embeddings_engine=embeddings_engine,
            default_top_k=self.config.retrieval.top_k
        )
        generator = PatientRAGGenerator(
            model_name=self.config.generator.model_name,
            max_new_tokens=self.config.generator.max_new_tokens,
            temperature=self.config.generator.temperature,
            do_sample=self.config.generator.do_sample,
            device=self.config.generator.device
        )

        # 5. Load Evaluation Questions & Run RAG Inference
        print(f"\n[5/6] Running RAG Inference on Evaluation Dataset: {self.config.evaluation.dataset_path}...")
        with open(self.config.evaluation.dataset_path, "r", encoding="utf-8") as f:
            eval_questions = json.load(f)

        experiment_samples = []
        for q_idx, q_item in enumerate(eval_questions, start=1):
            q_text = q_item["question"]
            pid = q_item.get("patient_id")
            
            # Retrieval (with patient-level provenance routing)
            retrieval_res = retriever.retrieve(q_text, top_k=self.config.retrieval.top_k, patient_id=pid)
            retrieved_chunks = retrieval_res["retrieved_chunks"]

            # Generation
            gen_res = generator.generate(q_text, retrieved_chunks)

            sample_record = {
                "id": q_item.get("id", f"Q_{q_idx:02d}"),
                "patient_id": pid,
                "patient_name": q_item.get("patient_name"),
                "question": q_text,
                "reference_answer": q_item.get("reference_answer", ""),
                "reference_contexts": q_item.get("reference_contexts", []),
                "retrieved_chunks": retrieved_chunks,
                "generated_answer": gen_res["generated_answer"],
                "retrieval_latency_ms": retrieval_res["retrieval_latency_ms"],
                "generation_latency_ms": gen_res["generation_latency_ms"]
            }
            experiment_samples.append(sample_record)

        # 6. Evaluation & Reporting
        print("\n[6/6] Computing Context Precision, Context Recall, and Faithfulness...")
        evaluator = PatientRAGEvaluator(
            relevance_th=self.config.evaluation.relevance_threshold,
            coverage_th=self.config.evaluation.coverage_threshold,
            faith_th=self.config.evaluation.faithfulness_threshold
        )
        eval_results = evaluator.evaluate_experiment(experiment_samples)

        total_duration = round(time.time() - start_time, 2)

        # Save experiment results
        final_payload = {
            "metadata": {
                "timestamp": datetime.now().isoformat(),
                "cohort_size": len(audit_info["patients"]),
                "embedding_model": self.config.embedding.model_name,
                "embedding_dim": self.config.embedding.dimension,
                "generator_model": self.config.generator.model_name,
                "top_k": self.config.retrieval.top_k,
                "total_chunks": len(chunks),
                "total_questions": len(eval_questions),
                "total_duration_sec": total_duration
            },
            "summary_metrics": eval_results["summary"],
            "per_sample_results": eval_results["per_sample_results"]
        }

        with open(self.config.paths.experiment_result_file, "w", encoding="utf-8") as f:
            json.dump(final_payload, f, indent=2)
        print(f"      Saved experiment results to: {self.config.paths.experiment_result_file}")

        # Generate markdown report
        self._write_markdown_report(final_payload, chunks, audit_info)
        print(f"      Generated comprehensive report at: {self.config.paths.final_report_file}")

        return final_payload

    def _write_markdown_report(self, payload: Dict[str, Any], chunks: List[PatientChunk], audit_info: Dict[str, Any]) -> None:
        """Generates a comprehensive markdown report of the patient RAG evaluation."""
        summary = payload["summary_metrics"]
        meta = payload["metadata"]

        table_data = []
        for s in payload["per_sample_results"]:
            table_data.append([
                s["id"],
                s["patient_id"],
                s["question"][:50] + ("..." if len(s["question"]) > 50 else ""),
                f"{s['metrics']['context_precision']:.4f}",
                f"{s['metrics']['context_recall']:.4f}",
                f"{s['metrics']['faithfulness']:.4f}",
                f"{s['retrieval_latency_ms']:.1f}ms",
                f"{s['generation_latency_ms']:.1f}ms"
            ])

        per_sample_table = tabulate(
            table_data,
            headers=["ID", "Patient", "Question", "Precision@K", "Recall", "Faithfulness", "Ret Lat", "Gen Lat"],
            tablefmt="github"
        )

        patient_chunk_breakdown = {}
        for c in chunks:
            patient_chunk_breakdown[c.patient_id] = patient_chunk_breakdown.get(c.patient_id, 0) + 1

        chunk_table_data = [[pid, count] for pid, count in sorted(patient_chunk_breakdown.items())]
        chunk_table = tabulate(chunk_table_data, headers=["Patient ID", "Indexed Chunks"], tablefmt="github")

        report_md = f"""# 6-Patient RAG Evaluation Report

**Generated:** {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}  
**Cohort:** 6 Synthetic Patients (`P001` - `P006`)  
**Project:** Independent `patient_rag` Architecture

---

## Executive Summary

| Parameter | Value |
|:---|:---|
| **Selected Embedding Model** | `{meta['embedding_model']}` (384-d dense) |
| **Vector Store** | ChromaDB Persistent Index (`{self.config.vectorstore.persist_directory}`) |
| **Generator Model** | `{meta['generator_model']}` |
| **Retrieval Top-K** | `{meta['top_k']}` |
| **Total Indexed Chunks** | `{meta['total_chunks']}` |
| **Evaluation Questions** | `{meta['total_questions']}` |
| **Mean Context Precision** | **`{summary['context_precision']:.4f}`** |
| **Mean Context Recall** | **`{summary['context_recall']:.4f}`** |
| **Mean Faithfulness** | **`{summary['faithfulness']:.4f}`** |

---

## 1. Dataset Inspection & Ingestion Architecture

### Ingested Clinical Records:
- `medical_history.txt`: Complete patient medical records including Chief Complaint, HPI, PMH, Medications, Allergies, Family/Social History, and Functional Status.
- `clinical_timeline.txt`: Dated chronological disease trajectory and acute presentation events.
- `medication_history.txt`: Active medications and discontinued/titrated history.
- `previous_alzheimer_assessment.txt`: Detailed MMSE domain scores, clock drawing tests, and caregiver reports.
- `previous_stroke_history.txt` / `previous_neurological_events.txt`: Cerebrovascular event summaries and risk factors.
- `patient_profile.json`: Structured demographic and clinical profile.

### Excluded Non-Clinical / Duplicate Files:
- `medical_documents/` folder: **Excluded** (exact duplicate copies of root text files; exclusion prevents retrieval pollution).
- `previous_imaging/` folder: **Excluded** (binary NIfTI image data).
- `case_metadata.json`: **Excluded** (technical ML pipeline file paths and flags).

---

## 2. Chunking & Patient Provenance

Every chunk preserves complete clinical provenance:
- `patient_id`
- `patient_name`
- `source_file`
- `source_type`
- `section`
- `chunk_id`

### Chunk Distribution Across Cohort:
{chunk_table}

---

## 3. Embedding Model Selection Rationale

- **Model**: `sentence-transformers/all-MiniLM-L6-v2`
- **Architecture**: 384-dimensional dense transformer embedding model with cosine similarity.
- **Rationale**:
  1. **Optimal for Clinical Records**: Dense representations accurately match structured medical concepts, medications, and event timestamps.
  2. **Efficiency**: Instantaneous vector calculations with minimal CPU/GPU overhead.
  3. **Standard Alignment**: Matches proven semantic retrieval patterns without requiring multi-model benchmarking bloat.

---

## 4. Evaluation Results Per Question

{per_sample_table}

---

## 5. Detailed Q&A and Grounding Samples

"""
        for s in payload["per_sample_results"]:
            report_md += f"""### [{s['id']}] Patient {s['patient_id']} - {s['patient_name']}
- **Question:** {s['question']}
- **Reference Answer:** {s['reference_answer']}
- **Generated Answer:** {s['generated_answer']}
- **Metrics:** Precision@K = `{s['metrics']['context_precision']:.4f}` | Recall = `{s['metrics']['context_recall']:.4f}` | Faithfulness = `{s['metrics']['faithfulness']:.4f}`
- **Retrieved Chunk IDs:** {', '.join(s['retrieved_chunk_ids'])}

"""

        with open(self.config.paths.final_report_file, "w", encoding="utf-8") as f:
            f.write(report_md)

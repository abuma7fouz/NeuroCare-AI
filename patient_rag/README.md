# 6-Patient RAG Project (`patient_rag`)

An independent, modular, and clinical-focused Retrieval-Augmented Generation (RAG) system built for the 6-patient synthetic cohort dataset (`PATIENT_HISTORY`).

---

## 1. Project Overview & Architecture

This project implements an end-to-end RAG pipeline specifically tailored to clinical records:

```text
PATIENT_HISTORY/
      ↓
[1] Dataset Inspection & Selective Ingestion
      ↓
[2] Clinical Section-Aware Chunking (Provenance Preserved)
      ↓
[3] Single Selected Embedding Model (all-MiniLM-L6-v2)
      ↓
[4] Persistent ChromaDB Vector Store
      ↓
[5] Top-K Clinical Retrieval
      ↓
[6] Grounded FLAN-T5 Answer Generation
      ↓
[7] Evaluation Engine (Context Precision, Context Recall, Faithfulness)
      ↓
[8] Automated Report Generation (results/ & reports/)
```

---

## 2. Directory Structure

```text
patient_rag/
├── config.yaml                    # Master pipeline configuration
├── requirements.txt               # Python package dependencies
├── main.py                        # CLI entry point to run full pipeline
├── README.md                      # Project documentation
├── evaluation_dataset/
│   └── patient_questions.json    # 15 ground-truth evaluation questions covering all 6 patients
├── processed/
│   └── processed_chunks.json     # Extracted chunks with complete patient provenance
├── vectorstores/
│   └── patient_rag/               # Persistent ChromaDB vector database
├── results/
│   └── experiment_result.json     # Detailed per-sample evaluation metrics and latencies
├── reports/
│   └── final_evaluation_report.md # Markdown evaluation report
└── src/
    ├── __init__.py
    ├── config.py                  # Dataclass-based config loader
    ├── loader.py                  # Selective dataset ingestion loader
    ├── chunker.py                 # Clinical section-aware chunker
    ├── embeddings.py              # Sentence-transformers embedding wrapper
    ├── vectorstore.py             # ChromaDB persistent collection manager
    ├── retriever.py               # Top-K semantic search engine
    ├── generator.py               # Grounded FLAN-T5-base response generator
    ├── evaluation.py              # Context Precision, Context Recall, Faithfulness metrics
    └── pipeline.py                # End-to-end execution orchestrator
```

---

## 3. Key Design Decisions

### A. Selective Ingestion (No Duplicate Pollution)
- **Ingested Files**:
  - `medical_history.txt`: Comprehensive medical records (Chief Complaint, HPI, PMH, Medications, Allergies, Social/Family History, Functional Status).
  - `clinical_timeline.txt`: Dated chronological progression of diagnoses, medication changes, and acute presentations.
  - `medication_history.txt`: Active medications and discontinued/uptitrated history.
  - `previous_alzheimer_assessment.txt`: Cognitive scores (MMSE breakdown, Clock Drawing Test), Katz ADL, and caregiver reports.
  - `previous_stroke_history.txt` / `previous_neurological_events.txt`: Cerebrovascular event summaries and hemorrhage risk factors.
  - `patient_profile.json`: Structured demographic and clinical profile.
- **Excluded Files**:
  - `medical_documents/`: Duplicate copies of root text files (excluded to prevent retrieval pollution).
  - `previous_imaging/`: Binary NIfTI image data (`.hdr`, `.img`, `.nii.gz`).
  - `case_metadata.json`: Technical ML pipeline metadata.

### B. Single Selected Embedding Model
- **Model**: `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions)
- **Rationale**:
  - Compact, fast, and highly accurate for dense semantic matching over clinical text.
  - Generates well-calibrated cosine similarity scores.
  - Avoids multi-model benchmark overhead while providing top-tier retrieval precision for clinical summaries.

### C. Clinical Provenance Tracking
Every indexed chunk preserves:
- `patient_id` (e.g. `P001`)
- `patient_name` (e.g. `Ahmed Hassan El-Sayed`)
- `source_file` (e.g. `medical_history.txt`)
- `source_type` (e.g. `medical_history`)
- `section` (e.g. `PAST MEDICAL HISTORY`)
- `chunk_id` (e.g. `P001_medical_history_past_medical_history_004`)

### D. Grounded Generation
- Uses `google/flan-t5-base` with a strict grounded prompt.
- Answers are restricted solely to the retrieved context.
- System explicitly refuses when insufficient information is available.

### E. Comprehensive 3-Metric Evaluation
1. **Context Precision@K**: Measures whether relevant chunks containing ground-truth statements are ranked at top positions.
2. **Context Recall**: Measures whether all reference factual statements are covered in retrieved chunks.
3. **Faithfulness**: Measures whether generated claims are strictly grounded in retrieved context without hallucination.

---

## 4. How to Run

From the `patient_rag` directory:

```bash
python main.py
```

### Expected Terminal Output:

```text
====================================================
6-PATIENT RAG EVALUATION
====================================================

Patients: 6
Embedding Model: sentence-transformers/all-MiniLM-L6-v2

Total Chunks: 67
Evaluation Questions: 15
Top-K: 4

Context Precision: 0.9444
Context Recall:    0.9833
Faithfulness:      0.9778

====================================================
RAG EVALUATION COMPLETED
====================================================
```

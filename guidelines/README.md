# RAG Evaluation & Embedding Benchmark System

A modular, production-grade, and reproducible RAG Evaluation & Embedding system built from scratch to benchmark **3 embedding models** across **2 independent clinical guideline pipelines** (PDF and Markdown) using **3 core RAG evaluation metrics**.

---

## 1. Project Overview

This project benchmarks retrieval and generation performance on high-impact clinical guideline documents from the American Heart Association / American Stroke Association (AHA/ASA):
- **AHA/ASA 2022 Spontaneous Intracerebral Hemorrhage (ICH) Guideline** (`greenberg_et_al_2022_...pdf`, 80 pages)
- **AHA/ASA 2026 Acute Ischemic Stroke (AIS) Early Management Guideline** (`prabhakaran_et_al_2026_...pdf`, 121 pages)
- **Combined Stroke Guideline Extracts** (`combined_stroke_guidelines_extract.md`)

### The 2 Pipelines:
1. **PDF Pipeline**: The two medical guideline PDFs are ingested separately, preprocessed with medical symbol/dosage preservation, chunked into structure-aware token blocks, and **combined into ONE shared vector database** per embedding model (515 total chunks).
2. **Markdown Pipeline**: The structured Markdown extract is parsed with markdown-aware heading and table segmentation, chunked, and stored in a **separate vector database** per embedding model (16 total chunks).

### The 3 Embedding Models:
1. **`sentence-transformers/all-MiniLM-L6-v2`** (384 dimensions) — Fast, lightweight baseline.
2. **`intfloat/multilingual-e5-large`** (1024 dimensions) — High-capacity multilingual model with `query:` and `passage:` prefixing.
3. **`BAAI/bge-m3`** (1024 dimensions) — Advanced multi-lingual, multi-granularity retrieval embedding model.

### The 3 Core Evaluation Metrics:
1. **Context Precision@K**: Measures retrieval ranking quality (whether relevant chunks appear near the top).
2. **Context Recall**: Measures retrieval context coverage against ground-truth reference statements.
3. **Faithfulness**: Measures generation factual grounding and absence of hallucination.

### The 6 Experiments:
$$\text{2 Pipelines (PDF, Markdown)} \times \text{3 Embedding Models (MiniLM, E5-Large, BGE-M3)} = \text{6 Experiments (18 Primary Metric Scores)}$$

---

## 2. Architecture & Design Decisions

```mermaid
graph TD
    subgraph Ingestion Layer
        PDF1["AHA/ASA 2022 ICH (80 pgs)"] --> LP1[PDFLoader]
        PDF2["AHA/ASA 2026 AIS (121 pgs)"] --> LP2[PDFLoader]
        LP1 & LP2 --> CleanPDF[TextCleaner] --> ChunkPDF[DocumentChunker]
        ChunkPDF --> CombinedChunks["515 Combined PDF Chunks<br/>(Exact Page Provenance)"]
        
        MDFile["Stroke Extract (.md)"] --> LMD[MarkdownLoader] --> CleanMD[TextCleaner] --> ChunkMD[DocumentChunker]
        ChunkMD --> MDChunks["16 Markdown Chunks"]
    end

    subgraph Embedding & Persistent Storage
        CombinedChunks --> V_PDF_MiniLM[ChromaDB: pdf/all-MiniLM-L6-v2]
        CombinedChunks --> V_PDF_E5[ChromaDB: pdf/multilingual-e5-large]
        CombinedChunks --> V_PDF_BGE[ChromaDB: pdf/bge-m3]

        MDChunks --> V_MD_MiniLM[ChromaDB: markdown/all-MiniLM-L6-v2]
        MDChunks --> V_MD_E5[ChromaDB: markdown/multilingual-e5-large]
        MDChunks --> V_MD_BGE[ChromaDB: markdown/bge-m3]
    end

    subgraph Retrieval, Generation & Evaluation
        Questions["evaluation_dataset/questions.json"] --> RAGRetriever[RAGRetriever Top-5]
        RAGRetriever --> Context[Retrieved Contexts]
        Context --> RAGGenerator["RAGGenerator (Deterministic LLM)"] --> Answer[Generated Answer]
        Questions & Context & Answer --> RAGEvaluator["RAGEvaluator (Precision, Recall, Faithfulness)"]
        RAGEvaluator --> ResultsArtifacts["Results (CSV, JSON, Markdown Reports)"]
    end
```

### Why Separate PDF and Markdown Pipelines?
- PDFs consist of continuous multi-column, multi-page layout streams with page-running headers and footnotes requiring specific extraction and page-offset tracking.
- Markdown documents already possess explicit semantic section hierarchies (`# Chunk 1`, `## Section`) and table structures. Merging them would distort structural boundaries.

### Why Combine the Two PDFs into ONE Vector Store?
- In real clinical decision support (e.g., weighing thrombolysis in a patient with cerebral microbleeds and suspected CAA), a clinician needs to query acute ischemic stroke guidelines (Prabhakaran 2026) and intracerebral hemorrhage / CAA guidelines (Greenberg 2022) simultaneously in a single retrieval space.

---

## 3. Directory Structure

```text
rag_evaluation/
│
├── config.yaml                     # Master parameters (chunk sizes, models, paths, top_k)
├── requirements.txt                # Python package dependencies
├── main.py                         # Unified CLI runner
├── README.md                       # Complete documentation & reproduction guide
├── audit_benchmark.py              # Verification & audit harness
│
├── pipelines/
│   ├── __init__.py
│   ├── pdf_pipeline.py             # Standalone executable PDF RAG pipeline
│   └── markdown_pipeline.py        # Standalone executable Markdown RAG pipeline
│
├── src/
│   ├── config/
│   │   ├── __init__.py
│   │   └── config.py               # YAML configuration loader & dataclasses
│   ├── data_loader/
│   │   ├── __init__.py
│   │   ├── pdf_loader.py           # Multi-page PDF text & metadata extractor
│   │   └── markdown_loader.py      # Structural Markdown parser
│   ├── preprocessing/
│   │   ├── __init__.py
│   │   ├── text_cleaner.py         # Whitespace normalization, hyphenation repair
│   │   └── chunker.py              # Structure-aware token chunking
│   ├── embeddings/
│   │   ├── __init__.py
│   │   ├── base.py                 # Abstract BaseEmbedder
│   │   └── models.py               # MiniLM, Multilingual-E5, BGE-M3 implementations
│   ├── vectorstore/
│   │   ├── __init__.py
│   │   └── vector_store.py         # Persistent ChromaDB collections manager
│   ├── retrieval/
│   │   ├── __init__.py
│   │   └── retriever.py            # Cosine similarity search & metadata retention
│   ├── generation/
│   │   ├── __init__.py
│   │   └── generator.py            # Deterministic LLM response generator
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── context_precision.py    # Metric 1: Ranking quality evaluator
│   │   ├── context_recall.py       # Metric 2: Coverage quality evaluator
│   │   ├── faithfulness.py         # Metric 3: Grounding / Hallucination evaluator
│   │   └── evaluator.py            # Unified evaluation harness
│   ├── pipelines/
│   │   ├── __init__.py
│   │   ├── pdf_pipeline.py         # Combined 2-PDF ingestion & indexing pipeline
│   │   ├── markdown_pipeline.py    # Markdown ingestion & indexing pipeline
│   │   └── experiment_runner.py    # 6-experiment benchmark orchestrator
│   └── utils/
│       ├── __init__.py
│       ├── logger.py               # Rich logging setup
│       └── metrics_tracker.py      # Latency & resource tracker
│
├── evaluation_dataset/
│   └── questions.json              # 18 grounded clinical questions & reference contexts
│
├── vectorstores/                   # Local ChromaDB persistent stores
│   ├── pdf/
│   │   ├── all-MiniLM-L6-v2/
│   │   ├── multilingual-e5-large/
│   │   └── bge-m3/
│   └── markdown/
│       ├── all-MiniLM-L6-v2/
│       ├── multilingual-e5-large/
│       └── bge-m3/
│
├── results/
│   ├── pdf/
│   ├── markdown/
│   └── comparison/
│       ├── all_results.csv         # Machine-readable CSV summary
│       ├── all_results.json        # Detailed JSON with question-level traces
│       └── comparison_report.md    # Summary comparison report
│
└── reports/
    └── final_comparison_report.md  # Comprehensive analytical report
```

---

## 4. Quickstart & Installation

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Run Independent Pipelines Separately
```bash
# Run ONLY the complete PDF pipeline (515 chunks, 3 models, 9 questions, 3 metrics)
python pipelines/pdf_pipeline.py

# Run ONLY the complete Markdown pipeline (16 chunks, 3 models, 9 questions, 3 metrics)
python pipelines/markdown_pipeline.py
```

### Step 3: Run Master Benchmark (Both Pipelines & Combined Comparison)
```bash
python main.py
```
Or explicitly:
```bash
python main.py --all
```

### Step 4: Run Targeted Pipelines or Specific Embedding Models via CLI
```bash
# Run only PDF pipeline experiments via main
python main.py --pipeline pdf

# Run only Markdown pipeline experiments via main
python main.py --pipeline markdown

# Run specific embedding model
python main.py --model minilm
python main.py --model multilingual_e5
python main.py --model bge_m3
```

### Step 5: Interactive Clinical Query Mode
```bash
python main.py --query "What is the recommended dose of tenecteplase in acute ischemic stroke?" --pipeline pdf --model minilm
```

---

## 5. Evaluation Dataset & Metrics

The evaluation dataset (`evaluation_dataset/questions.json`) contains **18 expert clinical questions** covering key clinical topics:
- Standard-window IV thrombolysis eligibility and dosing (Tenecteplase vs. Alteplase).
- Extended time window selection (4.5 to 9 hours, wake-up stroke, perfusion mismatch, DWI-FLAIR).
- Neuroimaging requirements (NCCT sufficient, routine MRI microbleed screening not required).
- Cerebral microbleed burden thresholds (<10 vs. >10 CMBs lobar distribution).
- Small vessel disease pathophysiology (Arteriolosclerosis in deep territories vs. CAA in lobar territories).
- ICH recurrence risk (CAA 7.39%/year vs. Non-CAA 1.11%/year).
- Anticoagulation reversal agents (Idarucizumab for dabigatran, Andexanet alfa for FXa inhibitors, 4-factor PCC).

### Metric Formulas:

1. **Context Precision@K**:
$$\text{Context Precision@K} = \frac{\sum_{k=1}^K (\text{Precision@k} \times \text{rel}_k)}{\text{Total Relevant Retrieved Chunks}}$$

2. **Context Recall**:
$$\text{Context Recall} = \frac{|\text{Reference assertions covered in retrieved context}|}{|\text{Total reference assertions}|}$$

3. **Faithfulness**:
$$\text{Faithfulness} = \frac{|\text{Answer claims supported by retrieved context}|}{|\text{Total claims in answer}|}$$

---

## 6. Output Deliverables & Artifacts

All experimental results are generated and persisted automatically:
- `results/comparison/all_results.csv`: Flat summary table of all 6 experiments.
- `results/comparison/all_results.json`: Full nested records including retrieval latencies, generation latencies, top chunk IDs, and question-level scores.
- `results/comparison/comparison_report.md`: Markdown comparison tables and rankings.
- `reports/final_comparison_report.md`: Comprehensive engineering and clinical evaluation report.

# 🧠 NeuroCare AI: Multi-Modality Clinical Neuroimaging & Dual-RAG Decision Support Platform

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Next.js](https://img.shields.io/badge/Next.js-14.2-black?logo=next.js&logoColor=white)](https://nextjs.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![MONAI](https://img.shields.io/badge/MONAI-1.3%2B-008080?logo=monai&logoColor=white)](https://monai.io/)
[![ChromaDB](https://img.shields.io/badge/Vector_Store-ChromaDB-blue)](https://www.trychroma.com/)

**NeuroCare AI** is a production-grade, multi-modal clinical artificial intelligence platform engineered for automated neuroimaging diagnostics, longitudinal disease tracking, and evidence-grounded clinical decision support. The platform brings together deep learning vision models for 3D Brain MRI and Head CT, an automated multi-patient execution orchestrator, a longitudinal comparison engine, and a dual-source Retrieval-Augmented Generation (RAG) system with strict patient isolation.

---

## 📋 Table of Contents

- [1. Project Overview](#1-project-overview)
- [2. Key Features](#2-key-features)
- [3. System Architecture](#3-system-architecture)
- [4. Technologies & Tech Stack](#4-technologies--tech-stack)
- [5. AI / ML Models](#5-ai--ml-models)
- [6. Project Structure](#6-project-structure)
- [7. Installation](#7-installation)
- [8. Environment Variables](#8-environment-variables)
- [9. Model Setup & Weights Management](#9-model-setup--weights-management)
- [10. Datasets & Cohort Specifications](#10-datasets--cohort-specifications)
- [11. How to Run](#11-how-to-run)
- [12. API Documentation](#12-api-documentation)
- [13. Workflow & End-to-End Pipeline](#13-workflow--end-to-end-pipeline)
- [14. Experimental Results & Benchmarks](#14-experimental-results--benchmarks)
- [15. User Interface & Interactive Viewers](#15-user-interface--interactive-viewers)
- [16. Usage Examples](#16-usage-examples)
- [17. Configuration](#17-configuration)
- [18. Hardware & GPU Requirements](#18-hardware--gpu-requirements)
- [19. Troubleshooting](#19-troubleshooting)
- [20. Large Files & Repository Policy](#20-large-files--repository-policy)
- [21. Security & Privacy](#21-security--privacy)
- [22. Future Roadmap](#22-future-roadmap)
- [23. License](#23-license)
- [24. Author](#24-author)
- [25. Acknowledgements](#25-acknowledgements)
- [26. Citations & References](#26-citations--references)

---

## 1. Project Overview

Neurological diagnostic pathways for acute ischemic stroke, intracranial hemorrhage, and progressive neurodegenerative conditions like Alzheimer's disease require radiologists and neurologists to correlate high-resolution 3D imaging, historical scans, and extensive clinical practice guidelines under extreme time pressure. 

**NeuroCare AI** solves these clinical bottlenecks by providing:
1. **Automated Multi-Modality 3D/2D Inference**: Executes specialized neural network architectures for T1 MRI (133-structure volumetry), DWI/ADC diffusion MRI (ischemic core segmentation), and non-contrast Head CT (multilabel hemorrhage classification and localization).
2. **Longitudinal Volumetric Tracking**: Automatically maps brain structures to native patient space, computes precise anatomical volume changes (e.g., hippocampal atrophy, ventricular enlargement), and highlights critical structural shifts across consecutive visits.
3. **Dual-RAG Grounded Synthesis**: Indexes patient-specific electronic health records (with 0% cross-contamination patient isolation) alongside gold-standard AHA/ASA guidelines to provide verifiable, citation-backed clinical summaries and conversational assistance via LLMs (e.g., `gpt-5.6-sol`).
4. **Clinical Web Workspace**: A modern web interface offering axial slice inspection, overlay controls, longitudinal delta cards, direct walk-in examinations, and exportable medical reports.

> ⚠️ **Clinical Notice**: NeuroCare AI is a research and clinical decision-support prototype. It is not an FDA/CE-cleared primary diagnostic device. All automated findings must be verified by qualified medical professionals.

---

## 2. Key Features

- 🧠 **133-Structure Brain MRI Volumetry (UNesT)**: Full brain anatomical segmentation based on the UNesT transformer architecture, calibrated in native millimeter space for physical volume (mL) calculations.
- ⚡ **Ischemic Stroke Lesion Core Segmentation (NVAUTO-BEST2)**: Optimized dual-model TorchScript ensemble (`model2` + `model9`) delivering high Dice accuracy and zero clinical blind spots on DWI/ADC volumes in under 2 minutes.
- 🩸 **Head CT Hemorrhage Detection & Heatmaps**: 9-channel MaxViT-Tiny slice encoder paired with a 2-layer Bidirectional GRU and 5-fold DeepLabV3+ decoders for 6 intracranial hemorrhage subtypes.
- 📈 **Longitudinal Trajectory Engine**: Computes interval volume deltas ($\Delta \text{mL}$, $\%\text{ change}$, annualized atrophy rates) across baseline and follow-up patient visits.
- 📚 **Dual-RAG Clinical Evidence Retriever**: ChromaDB vector store integrating:
  - **Patient History Store**: Section-aware EHR chunking with strict `patient_id` metadata isolation.
  - **Medical Guidelines Store**: 515 combined chunks from authoritative AHA/ASA 2022 ICH and 2026 AIS clinical guidelines.
- 🤖 **Grounded Clinical Assistant**: Interactive chat and structured report synthesis enforcing numerical preservation, exact metric citation, and grounded refusals for unrecorded lab values.
- 🖥️ **Interactive Neuroimaging Viewer**: Web-based slice viewer supporting axial navigation, window leveling (Brain/Bone windows for CT), segmentation opacity, ground-truth comparison, and slice-level alerts.
- ⚡ **Direct Walk-in Examination**: Instant processing workflow for incoming unregistered study folders with automated study detection and retrospective patient saving.

---

## 3. System Architecture

```mermaid
flowchart TD
    subgraph Inputs ["Input Layer"]
        A1["T1 Brain MRI (NIfTI/Analyze)"]
        A2["DWI / ADC MRI (NIfTI 3D)"]
        A3["Non-contrast Head CT (PNG / DICOM / NIfTI)"]
        A4["Patient Clinical Records (EHR Text)"]
        A5["AHA / ASA Clinical Guidelines (PDF / MD)"]
    end

    subgraph AI_Engines ["AI & Deep Learning Core"]
        B1["UNesT 133-Class Segmenter<br/>(MNI305 Affine + Inverse Native Mapping)"]
        B2["NVAUTO-BEST2 Ensemble<br/>(model2.ts + model9.ts Sliding Window)"]
        B3["MaxViT + BiGRU + DeepLabV3+<br/>(9-Channel Slab + Contextual Blending)"]
    end

    subgraph Analytics ["Analytics & Normalization"]
        C1["Native Volumetry & Atrophy Calculation"]
        C2["Infarct Core Volume & Spatial Clustering"]
        C3["Multilabel Slice/Series Probabilities & Heatmaps"]
        C4["Longitudinal Comparison Engine (Visit N vs. Baseline)"]
    end

    subgraph Dual_RAG ["Dual RAG & Knowledge Layer"]
        D1[("Patient History Vector Store<br/>Strict patient_id Filter")]
        D2[("AHA/ASA Guidelines Vector Store<br/>515 Chunks (all-MiniLM-L6-v2)")]
        D3["Context Builder & Numerical Integrity Validator"]
        D4["AgentRouter LLM Engine (gpt-5.6-sol / FLAN-T5)"]
    end

    subgraph Backend_API ["FastAPI Application Server"]
        E1["Patient & Visit Management Routers"]
        E2["Async Analysis Orchestrator & Job Queue"]
        E3["Slice Rendering & Metadata API"]
        E4["LLM Report & Grounded Chat Endpoints"]
        E5["Direct Walk-in Examination Router"]
    end

    subgraph Frontend_UI ["Next.js 14 Web Interface"]
        F1["Cohort Overview & Search"]
        F2["Longitudinal Patient Timeline & Cards"]
        F3["Interactive Medical Image Viewer (Axial / Overlays)"]
        F4["Grounded Clinical Assistant Chat"]
        F5["Direct Walk-in Study Uploader"]
    end

    A1 --> B1 --> C1 --> C4
    A2 --> B2 --> C2 --> C4
    A3 --> B3 --> C3 --> C4
    A4 --> D1
    A5 --> D2
    C1 & C2 & C3 & C4 --> D3
    D1 & D2 --> D3 --> D4
    C1 & C2 & C3 & C4 --> Backend_API
    D4 --> Backend_API
    Backend_API --> Frontend_UI
```

---

## 4. Technologies & Tech Stack

| Category | Technology | Description |
| :--- | :--- | :--- |
| **Language** | Python 3.10+, TypeScript 5.4 | Primary backend execution and frontend type-safe UI |
| **Backend Framework** | FastAPI 0.110+, Uvicorn | High-performance asynchronous REST API and WebSockets |
| **Frontend Framework** | Next.js 14.2 (App Router), React 18 | Modern server/client hybrid medical application |
| **Styling & UI** | TailwindCSS 3.4, Lucide Icons | Clean, responsive clinical design system |
| **Deep Learning** | PyTorch 2.0+, TorchScript, Safetensors | GPU/CPU tensor execution and serialized weights |
| **Medical Imaging** | MONAI 1.3+, NiBabel, SimpleITK | Medical transformations, sliding-window inferers, NIfTI I/O |
| **Computer Vision** | `timm` 1.0+, scikit-image, Pillow, OpenCV | Vision backbones (MaxViT), morphometry, and slice rendering |
| **Embeddings & NLP** | `sentence-transformers`, `transformers` | Dense semantic embeddings (`all-MiniLM-L6-v2`, `bge-m3`, `e5`) |
| **Vector Database** | ChromaDB 0.5+ | Persistent local vector collections for EHR and guidelines |
| **LLM & Orchestration**| AgentRouter (`gpt-5.6-sol`), FLAN-T5-base | Grounded report synthesis and conversational decision support |
| **Longitudinal Analysis**| ANTsPyX, SciPy, NumPy | Multi-visit spatial registration and volumetric change analysis |
| **Testing & Evaluation**| Pytest, TestClient, RAG Triad Evaluators| Regression testing, API testing, Context Precision/Recall |

---

## 5. AI / ML Models

| Model Name | Architecture / Backbone | Purpose | Input Format | Output Format | Storage Location |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Alzheimer Longitudinal Segmenter** | MONAI `UNesT` (`wholeBrainSeg_Large_UNEST_segmentation`) | 133-structure neuroanatomical segmentation & volumetry | 3D T1 MRI (`.nii`, `.nii.gz`, `.hdr`/`.img`) | 133-label segmentation mask, ROI physical volumes (mL) | `ALZHEIMER/weights/` |
| **Stroke Lesion Analyzer (NVAUTO-BEST2)** | 2-Model TorchScript Ensemble (`model2.ts` + `model9.ts`) | Automated acute ischemic infarct core segmentation | 3D ADC + 3D TRACE/DWI NIfTI volumes | 3D binary lesion mask (`.nii.gz`), volume (mL), voxel count | `Stroke/weights/NVAUTO/ts/` |
| **Head CT Hemorrhage Classifier** | 9-channel `MaxViT-Tiny` (`maxvit_tiny_tf_512.in1k`) | Slice-level classification of 6 hemorrhage subtypes | 3-slice slab with 3 CT windows (512x512x9) | 6 multilabel probabilities (Epidural, IPH, IVH, SAH, Subdural, Any) | `Hemorrhage/.../classifier/` |
| **Head CT Sequence Context Model** | 2-layer Bidirectional GRU (256 units/dir) | Refines slice probabilities with series-wide context | 512-D pooled features across CT sequence | Contextual slice probabilities & series-level classification | `Hemorrhage/.../sequence/` |
| **Head CT Localization Decoders** | 5-Fold DeepLabV3+ Decoders (Shared frozen encoder) | Radiologist localization heatmaps on positive slices | Multiscale encoder feature maps | 6-channel 512x512 localization probability heatmaps | `Hemorrhage/.../segmentation/` |
| **Clinical RAG Embedder** | `sentence-transformers/all-MiniLM-L6-v2` (384-D) | Dense semantic retrieval for EHR text & clinical guidelines | Cleaned text chunks | 384-dimensional dense vector embeddings | Hugging Face Cache |
| **Grounded LLM Generator** | `gpt-5.6-sol` (via AgentRouter) / `google/flan-t5-base` | Multi-source clinical report synthesis & assistant chat | Structured clinical JSON context + prompt | Structured JSON report / grounded conversational response | Cloud API / Local Cache |

> ⚠️ **Model Weights Notice**: Large pretrained and fine-tuned model weight checkpoints (`.pt`, `.ts`, `.safetensors`) are stored locally or downloaded on demand to keep the git repository lightweight. See [Model Setup](#9-model-setup--weights-management) for instructions.

---

## 6. Project Structure

```text
vision_Elmolok/
├── ALZHEIMER/                     # Alzheimer Longitudinal MRI Module
│   ├── OASIS_UNEST_DATA/          # Verified multi-visit OASIS T1 dataset
│   ├── app.py                     # Standalone Streamlit MRI Volumetric Viewer
│   ├── requirements.txt           # Alzheimer module dependencies
│   ├── src/                       # Segmentation, registration & volumetry pipeline
│   ├── tests/                     # Automated regression test suite
│   └── weights/                   # UNEST MONAI model bundle weights
│
├── Stroke/                        # Ischemic Stroke Lesion Segmentation Module
│   ├── SOOP_4_cases/              # 4 clinical benchmark cases (ADC + TRACE)
│   ├── api/                       # Standalone FastAPI inference server
│   ├── app.py                     # Standalone Streamlit Stroke Explorer
│   ├── requirements.txt           # Stroke module dependencies
│   ├── src/                       # MONAI preprocessing, NVAUTO engine, metrics
│   ├── tests/                     # Production regression tests
│   └── weights/                   # 15 TorchScript model weights (model0 - model14)
│
├── Hemorrhage/                    # Intracranial Hemorrhage CT Detection Module
│   ├── CT_ICH_SELECTED/           # Selected non-contrast Head CT clinical studies
│   └── ct_head_hemorrhage_detection/
│       ├── app.py                 # Standalone Streamlit CT Hemorrhage Viewer
│       ├── classifier/            # MaxViT-Tiny slice classifier (model.safetensors)
│       ├── sequence/              # Bidirectional GRU sequence model (model.safetensors)
│       ├── segmentation/          # 5-fold DeepLabV3+ decoders (fold0-fold4.safetensors)
│       ├── inference.py           # Unified multi-window slab inference engine
│       └── requirements.txt       # Hemorrhage module dependencies
│
├── automation/                    # Multi-Model Automation & Routing Core
│   ├── adapters.py                # Schema adapters normalizing all 3 model outputs
│   ├── cli.py                     # Batch cohort CLI runner
│   ├── router.py                  # Patient execution planner based on manifest
│   ├── runner.py                  # Isolated subprocess execution runner
│   ├── worker_alzheimer.py        # Independent worker process for Alzheimer
│   ├── worker_hemorrhage.py       # Independent worker process for Hemorrhage
│   └── worker_stroke.py           # Independent worker process for Stroke
│
├── backend/                       # Production FastAPI Application Server
│   ├── config.py                  # Application settings, paths, LLM configuration
│   ├── main.py                    # Server entry point, CORS, routers mounting
│   ├── test_backend.py            # Comprehensive backend integration test suite
│   ├── llm/                       # AgentRouter provider & LLM report generator
│   ├── rag/                       # Dual RAG vector stores, retrievers & context builders
│   ├── routers/                   # REST endpoints (patients, visits, analysis, imaging, llm)
│   ├── schemas/                   # Pydantic data contracts and response models
│   └── services/                  # Business logic (orchestrator, comparison, imaging)
│
├── frontend/                      # Production Next.js 14 Web Application
│   ├── package.json               # Node.js dependencies & scripts
│   ├── tailwind.config.ts         # Design tokens & clinical palette
│   └── src/
│       ├── app/                   # App Router pages (patients, direct-exam, new-patient)
│       ├── components/            # UI components (MedicalImageViewer, charts, chat)
│       └── lib/                   # API client bindings and TypeScript interfaces
│
├── guidelines/                    # AHA/ASA Clinical Guidelines Knowledge Base
│   ├── Markdown/                  # Structured markdown extract of stroke guidelines
│   ├── PDF/                       # Official AHA/ASA 2022 ICH and 2026 AIS guidelines
│   ├── requirements.txt           # Guidelines RAG dependencies
│   └── src/                       # Guideline loaders, chunkers, and ChromaDB indexers
│
├── patient_rag/                   # Patient EHR History RAG System
│   ├── evaluation_dataset/        # 15 ground-truth clinical test questions
│   ├── requirements.txt           # Patient RAG dependencies
│   ├── src/                       # Selective EHR ingestion, chunking & evaluation
│   └── vectorstores/              # Persistent ChromaDB collections for patient records
│
├── rag_evaluation/                # Embedding & RAG Benchmark Suite
│   ├── audit_benchmark.py         # Multi-model evaluation benchmark harness
│   ├── config.yaml                # Benchmark parameter matrix
│   └── reports/                   # Quantitative comparative markdown reports
│
├── NEW_PATIENT_INPUTS/            # Active patient study inputs & cohort manifest
├── PATIENT_HISTORY/               # Historical patient EHR documents & timelines
├── AUTOMATION_OUTPUTS/            # Generated unified JSON results, masks & reports
└── .gitignore                     # Repository exclusion rules
```

---

## 7. Installation

### Prerequisites
- **Python**: 3.10 or 3.11 (64-bit)
- **Node.js**: 18.17+ or 20+ (with `npm`)
- **CUDA Toolkit** *(Optional for GPU acceleration)*: CUDA 12.1 or 12.4
- **Git**: Installed and configured

---

### Step 1: Clone Repository & Create Virtual Environment

```cmd
git clone https://github.com/your-username/vision_Elmolok.git
cd vision_Elmolok

:: Create Python virtual environment
python -m venv venv

:: Activate virtual environment (Windows Command Prompt)
venv\Scripts\activate

:: For Linux / macOS:
:: source venv/bin/activate
```

---

### Step 2: Install Backend Dependencies

Install PyTorch with CUDA support (or CPU), followed by the project dependencies:

```bash
# Example with CUDA 12.4
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

# Install core backend and AI dependencies
pip install fastapi uvicorn pydantic python-dotenv httpx websockets
pip install monai nibabel SimpleITK antspyx timm safetensors scikit-image
pip install chromadb sentence-transformers transformers pypdf tabulate rich
```

Alternatively, install module-specific requirements:
```bash
pip install -r ALZHEIMER/requirements.txt
pip install -r Stroke/requirements.txt
pip install -r Hemorrhage/ct_head_hemorrhage_detection/requirements.txt
pip install -r patient_rag/requirements.txt
pip install -r guidelines/requirements.txt
```

---

### Step 3: Install Frontend Dependencies

```bash
cd frontend
npm install
cd ..
```

---

## 8. Environment Variables

Create a `.env` file inside the `backend/` directory:

```bash
# backend/.env
LLM_PROVIDER=agentrouter
AGENTROUTER_API_KEY=your_agentrouter_api_key_here
AGENTROUTER_MODEL=gpt-5.6-sol
AGENTROUTER_BASE_URL=https://agentrouter.org/v1

# Alternative / Secondary Providers (Optional)
OPENAI_API_KEY=
GEMINI_API_KEY=
ANTHROPIC_API_KEY=
GROQ_API_KEY=
OLLAMA_BASE_URL=http://localhost:11434
```

| Variable | Purpose | Required | Default / Fallback |
| :--- | :--- | :---: | :--- |
| `LLM_PROVIDER` | Selects active LLM connector (`agentrouter`, `openai`, etc.) | **Yes** | `agentrouter` |
| `AGENTROUTER_API_KEY` | API authentication key for AgentRouter | **Yes** *(for cloud LLM)* | Resilient local fallback engine |
| `AGENTROUTER_MODEL` | Target language model name | No | `gpt-5.6-sol` |
| `AGENTROUTER_BASE_URL` | Base API URL endpoint | No | `https://agentrouter.org/v1` |
| `OLLAMA_BASE_URL` | Local Ollama instance URL | No | `http://localhost:11434` |

> 🔒 **Security Notice**: Never commit actual API keys or credentials to version control. The repository `.gitignore` automatically excludes all `.env` files.

---

## 9. Model Setup & Weights Management

Because medical deep learning weights are large, they are organized in dedicated directory structures.

```text
ALZHEIMER/
└── weights/
    └── wholeBrainSeg_Large_UNEST_segmentation/
        └── models/
            └── model.pt

Stroke/
└── weights/
    └── NVAUTO/
        └── ts/
            ├── model2.ts
            └── model9.ts

Hemorrhage/ct_head_hemorrhage_detection/
├── classifier/
│   └── model.safetensors
├── sequence/
│   └── model.safetensors
└── segmentation/
    ├── fold0.safetensors
    ├── fold1.safetensors
    ├── fold2.safetensors
    ├── fold3.safetensors
    └── fold4.safetensors
```

### Downloading Missing Weights
- **Alzheimer (UNesT)**: Download via the MONAI bundle utility:
  ```bash
  python -m monai.bundle download --name "wholeBrainSeg_Large_UNEST_segmentation" --bundle_dir "./ALZHEIMER/weights"
  ```
- **Stroke & Hemorrhage**: Ensure model weights are located in the paths specified above. If weights are missing, the automation engine gracefully reports the missing weight status in execution logs.

---

## 10. Datasets & Cohort Specifications

| Dataset Name | Source / Domain | Format | Role in Platform |
| :--- | :--- | :--- | :--- |
| **OASIS Longitudinal MRI** | Open Access Series of Imaging Studies (OASIS-2) | 3D T1 NIfTI / Analyze (`.hdr`/`.img`) | Baseline and longitudinal MRI tracking across visits (MR1, MR2, MR3) |
| **SOOP Clinical Stroke** | Multi-center acute ischemic stroke repository | Co-registered 3D ADC and TRACE/DWI NIfTI (`.nii.gz`) | Core infarct segmentation benchmark and evaluation |
| **RSNA / BHSD Hemorrhage** | RSNA Intracranial Hemorrhage & BHSD Dataset | 16-bit Windowed PNG / DICOM / NIfTI | Multilabel slice classification and DeepLabV3+ localization |
| **Synthetic Cohort (P001-P007)** | Multi-condition clinical scenarios (`cohort_manifest.json`) | Structured text, timelines, and imaging | End-to-end integration testing and dual-RAG validation |
| **AHA/ASA Clinical Guidelines** | American Heart Association / American Stroke Association | Official PDF Guidelines & Markdown Extracts | Authoritative RAG reference corpus for clinical decision support |

---

## 11. How to Run

### 1. Launch FastAPI Backend Server

```bash
# From the project root
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```
- Interactive Swagger API Documentation: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- Health Check: [http://127.0.0.1:8000/api/health](http://127.0.0.1:8000/api/health)

---

### 2. Launch Next.js Web Frontend

```bash
# In a new terminal
cd frontend
npm run dev
```
- Web Application: [http://localhost:3000](http://localhost:3000)

---

### 3. Run Automated Cohort Processing Pipeline (CLI)

Process all synthetic cohort patients (`P001` through `P006`) sequentially with isolated process execution:

```bash
python automation/cli.py
```

---

### 4. Run Standalone Exploratory Streamlit Interfaces

Each individual AI module includes a dedicated Streamlit research UI:

```bash
# Alzheimer Volumetric Explorer
streamlit run ALZHEIMER/app.py

# Stroke Lesion Analyzer & Benchmark
streamlit run Stroke/app.py

# Head CT Hemorrhage Detection Explorer
streamlit run Hemorrhage/ct_head_hemorrhage_detection/app.py
```

---

### 5. Run RAG Evaluation & Embedding Benchmarks

```bash
# Master Dual-Pipeline Benchmark (PDF + Markdown across 3 embedding models)
python rag_evaluation/audit_benchmark.py

# Patient History RAG Evaluation
cd patient_rag && python main.py
```

---

## 12. API Documentation

| Method | Endpoint | Description | Request Body / Params |
| :--- | :--- | :--- | :--- |
| `GET` | `/` | Platform status and active models | None |
| `GET` | `/api/health` | System health check and manifest status | None |
| `GET` | `/api/patients` | Retrieve cohort overview with search filter | `q` *(optional search string)* |
| `GET` | `/api/patients/{id}` | Detailed patient profile and required models | `id` *(e.g. `P001`)* |
| `GET` | `/api/patients/{id}/history` | Structured medical history and clinical timeline | `id` |
| `GET` | `/api/patients/{id}/results` | Unified AI execution result for patient | `id` |
| `POST`| `/api/patients` | Register a new patient in the cohort | `NewPatientCreateRequest` (JSON) |
| `POST`| `/api/patients/validate-inputs` | Validate uploaded imaging filenames | `study_type`, `filenames` |
| `GET` | `/api/patients/{id}/visits` | List all historical and current visits | `id` |
| `POST`| `/api/patients/{id}/visits` | Create a new follow-up visit | `NewVisitRequest` (JSON) |
| `GET` | `/api/patients/{id}/visits/{v_id}` | Retrieve detailed visit summary & comparison | `id`, `v_id` |
| `POST`| `/api/analysis/run/{id}` | Trigger asynchronous analysis pipeline | `PipelineRunRequest` |
| `GET` | `/api/analysis/status/{job_id}` | Check async job execution status | `job_id` |
| `WS`  | `/api/analysis/ws/{job_id}` | WebSocket stream for live execution logs | `job_id` |
| `GET` | `/api/imaging/{id}/metadata/{mod}` | Get volume dimensions and slice count | `id`, `mod` (`alzheimer`/`stroke`/`hemorrhage`) |
| `GET` | `/api/imaging/{id}/render/{mod}/{idx}` | Render axial slice image as PNG with overlays | `id`, `mod`, `idx`, query params |
| `POST`| `/api/llm/analyze/{id}/{v_id}` | Generate structured RAG medical report | `id`, `v_id` |
| `POST`| `/api/llm/chat` | Conversational grounded clinical assistant | `ChatRequest` (patient ID & messages) |
| `GET` | `/api/llm/debug/{id}` | Debug inspection of retrieved RAG chunks | `id`, `q` *(query string)* |
| `POST`| `/api/direct-exam/detect` | Auto-detect study types from filenames | `filenames` (JSON array) |
| `POST`| `/api/direct-exam/analyze` | Direct walk-in multi-study analysis | `DirectExamAnalyzeRequest` |
| `POST`| `/api/direct-exam/save-patient` | Convert direct exam into registered patient | `SaveDirectExamRequest` |
| `GET` | `/api/reports/{id}/html` | Render printable HTML diagnostic report | `id` |

---

## 13. Workflow & End-to-End Pipeline

```text
1. INGESTION & DISCOVERY
   ├── Case folder / Direct Exam upload
   └── Automatic file detection (.nii, .nii.gz, .hdr/.img, PNG, DICOM)
         │
2. VALIDATION & ROUTING
   ├── Spatial resolution check & 3D orientation validation
   └── Manifest routing (Alzheimer T1, Stroke DWI/ADC, Head CT)
         │
3. PARALLEL DEEP LEARNING INFERENCE
   ├── UNesT Transformer ──> 133 Neuroanatomical ROIs + Native Volumetry
   ├── NVAUTO Ensemble   ──> Sliding-Window Infarct Core Segmentation
   └── MaxViT + BiGRU    ──> 6 Subtype Probabilities + DeepLabV3+ Heatmaps
         │
4. LONGITUDINAL COMPARISON
   └── Delta calculation against baseline (Δ mL, % atrophy rate, new acute findings)
         │
5. DUAL-SOURCE RAG RETRIEVAL
   ├── Patient History Store (Isolated by patient_id)
   └── Guidelines Store (AHA/ASA 2022 ICH & 2026 AIS Guidelines)
         │
6. GROUNDED CLINICAL SYNTHESIS
   └── AgentRouter LLM (gpt-5.6-sol) generating structured report with exact numerical preservation
         │
7. CLINICAL WORKSPACE & REPORTING
   └── Next.js 14 Interactive Viewer, Slice Navigation, and PDF/HTML Export
```

---

## 14. Experimental Results & Benchmarks

### A. Ischemic Stroke Lesion Segmentation (SOOP Benchmark)

Evaluated across 15 TorchScript models, 105 pair combinations, and 455 triplet combinations:

| Configuration | Mean Dice | Worst-Case Dice | Mean Absolute Volume Error | Latency (GPU) | Selection Status |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Best Single Model (`model14`)** | 0.5686 | 0.0000 | 1.970 mL | 57.8 s | Baseline |
| **NVAUTO-BEST2 (`model2 + model9`)** | **0.7569** | **0.6675** | **1.623 mL** | **~115.3 s** | **SELECTED PRODUCTION MODEL** |
| **Best 3-Model Combination (`8+11+14`)** | 0.5777 | 0.0000 | 1.853 mL | 174.0 s | Too Slow / Lower Worst-Case |
| **Full 15-Model Ensemble** | 0.5626 | 0.0000 | 3.611 mL | 946.6 s | Impractical Latency |

---

### B. CT Head Hemorrhage Detection (RSNA Heldout Test: 50,415 Slices / 1,450 Series)

| Hemorrhage Subtype | Baseline Classifier Slice AUROC | Contextual BiGRU Slice AUROC | Fixed Blend Slice AUROC | Series-Level AUROC |
| :--- | :---: | :---: | :---: | :---: |
| **Epidural** | 0.9541 | 0.9231 | 0.9479 | 0.9262 |
| **Intraparenchymal** | 0.9864 | 0.9864 | **0.9870** | **0.9691** |
| **Intraventricular** | 0.9941 | 0.9907 | **0.9931** | **0.9873** |
| **Subarachnoid** | 0.9716 | 0.9733 | **0.9742** | **0.9545** |
| **Subdural** | 0.9680 | 0.9719 | **0.9723** | **0.9602** |
| **Any Hemorrhage** | 0.9808 | 0.9828 | **0.9828** | **0.9804** |
| **Macro Mean** | 0.9758 | 0.9714 | **0.9762** | **0.9630** |

---

### C. Clinical RAG Retrieval & Grounding Evaluation

Evaluated across the 6-patient EHR cohort and clinical guideline benchmark datasets:

| System / Collection | Chunks Indexed | Embedding Model | Context Precision@K | Context Recall | Faithfulness |
| :--- | :---: | :--- | :---: | :---: | :---: |
| **Patient History RAG** | 67 | `all-MiniLM-L6-v2` | **0.9444** | **0.9833** | **0.9778** |
| **Guidelines RAG (PDF)** | 515 | `multilingual-e5-large` | **0.9630** | **1.0000** | **1.0000** |
| **Guidelines RAG (PDF)** | 515 | `BAAI/bge-m3` | **0.9444** | **0.9815** | **0.9815** |
| **Guidelines RAG (PDF)** | 515 | `all-MiniLM-L6-v2` | **0.9259** | **0.9630** | **0.9815** |

---

## 15. User Interface & Interactive Viewers

The web application provides an intuitive clinical interface:

- **Cohort Management**: Search patients by synthetic MRN or name, filter by acute conditions (Ischemic Stroke, Intracranial Hemorrhage), and inspect model readiness.
- **Longitudinal Comparison Dashboard**: Interactive delta meters showing hippocampal volume shifts, whole brain parenchyma reduction, and ventricular expansion across visits.
- **Multi-Modality Slice Viewer**:
  - **Brain MRI Mode**: Axial navigation with 133-structure label overlays and transparency slider.
  - **Stroke DWI Mode**: Core infarct segmentation overlays (red) and ground truth comparison (green).
  - **Head CT Mode**: Dynamic window switching between Brain window (Center 40, Width 80) and Bone window (Center 600, Width 2800) with heatmap overlays.
- **Grounded Assistant Panel**: Real-time conversational interface with evidence badges linking directly to EHR documents and AHA/ASA guideline sections.

---

## 16. Usage Examples

### 1. Stroke Lesion CLI Inference
```bash
python Stroke/src/inference.py \
    --adc SOOP_4_cases/sub-1/dwi/sub-1_rec-ADC_dwi.nii.gz \
    --trace SOOP_4_cases/sub-1/dwi/sub-1_rec-TRACE_dwi.nii.gz \
    --output outputs/P001_stroke
```

### 2. cURL: Chat with Grounded Assistant
```bash
curl -X POST "http://127.0.0.1:8000/api/llm/chat" \
     -H "Content-Type: application/json" \
     -d '{
       "patient_id": "P001",
       "messages": [
         {"role": "user", "content": "What is the measured stroke lesion volume and what does the guideline suggest for blood pressure?"}
       ]
     }'
```

**Example Response Payload:**
```json
{
  "patient_id": "P001",
  "reply": "Authoritative Model Results for Ahmed Hassan El-Sayed (P001):\n• Stroke Lesion Detected: Yes (Acute Ischemia)\n• Infarct Core Volume: 17.096 mL (3,242 voxels across 10 slices)\n• Clinical Guideline Guidance: AHA/ASA 2026 AIS Guidelines outline permissive hypertension targets during acute intervention...",
  "model": "gpt-5.6-sol",
  "sources": [
    {
      "type": "model_result",
      "title": "Authoritative AI Imaging Model Outputs",
      "reference": "NVAUTO-BEST2 Engine"
    },
    {
      "type": "guideline",
      "title": "2026 Acute Ischemic Stroke Guidelines",
      "organization": "AHA/ASA",
      "section": "Blood Pressure Management"
    }
  ],
  "evidence_used": ["Current Model Results", "Medical Guidelines"],
  "status": "grounded",
  "disclaimer": "Clinical decision support assistant."
}
```

---

## 17. Configuration

Master system parameters can be configured across the respective configuration files:

- `backend/config.py`: Port, CORS headers, directory paths, LLM provider, and timeouts.
- `patient_rag/config.yaml`: Chunk size (250 tokens), chunk overlap (40 tokens), ChromaDB collection parameters.
- `rag_evaluation/config.yaml`: Embedding models, retrieval top-k ($k=5$), and evaluation question sets.
- `Stroke/src/config.py`: Active production model ensemble (`PRODUCTION_MODELS = [2, 9]`), sliding window ROI size `[192, 192, 128]`, and overlap ratio (`0.625`).

---

## 18. Hardware & GPU Requirements

| Component | Minimum Specification (CPU Mode) | Recommended Specification (GPU Accelerated) |
| :--- | :--- | :--- |
| **Processor** | 8-Core Intel Core i7 / AMD Ryzen 7 | 12-Core Intel Core i9 / AMD Ryzen 9 |
| **System RAM** | 16 GB DDR4 | 32 GB DDR5 |
| **GPU Accelerator** | None (CPU inference supported) | NVIDIA RTX 3060 / Quadro T2000 / RTX 4070 or higher |
| **GPU VRAM** | N/A | $\ge 4.0\text{ GB}$ (Sequential execution keeps peak VRAM at $\sim 2.84\text{ GB}$) |
| **Storage** | 15 GB free SSD storage | 50 GB NVMe M.2 SSD |
| **CUDA Version** | N/A | CUDA 12.1 or 12.4 |

---

## 19. Troubleshooting

| Issue | Root Cause | Resolution |
| :--- | :--- | :--- |
| **CUDA Out of Memory (OOM)** | Parallel execution of multi-model pipelines exceeding VRAM | The pipeline uses isolated sequential execution and explicit `torch.cuda.empty_cache()`. Reduce batch size in config if needed. |
| **CORS errors in Frontend** | Backend and frontend running on mismatched ports | Ensure backend runs on `http://127.0.0.1:8000` and `backend/config.py` allows your frontend origin (`http://localhost:3000`). |
| **Missing Model Weights Warning** | `.pt` or `.safetensors` files missing from `weights/` directory | Re-download weights using the MONAI bundle CLI or place the respective model files in the paths described in Section 9. |
| **RAG Indexing Error** | Missing ChromaDB SQLite compatibility on older systems | Ensure Python 3.10+ is used and `chromadb` is updated to version $\ge 0.5.0$. |
| **Missing Laboratory Refusal in Chat** | Query asking for unrecorded lab values | Expected grounded behavior. The assistant explicitly refuses to hallucinate blood tests that are absent from patient EHR records. |

---

## 20. Large Files & Repository Policy

To maintain a fast and lightweight GitHub repository:
- Large binary weights (`.pt`, `.pth`, `.ts`, `.safetensors`), full NIfTI archives (`.nii.gz`, `.rar`), and local vector store cache folders (`.cache/`, `node_modules/`, `.next/`) are excluded via `.gitignore`.
- All necessary source code, configuration files, schema validators, adapters, and benchmark scripts are tracked in the repository.

---

## 21. Security & Privacy

- **Synthetic Data**: All patient names, MRNs, and timelines in `NEW_PATIENT_INPUTS` and `PATIENT_HISTORY` are entirely **synthetic**. Imaging data is derived exclusively from de-identified open scientific cohorts (OASIS, SOOP, RSNA).
- **Patient Isolation**: The RAG context builder enforces strict metadata filtering (`where={"patient_id": patient_id}`) to prevent cross-patient data leakage during retrieval.
- **API Secret Masking**: No API keys or tokens are exposed to client-side bundles or public endpoints.

---

## 22. Future Roadmap

- [ ] **PACS / DICOM Router Integration**: Direct ingestion from hospital imaging servers via DICOM C-STORE / DIMSE protocols.
- [ ] **Extended Disease Modalities**: Support for traumatic brain injury (TBI) contusions, brain tumors (BraTS), and multiple sclerosis lesions.
- [ ] **Containerization & Helm Charts**: Production Docker compose and Kubernetes deployment manifests.
- [ ] **Multilingual Patient Summaries**: Patient-facing plain-language translation in Arabic, French, and Spanish.

---

## 23. License

License has not been specified yet.

---

## 24. Author

Developed by **Mahfouz & Team** (Vision Elmolok Project).

---

## 25. Acknowledgements

- **Project MONAI** for open-source medical imaging foundations and the UNesT transformer model bundle.
- **Radiological Society of North America (RSNA)** for the Intracranial Hemorrhage Detection challenge dataset.
- **Open Access Series of Imaging Studies (OASIS)** for longitudinal brain MRI datasets.
- **American Heart Association / American Stroke Association (AHA/ASA)** for clinical practice guidelines.

---

## 26. Citations & References

1. **UNesT**: Yu et al., *"UNesT: Local Spatial Representation Learning with Hierarchical Transformers for Efficient Medical Image Segmentation"*, Medical Image Analysis, 2023.
2. **MaxViT**: Tu et al., *"MaxViT: Multi-Axis Vision Transformer"*, ECCV, 2022.
3. **AHA/ASA 2026 Stroke Guidelines**: Prabhakaran et al., *"2026 Guideline for the Early Management of Patients With Acute Ischemic Stroke"*, Stroke, 2026.
4. **AHA/ASA 2022 ICH Guidelines**: Greenberg et al., *"2022 Guideline for the Management of Patients With Spontaneous Intracerebral Hemorrhage"*, Stroke, 2022.
5. **OASIS-2**: Marcus et al., *"Longitudinal MRI data in non-demented and demented older adults"*, Journal of Cognitive Neuroscience, 2010.

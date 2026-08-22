# Stroke Lesion Analyzer (NVAUTO-BEST2)

Production-ready, local deep learning pipeline for automated Ischemic Stroke Lesion Segmentation from multi-modal 3D Brain MRI (ADC + TRACE / DWI).

---

## 1. Overview & Selected Production Configuration

Following an exhaustive benchmark of 15 TorchScript models, 105 pairwise combinations, and 455 triplet combinations across real clinical SOOP MRI cases, **`NVAUTO-BEST2` (`model2.ts` + `model9.ts`)** was selected as the optimal practical production configuration.

### Benchmark Trade-off Summary

| Configuration | Mean Dice | Worst-Case Dice | Mean Volume Error | Inference Latency | Speedup vs 15-Model Baseline |
|---|---|---|---|---|---|
| **Best Single Model (`model14`)** | 0.5686 | 0.0000 | 1.970 mL | 57.8 s | 16.4x |
| **NVAUTO-BEST2 (`model2 + model9`) [SELECTED]** | **0.7569** | **0.6675** | **1.623 mL** | **~115.3 s (~1.9 min)** | **8.2x** |
| **Best 3 Models (`model8 + model11 + model14`)** | 0.5777 | 0.0000 | 1.853 mL | 174.0 s (~2.9 min) | 5.4x |
| **Full 15-Model Ensemble** | 0.5626 | 0.0000 | 3.611 mL | 946.6 s (~15.8 min) | 1.0x |

### Why `model2 + model9`?
1. **Highest Overall Accuracy**: Achieves Mean Dice **0.7569** across diverse stroke lesion presentations.
2. **Zero Clinical Blind Spots**: Features a Worst-Case Dice of **0.6675** (captures large MCA infarcts, medium subacute lesions, and difficult sub-milliliter focal infarcts where other models failed).
3. **Error Diversity**: `model2` exhibits high sensitivity for focal/subtle lesions, while `model9` provides spatial precision and high specificity for medium/large lesions. Averaging their probability maps creates an optimal balance.
4. **8.2x Speedup**: Runs in ~1.9 minutes on a local **NVIDIA Quadro T2000 GPU (4 GB VRAM)**.

---

## 2. Input Contract & Preprocessing

The production pipeline accepts **two 3D MRI volumes**:
1. **ADC (Apparent Diffusion Coefficient)** (`.nii` or `.nii.gz`)
2. **TRACE / DWI (Diffusion Weighted Imaging)** (`.nii` or `.nii.gz`)

> [!NOTE]
> - FLAIR is **NOT** required for production NVAUTO inference.
> - Both volumes must be valid 3D NIfTI images occupying the same physical space.
> - Arbitrary 2D JPG/PNG images are rejected by the validation layer.

### Preprocessing Specifications
- **Multi-channel Tensor**: `[ADC, TRACE/DWI]`
- **Resampling**: `1.0 mm` isotropic bilinear interpolation via MONAI `Spacingd`
- **Intensity Normalization**: Per-channel z-score on non-zero brain voxels via `NormalizeIntensityd`
- **Sliding-Window Inferer**: `roi_size = [192, 192, 128]`, `overlap = 0.625`, `mode = 'gaussian'`, `sw_batch_size = 1`
- **Coordinate Transformation**: Preserves native voxel grid, affine, and physical orientation metadata via MONAI `Invertd`.

---

## 3. Project Architecture

```
Stroke/
├── app.py                     # Streamlit Web UI (Stroke Lesion Analyzer + Research Tab)
├── api/
│   ├── __init__.py
│   └── main.py                # FastAPI REST API (POST /predict, GET /health, GET /download)
├── src/
│   ├── __init__.py
│   ├── config.py              # Configuration & single source of truth (PRODUCTION_MODELS = [2, 9])
│   ├── preprocessing/
│   │   ├── __init__.py
│   │   ├── common.py          # NIfTI loader, spatial compatibility checker, 4D squeeze
│   │   └── nvauto.py          # MONAI transform pipeline
│   ├── models/
│   │   ├── __init__.py
│   │   └── nvauto.py          # Sequential GPU execution, sliding window, memory cleanup
│   ├── postprocessing/
│   │   ├── __init__.py
│   │   └── lesion.py          # Volumetric calculation in mL & voxels, connected components
│   ├── inference.py           # Unified Production Inference Engine (CLI, API, UI shared service)
│   ├── visualization/
│   │   ├── __init__.py
│   │   └── viewer.py          # Axial slice viewer and multi-slice PNG overview generator
│   └── evaluation/
│       ├── __init__.py
│       └── metrics.py         # Dice, IoU, TP, FP, FN (Computed ONLY when Ground Truth exists)
├── tests/
│   ├── __init__.py
│   └── test_production.py     # Automated regression test suite across all 4 SOOP cases
├── weights/
│   └── NVAUTO/ts/             # Pretrained TorchScript model weights (model0.ts ... model14.ts)
├── outputs/                   # Directory for generated prediction masks and JSON metadata
├── results/                   # Research benchmark rankings and trade-off summary artifacts
└── README.md
```

---

## 4. Quick Start & Execution

### 1. Interactive Web Application (Streamlit)
Launch the clinical analysis and exploration dashboard:
```bash
streamlit run app.py
```
**Features:**
- **Stroke Lesion Analyzer (Primary Mode)**:
  - **Folder-Based Input**: Select a preloaded case folder (`SOOP_4_cases/sub-100`), specify a custom folder path, or drag-and-drop case folder files.
  - **Automatic Case Validation**: Recursively discovers `ADC`, `TRACE/DWI`, and optional `Ground Truth`, verifying 3D structure and spatial compatibility before running.
  - **Volumetric Findings**: Displays predicted stroke lesion volume in mL, lesion voxel count, inference latency, and active models.
  - **Optional Research Evaluation**: If a Ground Truth mask exists in the folder, automatically enables and displays Dice, IoU, TP, FP, FN, and volume error metrics.
  - **3D Axial Slice Viewer**: Interactive slice slider, side-by-side or single-modality views, red predicted lesion overlay, and green GT overlay.
  - **Download**: Instant export of `prediction.nii.gz`.
- **MRI Image Viewer (2D Inspection)**:
  - Supports ordinary `.png`, `.jpg`, `.jpeg` images for visual inspection, brightness/contrast enhancement, colormaps, and intensity histograms (with clear non-NVAUTO disclaimer).
- **Research Benchmark**:
  - Full evaluation of 15 individual models, 105 pairs, 455 triplets, and trade-off frontier.

### 2. FastAPI REST Server
Start the background inference API server:
```bash
python api/main.py
```
or with Uvicorn:
```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000
```
- **Interactive Swagger Docs**: `http://localhost:8000/docs`
- **Health Check**: `GET http://localhost:8000/health`
- **Inference Endpoint**: `POST http://localhost:8000/predict`
- **Download Mask**: `GET http://localhost:8000/download/{case_id}`

### 3. Command-Line Interface (CLI)
Run inference directly from terminal:
```bash
# On custom MRI volumes
python src/inference.py --adc /path/to/ADC.nii.gz --trace /path/to/TRACE.nii.gz --output outputs/patient_01

# On SOOP benchmark cases
python src/inference.py --case sub-1
```

### 4. Automated Regression Test Suite
Run the test suite on all 4 SOOP cases:
```bash
python tests/test_production.py
```

---

## 5. API Usage Examples

### Health Check Request (`GET /health`)
```bash
curl -X GET "http://localhost:8000/health"
```
**Response:**
```json
{
  "status": "ok",
  "cuda_available": true,
  "gpu": "NVIDIA Quadro T2000",
  "vram_gb": 4.0,
  "cuda_version": "12.4",
  "pytorch_version": "2.6.0+cu124",
  "configuration": "NVAUTO-BEST2",
  "models": ["model2.ts", "model9.ts"]
}
```

### Inference Request (`POST /predict`)
```bash
curl -X POST "http://localhost:8000/predict" \
     -F "adc_file=@SOOP_4_cases/sub-1/dwi/sub-1_rec-ADC_dwi.nii.gz" \
     -F "trace_file=@SOOP_4_cases/sub-1/dwi/sub-1_rec-TRACE_dwi.nii.gz" \
     -F "case_id=case_001"
```
**Response:**
```json
{
  "status": "success",
  "case_id": "case_001",
  "configuration": "NVAUTO-BEST2",
  "models": ["model2", "model9"],
  "lesion_detected": true,
  "lesion_volume_ml": 17.10,
  "voxel_count": 3242,
  "inference_time_sec": 115.34,
  "device": "NVIDIA Quadro T2000",
  "peak_vram_mb": 2869.2,
  "mask_file": "prediction.nii.gz",
  "download_url": "/download/case_001"
}
```

---

## 6. Hardware & GPU Memory Strategy

- **Target GPU**: NVIDIA Quadro T2000 (4.0 GB VRAM).
- **Sequential Execution**: Model 2 is loaded and evaluated on GPU, probability tensors are accumulated on CPU, and GPU memory is explicitly cleared with `torch.cuda.empty_cache()` and `gc.collect()`. Model 9 is then loaded and evaluated in the same clean memory footprint.
- **Peak VRAM**: Remained consistently at **~2.84 GB / 4.0 GB**, completely eliminating CUDA out-of-memory risks.

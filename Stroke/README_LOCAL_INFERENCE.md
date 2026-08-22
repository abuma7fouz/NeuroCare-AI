# DeepISLES NVAUTO Stroke Lesion Segmentation Pipeline

A native Python, GPU-accelerated local inference and benchmarking pipeline for ischemic stroke lesion segmentation using pretrained **NVAUTO (MONAI Auto3DSeg)** TorchScript models on real multi-modal MRI cases (**ISLES'22 / SOOP** dataset).

---

## 1. Hardware & System Setup

- **GPU**: NVIDIA Quadro T2000 (4 GB VRAM)
- **Driver**: NVIDIA Driver 582.16 (CUDA 13.0 capable)
- **PyTorch**: CUDA 12.8 / 13.0 compatible build (`torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128`)
- **Memory Strategy**: Sequential GPU execution with active `gc.collect()` and `torch.cuda.empty_cache()` to guarantee peak VRAM remains within 4 GB.

---

## 2. Directory Structure

```
Stroke/
├── SOOP_4_cases/
│   ├── sub-1/
│   ├── sub-10/
│   ├── sub-100/
│   └── sub-1000/
├── weights/
│   └── NVAUTO/ts/
│       ├── model0.ts ... model14.ts
├── src/
│   ├── config.py             # Paths and configurations
│   ├── validate_case.py      # Case metadata and physical space validation
│   ├── preprocessing/
│   │   ├── common.py         # Shared NIfTI I/O and affine checks
│   │   └── nvauto.py         # MONAI LoadImaged, Spacingd, NormalizeIntensityd
│   ├── models/
│   │   └── nvauto.py         # GPU SlidingWindow runner, probability caching, ensembling
│   ├── evaluation/
│   │   └── metrics.py        # Dice, IoU, TP, FP, FN, lesion volumes (mL)
│   ├── visualization/
│   │   └── viewer.py         # Axial slice rendering with overlays
│   ├── inference.py          # CLI single-case inference runner
│   ├── benchmark.py          # 15 models × 4 cases batch runner
│   └── ensemble_search.py    # Combinatorial 2-model & 3-model ensemble optimizer
├── results/
│   ├── benchmark/
│   │   ├── sub-1/ ... sub-1000/
│   │   ├── model_ranking.csv
│   │   ├── pair_ranking.csv
│   │   ├── triplet_ranking.csv
│   │   └── benchmark_summary.json
│   └── selected/
│       └── best_configuration.json
└── app.py                    # Streamlit Research & Evaluation UI
```

---

## 3. Preprocessing & Inference Contract

Faithfully adheres to official DeepISLES NVAUTO pipeline:
1. **Input**: Multi-channel `[ADC, TRACE/DWI]`
2. **Resampling**: `1.0 mm` isotropic via `Spacingd(mode=['bilinear'])`
3. **Normalization**: Per-channel z-score on nonzero voxels via `NormalizeIntensityd`
4. **Inferer**: `SlidingWindowInferer(roi_size=[192, 192, 128], overlap=0.625, mode='gaussian')`
5. **Inversion**: `Invertd` to restore native voxel resolution and physical orientation
6. **Ensembling**: Voxel-wise probability averaging across selected models followed by `argmax`

---

## 4. How to Run

### Step 1: Validate Case Data
```bash
python src/validate_case.py --case sub-1
```

### Step 2: Single Model / Ensemble Inference
```bash
# Run single model on GPU
python src/inference.py --case sub-1 --model model0

# Run specific 2-model or 3-model combination
python src/inference.py --case sub-1 --models 0,1,2

# Run full 15-model ensemble
python src/inference.py --case sub-1 --model ensemble
```

### Step 3: Run Full 15-Model Benchmark Across All 4 Cases
```bash
python src/benchmark.py --case all
```

### Step 4: Run Combinatorial Ensemble Search (Pairs & Triplets)
```bash
python src/ensemble_search.py
```

### Step 5: Launch Streamlit Research UI
```bash
streamlit run app.py
```

---

## 5. Output Files & Metrics

- **NIfTI Masks**: Saved in `results/benchmark/{case_id}/` (e.g. `model_00_mask.nii.gz`, `nvauto_ensemble_mask.nii.gz`, `best_3_model_mask.nii.gz`)
- **Rankings**: `results/benchmark/model_ranking.csv`, `pair_ranking.csv`, `triplet_ranking.csv`
- **Summary**: `results/benchmark/benchmark_summary.json`
- **Metrics Computed**:
  - **Dice** & **IoU (Jaccard)**
  - **TP**, **FP**, **FN** voxel counts
  - **Predicted & Ground Truth Lesion Volume (mL)**
  - **Absolute & Relative Volume Error**
  - **Inference Time (s)** & **Peak VRAM (MB)**

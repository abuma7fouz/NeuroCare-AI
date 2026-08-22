# 🧠 Alzheimer Longitudinal MRI Analyzer

A production-grade, modular longitudinal brain MRI analysis module based on **MONAI** and the **UNesT** (`wholeBrainSeg_Large_UNEST_segmentation`) whole-brain 133-structure segmentation architecture.

---

## 🎯 Clinical & Scientific Purpose

The purpose of this module is **longitudinal structural neuroimaging analysis**:
- Segment brain anatomy across 133 verified BrainCOLOR / Neuromorphometrics structures.
- Map segmentations back to **native patient space** for calibrated physical volume calculation.
- Track volume loss (atrophy) or expansion longitudinally across multiple visits (MR1, MR2, MR3... MR*N*).
- Spatially align longitudinal visits for visual comparison.
- Calculate structural percentage changes and annualized rates.

> [!IMPORTANT]
> **Scientific & Diagnostic Notice**:
> This module measures **structural MRI morphology changes**. It is **NOT** a standalone diagnostic classifier for Alzheimer's disease. Normal aging also causes brain volume changes. The system does not output "Alzheimer percentage" or automated diagnostic conclusions.

---

## 🔬 Processing Pipeline

```
              Native T1 MRI (Visit N)
                         │
                         ▼
             Validation & Quality Check
                         │
                         ▼
               MNI305 Affine Alignment
                         │
                         ▼
        UNesT 133-Class Inference (96x96x96 ROI)
                         │
                         ▼
             MNI305-Space Segmentation
                         │
                         ▼
        Inverse Transform (Nearest Neighbor)
                         │
                         ▼
             Native-Space Segmentation
                         │
                         ▼
    Native Physical Volumetry (Native Spacing)
                         │
      ┌──────────────────┴──────────────────┐
      ▼                                     ▼
Longitudinal Spatial Alignment        Longitudinal Progression
 (Rigid + Affine Registration)         (% Change & Annualized Rate)
      │                                     │
      └──────────────────┬──────────────────┘
                         ▼
             Patient History & Summary
```

---

## 📋 Verified 133-Label Neuroanatomical Mapping

The mapping is strictly derived from the official MONAI bundle (`metadata.json`):

### Primary Longitudinal Indicators:
* **Hippocampus**: Right (ID 16), Left (ID 17), Total (Left + Right)
* **Ventricular System**: 3rd Ventricle (1), 4th Ventricle (2), Inferior Lateral (18, 19), Lateral Ventricles (20, 21)
* **Whole Brain Tissue**: Explicit composite of 126 non-background, non-ventricular parenchyma labels

### Secondary Neuroanatomical ROIs:
* **Entorhinal Area**: Right (49), Left (50)
* **Parahippocampal Gyrus**: Right (97), Left (98)
* **Precuneus**: Right (95), Left (96)
* **Amygdala**: Right (5), Left (6)
* **Temporal Structures**: Superior (125, 126), Middle (83, 84), Inferior (61, 62), Temporal Pole (127, 128)

---

## 💻 Installation & Requirements

1. **Clone repository and enter directory**:
```bash
cd ALZHEIMER
```

2. **Install dependencies**:
```bash
pip install -r requirements.txt
```

3. **Verify model weights**:
Model weights are loaded from `weights/wholeBrainSeg_Large_UNEST_segmentation/models/model.pt`.
To re-download the bundle:
```bash
python -m monai.bundle download --name "wholeBrainSeg_Large_UNEST_segmentation" --bundle_dir "./weights"
```

---

## 🚀 Usage

### 1. Interactive Streamlit Application
```bash
streamlit run app.py
```
* **Modes**: Supports Single MRI, 2 visits, 3 visits, and *N* longitudinal visits.
* **Features**: Axial slice slider, Segmentation overlay with opacity slider, Volumetric summary cards, Trajectory curves (Plotly), and JSON history export.

### 2. Command-Line Interface (CLI)
```bash
# Analyze a patient folder containing longitudinal visits:
python -m src --patient OASIS_UNEST_DATA/OAS2_0001

# Analyze on GPU:
python -m src --patient OASIS_UNEST_DATA/OAS2_0002 --device cuda

# Analyze a single NIfTI/Analyze file:
python -m src --input OASIS_UNEST_DATA/OAS2_0001/MR1/original/T1.nifti.hdr
```

### 3. Run Test Suite
```bash
python -m pytest tests/test_alzheimer.py -v
```

---

## 📂 Output Structure

For every patient analysis, results are organized under `outputs/<patient_id>/`:
```
outputs/OAS2_0001/
│
├── MR1/
│   ├── preprocessing/
│   │   ├── mni305_registered.nii.gz
│   │   └── preprocessing_metadata.json
│   ├── segmentation/
│   │   ├── segmentation_mni305.nii.gz
│   │   ├── segmentation_native.nii.gz
│   │   └── segmentation_metadata.json
│   ├── measurements/
│   │   └── roi_volumes.json
│   └── visualization.png
│
├── MR2/
│   └── ...
│
├── registration/
│   └── MR1_to_MR2/
│       ├── aligned_mri.nii.gz
│       └── registration_metadata.json
│
├── patient_history.json
└── progression.json
```

# Model Output Schema Audit

## A. Stroke Model - Output Schema

**What is the return type of the main inference function?**
The main inference function `run_production_inference` returns a standard Python `Dict[str, Any]`.

**List all keys in the returned dictionary:**
- `status`
- `configuration`
- `models`
- `lesion_detected`
- `lesion_volume_ml`
- `voxel_count`
- `lesion_properties` (A nested dictionary containing volumetric and spatial stats like `components`, `bounding_box`, `center_of_mass_voxel`, etc.)
- `inference_time_sec`
- `device`
- `peak_vram_mb`
- `mask_file`
- `input_adc`
- `input_trace`
- `voxel_spacing_mm`
- `metrics` (Optional, included only if ground truth is provided: contains `dice`, `iou`, `tp`, `fp`, `fn`, `ground_truth_volume_ml`, `absolute_volume_error_ml`)
- `metadata_file`

**Which of these keys are explicitly required by the GUI?**
The Streamlit application (`Stroke/app.py`) explicitly accesses:
- `lesion_detected`
- `lesion_volume_ml`
- `voxel_count`
- `inference_time_sec`
- `models`
- `mask_file`
- `input_adc`
- `input_trace`
- `metrics` (and its sub-keys: `dice`, `iou`, `ground_truth_volume_ml`, `absolute_volume_error_ml`, `tp`, `fp`, `fn`)

## B. Hemorrhage Model - PatientAnalysisResult

**Hierarchy Diagram:**
```markdown
PatientAnalysisResult
├── patient_id: str
├── threshold: float
├── slice_results: List[SliceAnalysisResult]
├── series_predictions: Dict[str, bool]
├── raw_series_probabilities: Dict[str, float]
├── num_slices: int
├── ground_truth_positive_slices_count: int
├── predicted_positive_slices_count: int
├── suspicious_slice_numbers: List[int]
└── max_probabilities_per_type: Dict[str, float] (@property)
```

**List of properties (including `@property` getters):**
- `patient_id`
- `threshold`
- `slice_results`
- `series_predictions`
- `raw_series_probabilities`
- `num_slices`
- `ground_truth_positive_slices_count`
- `predicted_positive_slices_count`
- `suspicious_slice_numbers`
- `max_probabilities_per_type` (Compatibility `@property` replacing the missing static field)

**Which of these properties are explicitly accessed by the GUI?**
The GUI (`Hemorrhage/ct_head_hemorrhage_detection/app.py`) accesses:
- `patient_id`
- `threshold`
- `slice_results`
- `max_probabilities_per_type`
- `ground_truth_positive_slices_count`
- `predicted_positive_slices_count`
- `suspicious_slice_numbers`

## C. Hemorrhage Model - SliceAnalysisResult

**Hierarchy Diagram:**
```markdown
SliceAnalysisResult
├── patient_id: str
├── slice_number: int
├── raw_probabilities: Dict[str, float]
├── predictions: Dict[str, bool]
├── ground_truth: Optional[Dict[str, int]]
├── threshold: float
├── is_positive_predicted: bool
├── confidence: float
├── segmentation_heatmap: Optional[np.ndarray]
└── dominant_subtype_display: str (@property)
```

**List of properties:**
- `patient_id`
- `slice_number`
- `raw_probabilities` (Canonical format keys e.g., "any", "epidural")
- `predictions`
- `ground_truth`
- `threshold`
- `is_positive_predicted`
- `confidence`
- `segmentation_heatmap`
- `dominant_subtype_display` (Compatibility `@property`)

**How is `dominant_subtype_display` derived?**
It is a computed `@property` that examines `self.raw_probabilities`. It finds the specific hemorrhage subtype (excluding "any") that has the highest probability. If that max probability is below the `self.threshold`, it returns `"None"`. Otherwise, it maps the canonical key (e.g., `"intraparenchymal"`) to its display name (e.g., `"Intraparenchymal"`) using `LABEL_TO_DISPLAY`.

**Which of these properties are explicitly accessed by the GUI?**
The GUI accesses:
- `slice_number`
- `raw_probabilities`
- `ground_truth`
- `is_positive_predicted`
- `confidence`
- `dominant_subtype_display`
- `segmentation_heatmap`

## D. Alzheimer Model - PatientAnalysis

**Hierarchy Diagram:**
```markdown
PatientAnalysis
├── patient_id: str
├── visit_results: List[VisitResult]
├── progression: Optional[ProgressionAnalysis]
├── history: Optional[PatientHistory]
├── registration_results: Dict[str, dict]
├── output_dir: Optional[str]
└── elapsed_seconds: float
```

**List of fields:**
- `patient_id`
- `visit_results`
- `progression`
- `history`
- `registration_results`
- `output_dir`
- `elapsed_seconds`

**Explicit GUI accesses:**
- `patient_id`
- `visit_results`
- `progression`
- `history`
- `elapsed_seconds`

## E. Alzheimer Model - VisitResult

**Hierarchy Diagram:**
```markdown
VisitResult
├── visit_id: str
├── visit_number: int
├── mri: MRIImage
├── mri_path: str
├── preview_path: Optional[str]
├── mni305_registered_path: Optional[str]
├── mni305_data: Optional[np.ndarray]
├── mni305_affine: Optional[np.ndarray]
├── segmentation_mni305: Optional[np.ndarray]
├── segmentation_mni305_path: Optional[str]
├── segmentation_native_raw: Optional[np.ndarray]
├── segmentation_native_raw_path: Optional[str]
├── segmentation_native_validated: Optional[np.ndarray]
├── segmentation_native_validated_path: Optional[str]
├── segmentation_native: Optional[np.ndarray]
├── segmentation_native_path: Optional[str]
├── segmentation_metadata: Optional[dict]
├── quality_report: Optional[dict]
├── extraction: Optional[ExtractionResult]
├── volumes: Optional[VisitVolumes]
└── visualization_path: Optional[str]
```

**List of fields:**
`visit_id`, `visit_number`, `mri`, `mri_path`, `preview_path`, `mni305_registered_path`, `mni305_data`, `mni305_affine`, `segmentation_mni305`, `segmentation_mni305_path`, `segmentation_native_raw`, `segmentation_native_raw_path`, `segmentation_native_validated`, `segmentation_native_validated_path`, `segmentation_native`, `segmentation_native_path`, `segmentation_metadata`, `quality_report`, `extraction`, `volumes`, `visualization_path`.

## F. Alzheimer Model - ProgressionAnalysis

**Hierarchy Diagram:**
```markdown
ProgressionAnalysis
├── patient_id: str
├── num_visits: int
├── consecutive_pairs: List[ProgressionPair]
├── first_to_last: Optional[ProgressionPair]
├── trajectory_has_unstable_visits: bool
└── reversal_warnings: List[str]
```

**List of fields:**
`patient_id`, `num_visits`, `consecutive_pairs`, `first_to_last`, `trajectory_has_unstable_visits`, `reversal_warnings`.

## G. Alzheimer Model - PatientHistory

**Hierarchy Diagram:**
```markdown
PatientHistory
├── patient_id: str
├── num_visits: int
├── analysis_timestamp: str
├── model_name: str
├── model_version: str
├── measurement_space: str
├── visits: List[dict]
├── progression: List[dict]
├── first_to_last: Optional[dict]
└── disclaimer: str
```

**List of fields:**
`patient_id`, `num_visits`, `analysis_timestamp`, `model_name`, `model_version`, `measurement_space`, `visits`, `progression`, `first_to_last`, `disclaimer`.

## H. Alzheimer Model - Volumes (VisitVolumes & VolumeResult)

**Hierarchy Diagram:**
```markdown
VisitVolumes
├── visit_id: str
├── voxel_spacing: Tuple[float, float, float]
├── voxel_volume_mm3: float
├── measurement_space: str
├── hippocampus: VolumeResult
├── ventricles: VolumeResult
├── whole_brain: VolumeResult
├── secondary_rois: Dict[str, VolumeResult]
└── all_label_volumes: Dict[int, float]

VolumeResult
├── name: str
├── voxel_count: int
├── volume_mm3: float
├── volume_ml: float
└── components: Dict[str, dict]
```

**List of fields:**
*VisitVolumes*: `visit_id`, `voxel_spacing`, `voxel_volume_mm3`, `measurement_space`, `hippocampus`, `ventricles`, `whole_brain`, `secondary_rois`, `all_label_volumes`.
*VolumeResult*: `name`, `voxel_count`, `volume_mm3`, `volume_ml`, `components`.

## I. Serialization Methods

- **Stroke**: Returns a native Python `Dict[str, Any]` which is directly serialized using standard `json.dump()`.
- **Hemorrhage**: Uses a custom `export_patient_json(patient_result, output_path)` utility that converts the `PatientAnalysisResult` dataclass to a dictionary representation and saves it via `json.dump()`.
- **Alzheimer**: Uses explicit helper serialization functions: `volumes_to_dict`, `progression_pair_to_dict`, `progression_to_dict`, and constructs a structured dict in `save_patient_history()` to write to `json.dump()`.

## J. Sample JSON Payloads

### Stroke JSON Sample
```json
{
  "status": "success",
  "configuration": "NVAUTO-BEST2",
  "models": [
    "model2",
    "model9"
  ],
  "lesion_detected": true,
  "lesion_volume_ml": 58.747,
  "voxel_count": 58747,
  "inference_time_sec": 1.76,
  "device": "NVIDIA GeForce RTX 4070 Laptop GPU",
  "mask_file": "d:\\Assignments\\visoin_Elmolok\\outputs\\P001\\prediction.nii.gz"
}
```

### Hemorrhage JSON Sample
```json
{
  "patient_id": "P002",
  "threshold": 0.5,
  "num_slices": 35,
  "series_predictions": {
    "any": true,
    "epidural": false,
    "intraparenchymal": false,
    "intraventricular": false,
    "subarachnoid": true,
    "subdural": false
  },
  "raw_series_probabilities": {
    "any": 0.8170889616012573,
    "epidural": 0.0076891048811376095,
    "intraparenchymal": 0.4431936740875244,
    "intraventricular": 0.170940563082695,
    "subarachnoid": 0.7061768770217896,
    "subdural": 0.23190470039844513
  }
}
```

### Alzheimer JSON Sample
```json
{
  "patient_id": "P001",
  "num_visits": 2,
  "analysis_timestamp": "2026-08-20T08:39:37.381486",
  "model": "wholeBrainSeg_Large_UNEST_segmentation",
  "model_version": "0.2.7",
  "measurement_space": "native",
  "visits": [
    {
      "visit_id": "MR1",
      "voxel_spacing_mm": [
        1.0,
        1.0,
        1.0
      ],
      "voxel_volume_mm3": 1.0,
      "measurement_space": "native",
      "hippocampus": {
        "name": "Hippocampus",
        "voxel_count": 6927,
        "volume_mm3": 6927.0,
        "volume_ml": 6.927
      }
    }
  ]
}
```

from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field

# Alzheimer Schemas
class ProgressionPair(BaseModel):
    from_visit: Optional[str] = None
    to_visit: Optional[str] = None
    interval_years: Optional[float] = None
    hippocampus_change_percent: Optional[float] = None
    ventricles_change_percent: Optional[float] = None
    whole_brain_change_percent: Optional[float] = None
    structural_deterioration_percent: Optional[float] = None
    structural_deterioration_level: Optional[str] = None
    qc_status: Optional[str] = None
    review_required: Optional[bool] = None
    review_reasons: Optional[List[str]] = None

class AlzheimerProgression(BaseModel):
    consecutive_pairs: List[ProgressionPair] = []
    first_to_last: Optional[ProgressionPair] = None
    trajectory_has_unstable_visits: bool = False
    reversal_warnings: List[str] = []

class AlzheimerVolumes(BaseModel):
    hippocampus_ml: Optional[float] = None
    ventricles_ml: Optional[float] = None
    whole_brain_ml: Optional[float] = None
    secondary_rois: Dict[str, float] = {}

class AlzheimerSummary(BaseModel):
    available: bool = False
    patient_id: Optional[str] = None
    num_visits: Optional[int] = None
    current_visit: Optional[str] = None
    historical_visits: List[str] = []
    current_volumes: Optional[AlzheimerVolumes] = None
    progression: Optional[AlzheimerProgression] = None
    quality_info: Optional[Dict[str, Any]] = None

# Stroke Schemas
class LesionBoundingBox(BaseModel):
    x_min: int
    x_max: int
    y_min: int
    y_max: int
    z_min: int
    z_max: int

class LesionComponent(BaseModel):
    id: int
    voxel_count: int
    volume_ml: float

class LesionProperties(BaseModel):
    lesion_detected: bool = False
    voxel_count: int = 0
    voxel_spacing_mm: Optional[List[float]] = None
    voxel_volume_mm3: Optional[float] = None
    lesion_volume_ml: Optional[float] = None
    lesion_volume_cm3: Optional[float] = None
    num_lesion_components: Optional[int] = None
    affected_slices_z: List[int] = []
    affected_slice_count: Optional[int] = None
    bounding_box: Optional[LesionBoundingBox] = None
    center_of_mass_voxel: Optional[List[float]] = None
    components: List[LesionComponent] = []

class StrokeSummary(BaseModel):
    available: bool = False
    status: Optional[str] = None
    lesion_detected: Optional[bool] = None
    lesion_volume_ml: Optional[float] = None
    voxel_count: Optional[int] = None
    lesion_properties: Optional[LesionProperties] = None
    inference_time_sec: Optional[float] = None
    device: Optional[str] = None
    peak_vram_mb: Optional[float] = None
    mask_file: Optional[str] = None
    input_adc: Optional[str] = None
    input_trace: Optional[str] = None
    voxel_spacing_mm: Optional[List[float]] = None
    metrics: Optional[Dict[str, Any]] = None
    metadata_file: Optional[str] = None

# Hemorrhage Schemas
class SliceResultItem(BaseModel):
    slice_number: int
    raw_probabilities: Dict[str, float] = {}
    predictions: Dict[str, float] = {}
    ground_truth: Optional[Dict[str, Any]] = None
    threshold: float = 0.5
    is_positive_predicted: bool = False
    confidence: Optional[float] = None
    dominant_subtype_display: Optional[str] = None

class HemorrhageSummary(BaseModel):
    available: bool = False
    patient_id: Optional[str] = None
    threshold: Optional[float] = 0.5
    num_slices: Optional[int] = None
    ground_truth_positive_slices_count: Optional[int] = None
    predicted_positive_slices_count: Optional[int] = None
    suspicious_slice_numbers: List[int] = []
    series_predictions: Optional[Dict[str, bool]] = None
    raw_series_probabilities: Optional[Dict[str, float]] = None
    max_probabilities_per_type: Optional[Dict[str, float]] = None
    slice_results: List[SliceResultItem] = []

# Unified Result
class ExecutionLogItem(BaseModel):
    model: str
    start_time: str
    input_path: Optional[str] = None
    status: str
    error: Optional[str] = None
    end_time: Optional[str] = None
    duration: Optional[float] = None

class UnifiedPatientResult(BaseModel):
    patient_id: str
    execution_timestamp: str
    execution_plan: Dict[str, bool]
    model_results: Dict[str, Any]
    normalized_summary: Dict[str, Any]
    provenance: Dict[str, Any]
    system_metadata: Dict[str, Any]
    execution_log: List[ExecutionLogItem] = []

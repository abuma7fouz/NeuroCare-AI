from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field

class MetricDelta(BaseModel):
    metric_name: str
    previous_value: Optional[float] = None
    current_value: Optional[float] = None
    change_value: Optional[float] = None
    change_percent: Optional[float] = None
    unit: str = "mL"
    status: str = "evaluated"  # increased | decreased | stable | first_available | unavailable
    interpretation: Optional[str] = None

class AlzheimerComparison(BaseModel):
    previous_available: bool
    current_available: bool
    comparison_status: str  # compared | first_available | not_run
    previous_visit_name: Optional[str] = None
    current_visit_name: Optional[str] = None
    metrics: Dict[str, MetricDelta] = {}
    trajectory_assessment: Optional[str] = None
    warnings: List[str] = []
    clinical_summary: str

class StrokeComparison(BaseModel):
    previous_available: bool
    current_available: bool
    comparison_status: str  # compared | first_available | not_run
    lesion_detected_previous: Optional[bool] = None
    lesion_detected_current: Optional[bool] = None
    volume_delta: Optional[MetricDelta] = None
    voxel_count_previous: Optional[int] = None
    voxel_count_current: Optional[int] = None
    components_previous: Optional[int] = None
    components_current: Optional[int] = None
    affected_slices_previous: List[int] = []
    affected_slices_current: List[int] = []
    warnings: List[str] = []
    clinical_summary: str

class SubtypeProbabilityComparison(BaseModel):
    subtype: str
    previous_probability: Optional[float] = None
    current_probability: Optional[float] = None
    change_percent: Optional[float] = None
    is_positive_previous: Optional[bool] = None
    is_positive_current: Optional[bool] = None

class HemorrhageComparison(BaseModel):
    previous_available: bool
    current_available: bool
    comparison_status: str  # compared | first_available | not_run
    positive_slices_previous: Optional[int] = None
    positive_slices_current: Optional[int] = None
    total_slices_previous: Optional[int] = None
    total_slices_current: Optional[int] = None
    dominant_subtype_previous: Optional[str] = None
    dominant_subtype_current: Optional[str] = None
    dominant_confidence_previous: Optional[float] = None
    dominant_confidence_current: Optional[float] = None
    subtype_comparisons: List[SubtypeProbabilityComparison] = []
    warnings: List[str] = []
    clinical_summary: str

class ComparisonResult(BaseModel):
    patient_id: str
    previous_visit_id: Optional[str] = "initial_baseline"
    current_visit_id: str
    generated_at: str
    model_comparisons: Dict[str, Any] = {}  # alzheimer, stroke, hemorrhage
    overall_comparison_summary: str
    clinical_change_category: str  # STABLE | PROGRESSION | REGRESSION | ACUTE_EXPANSION | INITIAL_BASELINE
    comparison_metadata: Dict[str, Any] = {
        "engine": "NeuroAI-ComparisonEngine-v1.0",
        "zero_re_inference_verified": True
    }

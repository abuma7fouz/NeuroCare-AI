from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field
from backend.schemas.results import UnifiedPatientResult
from backend.schemas.comparison import ComparisonResult

class VisitMetadata(BaseModel):
    visit_id: str
    patient_id: str
    date: str
    reason_for_visit: str
    current_symptoms: Optional[str] = None
    clinical_notes: Optional[str] = None
    detected_studies: List[str] = []
    models_to_run: List[str] = []
    status: str = "created"  # created | ready | running | completed | failed
    created_at: str

class NewVisitRequest(BaseModel):
    patient_id: str
    reason_for_visit: str = "Current consultation scan"
    current_symptoms: Optional[str] = None
    clinical_notes: Optional[str] = None
    uploaded_files: List[str] = []
    demo_sample_template: Optional[str] = None

class StudyDetectionResponse(BaseModel):
    detected_studies: List[str]
    friendly_summary: str
    analyses_required_count: int
    study_details: Dict[str, Dict[str, Any]]
    validation_status: str  # VALID | NEEDS_TRACE | NEEDS_IMG | INCOMPLETE
    ready_to_analyze: bool = True
    missing_requirement: Optional[str] = None
    action_prompt: Optional[str] = None

class VisitSummary(BaseModel):
    visit_id: str
    date: str
    reason_for_visit: str
    current_symptoms: Optional[str] = None
    detected_studies: List[str] = []
    has_results: bool = False
    has_comparison: bool = False
    status: str = "completed"

class VisitDetailResponse(BaseModel):
    visit_id: str
    patient_id: str
    metadata: VisitMetadata
    current_result: Optional[UnifiedPatientResult] = None
    previous_result: Optional[UnifiedPatientResult] = None
    comparison: Optional[ComparisonResult] = None
    llm_explanation: Optional[Dict[str, Any]] = None

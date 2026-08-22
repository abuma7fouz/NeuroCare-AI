from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field

class ProvenanceItem(BaseModel):
    dataset: Optional[str] = None
    source_case: Optional[str] = None
    source_visit: Optional[str] = None

class PatientProvenance(BaseModel):
    alzheimer_current: Optional[ProvenanceItem] = None
    alzheimer_history: Optional[List[ProvenanceItem]] = None
    stroke_current: Optional[ProvenanceItem] = None
    hemorrhage_current: Optional[ProvenanceItem] = None

class PatientSummary(BaseModel):
    patient_id: str
    name: str
    age: int
    sex: str
    baseline: str
    acute_condition: str
    models_required: List[str]
    has_results: bool = False
    last_run_timestamp: Optional[str] = None
    acute_flag: bool = False

class PatientDetail(BaseModel):
    patient_id: str
    name: str
    age: int
    sex: str
    baseline: str
    acute_condition: str
    models_required: List[str]
    provenance: Dict[str, Any]
    input_status: Dict[str, bool]
    has_results: bool
    last_run_timestamp: Optional[str] = None

class CohortOverview(BaseModel):
    cohort_name: str
    total_patients: int
    created: str
    note: str
    patients: List[PatientSummary]
    summary_counts: Dict[str, int]

from typing import List, Dict, Any, Optional
from pydantic import BaseModel

class TimelineEntry(BaseModel):
    date: str
    event: str
    category: Optional[str] = "Clinical Event"

class PreviousAlzheimerAssessment(BaseModel):
    available: bool = False
    raw_text: Optional[str] = None
    historical_visits: List[str] = []
    summary_findings: Optional[str] = None

class MedicalDocumentItem(BaseModel):
    filename: str
    title: str
    document_type: str
    content: str
    file_size_bytes: Optional[int] = None

class PatientHistoryResponse(BaseModel):
    patient_id: str
    name: str
    synthetic: bool = True
    synthetic_mrn: Optional[str] = None
    age: Optional[int] = None
    sex: Optional[str] = None
    baseline_condition: Optional[str] = None
    timeline: List[TimelineEntry] = []
    medical_history_text: Optional[str] = None
    medication_history_text: Optional[str] = None
    previous_alzheimer_assessment: Optional[str] = None
    previous_stroke_history: Optional[str] = None
    previous_imaging_records: List[Dict[str, Any]] = []
    medical_documents: List[MedicalDocumentItem] = []

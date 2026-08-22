from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field

class NewPatientCreateRequest(BaseModel):
    name: str
    age: int
    sex: str
    date_of_birth: Optional[str] = None
    patient_id: Optional[str] = None
    synthetic_mrn: Optional[str] = None
    city: Optional[str] = "Cairo"
    address: Optional[str] = None
    phone: Optional[str] = None
    emergency_contact: Optional[Dict[str, str]] = None
    
    # Medical information
    known_conditions: Optional[str] = None
    symptoms: Optional[str] = None
    reason_for_visit: Optional[str] = None
    clinical_notes: Optional[str] = None
    medications: Optional[str] = None
    allergies: Optional[str] = None
    baseline_condition: Optional[str] = "None"
    acute_condition: Optional[str] = "none"
    
    # Studies / Models selection
    models_required: List[str] = Field(default_factory=lambda: ["alzheimer"])
    demo_sample_template: Optional[str] = None  # e.g., "P001", "P002", etc. to populate sample study scans

class InputValidationRequest(BaseModel):
    study_type: str  # alzheimer | stroke | hemorrhage
    filenames: List[str] = []

class InputValidationResponse(BaseModel):
    valid: bool
    study_type: str
    missing_requirements: List[str] = []
    friendly_message: str
    details: Dict[str, Any] = {}

class NewVisitCreateRequest(BaseModel):
    patient_id: str
    visit_title: Optional[str] = "Current Consultation & Imaging"
    reason_for_visit: Optional[str] = None
    clinical_notes: Optional[str] = None
    models_to_run: List[str] = Field(default_factory=list)
    demo_sample_template: Optional[str] = None

class ChatMessage(BaseModel):
    role: str  # user | assistant | system
    content: str
    timestamp: Optional[str] = None

class ChatRequest(BaseModel):
    patient_id: str
    messages: List[ChatMessage]
    focus: Optional[str] = None

class ChatResponse(BaseModel):
    patient_id: str
    reply: str
    model: str
    sources: List[Dict[str, Any]] = Field(default_factory=list)
    evidence_used: List[str] = Field(default_factory=list)
    status: str = "grounded"  # grounded | insufficient_evidence | out_of_scope
    disclaimer: str = "AI-generated clinical decision support. Not a substitute for qualified medical judgment."


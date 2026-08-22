from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field

class LLMExplanationRequest(BaseModel):
    patient_id: str
    focus_areas: Optional[List[str]] = Field(default_factory=lambda: ["neurodegeneration", "acute_lesions", "recommendations"])
    rag_context: Optional[str] = Field(default=None, description="Placeholder for future RAG retrieved patient history context")
    custom_instructions: Optional[str] = None

class ClinicalImpression(BaseModel):
    condition: str
    severity: str  # Normal, Mild, Moderate, Severe, Critical
    finding_summary: str
    confidence_score: Optional[float] = None

class LLMExplanationResponse(BaseModel):
    patient_id: str
    generated_at: str
    provider: str
    model: str
    executive_summary: str
    radiological_findings: List[str]
    clinical_impressions: List[ClinicalImpression]
    acute_risk_stratification: str
    differential_diagnosis: List[str]
    urgent_recommendations: List[str]
    rag_status: str = "RAG_DISABLED_PHASE_3"
    raw_response: Optional[str] = None

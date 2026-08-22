from typing import List, Dict, Any, Optional
from pydantic import BaseModel

class PipelineRunRequest(BaseModel):
    patient_id: str
    models_override: Optional[List[str]] = None

class BatchRunRequest(BaseModel):
    patient_ids: Optional[List[str]] = None

class JobStatusResponse(BaseModel):
    job_id: str
    patient_id: str
    status: str  # pending, running, completed, failed
    current_model: Optional[str] = None
    progress_percentage: int = 0
    logs: List[str] = []
    start_time: Optional[str] = None
    end_time: Optional[str] = None
    error: Optional[str] = None

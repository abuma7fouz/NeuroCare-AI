from fastapi import APIRouter, HTTPException, Query
from typing import List, Dict, Any, Optional

from backend.schemas.patient import CohortOverview, PatientSummary, PatientDetail
from backend.schemas.results import UnifiedPatientResult
from backend.schemas.history import PatientHistoryResponse
from backend.schemas.new_patient import (
    NewPatientCreateRequest,
    InputValidationRequest,
    InputValidationResponse,
    NewVisitCreateRequest
)
from backend.services.orchestrator import orchestrator
from backend.services.history_service import history_service
from backend.config import settings

router = APIRouter(prefix="/patients", tags=["Patients"])

@router.get("", response_model=CohortOverview)
def list_patients(q: Optional[str] = Query(None, description="Search query by ID, name, or MRN")):
    manifest = orchestrator.get_manifest()
    patients_data = manifest.get("patients", {})
    
    patient_summaries: List[PatientSummary] = []
    
    counts = {
        "total": len(patients_data),
        "with_results": 0,
        "acute_stroke": 0,
        "acute_hemorrhage": 0,
        "alzheimer_tracking": 0
    }
    
    query = q.lower().strip() if q else None
    
    for pid, pdata in sorted(patients_data.items()):
        name = pdata.get("name", "Unknown")
        mrn = pdata.get("synthetic_mrn", "")
        
        # Filter if search query provided
        if query:
            if query not in pid.lower() and query not in name.lower() and query not in mrn.lower():
                continue
                
        result = orchestrator.get_patient_result(pid)
        has_results = result is not None
        last_run = result.get("execution_timestamp") if result else None
        
        if has_results:
            counts["with_results"] += 1
            
        acute_cond = pdata.get("acute_condition", "none")
        if acute_cond == "ischemic_stroke":
            counts["acute_stroke"] += 1
        elif acute_cond == "intracranial_hemorrhage":
            counts["acute_hemorrhage"] += 1
            
        if "alzheimer" in pdata.get("models_required", []):
            counts["alzheimer_tracking"] += 1
            
        patient_summaries.append(PatientSummary(
            patient_id=pid,
            name=name,
            age=pdata.get("age", 0),
            sex=pdata.get("sex", "Unknown"),
            baseline=pdata.get("baseline", "Unknown"),
            acute_condition=acute_cond,
            models_required=pdata.get("models_required", []),
            has_results=has_results,
            last_run_timestamp=last_run,
            acute_flag=acute_cond != "none"
        ))
        
    return CohortOverview(
        cohort_name=manifest.get("cohort_name", "Medical AI Synthetic Cohort"),
        total_patients=len(patient_summaries),
        created=manifest.get("created", "2026-08-20"),
        note=manifest.get("note", ""),
        patients=patient_summaries,
        summary_counts=counts
    )

@router.get("/{patient_id}", response_model=PatientDetail)
def get_patient(patient_id: str):
    manifest = orchestrator.get_manifest()
    patients_data = manifest.get("patients", {})
    
    if patient_id not in patients_data:
        raise HTTPException(status_code=404, detail=f"Patient {patient_id} not found in cohort")
        
    pdata = patients_data[patient_id]
    result = orchestrator.get_patient_result(patient_id)
    
    # Check directory existence
    patient_dir = settings.NEW_PATIENT_INPUTS_DIR / patient_id
    input_status = {
        "alzheimer_current": (patient_dir / "alzheimer_current").exists(),
        "stroke_current": (patient_dir / "stroke_current").exists(),
        "hemorrhage_current": (patient_dir / "hemorrhage_current").exists()
    }
    
    return PatientDetail(
        patient_id=patient_id,
        name=pdata.get("name", "Unknown"),
        age=pdata.get("age", 0),
        sex=pdata.get("sex", "Unknown"),
        baseline=pdata.get("baseline", "Unknown"),
        acute_condition=pdata.get("acute_condition", "none"),
        models_required=pdata.get("models_required", []),
        provenance=pdata.get("provenance", {}),
        input_status=input_status,
        has_results=result is not None,
        last_run_timestamp=result.get("execution_timestamp") if result else None
    )

@router.get("/{patient_id}/history", response_model=PatientHistoryResponse)
def get_patient_history(patient_id: str):
    manifest = orchestrator.get_manifest()
    patients_data = manifest.get("patients", {})
    if patient_id not in patients_data:
        raise HTTPException(status_code=404, detail=f"Patient {patient_id} not found in system")
    return history_service.get_patient_history(patient_id)

@router.get("/{patient_id}/results", response_model=UnifiedPatientResult)
def get_patient_results(patient_id: str):
    result = orchestrator.get_patient_result(patient_id)
    if not result:
        raise HTTPException(status_code=404, detail=f"No execution results found for patient {patient_id}")
    return result

@router.post("", response_model=Dict[str, Any])
def create_patient(req: NewPatientCreateRequest):
    try:
        new_pid = orchestrator.create_new_patient(req.dict())
        return {
            "status": "success",
            "patient_id": new_pid,
            "message": f"Patient {new_pid} successfully created and registered."
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/validate-inputs", response_model=InputValidationResponse)
def validate_inputs(req: InputValidationRequest):
    res = orchestrator.validate_inputs(req.study_type, req.filenames)
    return InputValidationResponse(**res)


from fastapi import APIRouter, HTTPException, Query, Body
from typing import List, Dict, Any, Optional

from backend.schemas.visit import (
    VisitMetadata,
    NewVisitRequest,
    VisitSummary,
    VisitDetailResponse,
    StudyDetectionResponse,
)
from backend.schemas.results import UnifiedPatientResult
from backend.schemas.comparison import ComparisonResult
from backend.services.visit_service import visit_service
from backend.services.orchestrator import orchestrator
from backend.services.comparison_service import comparison_service

router = APIRouter(prefix="/patients/{patient_id}/visits", tags=["Patient Visits"])

@router.get("", response_model=List[VisitSummary])
def list_visits(patient_id: str):
    try:
        visits = visit_service.list_patient_visits(patient_id)
        return visits
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("", response_model=VisitMetadata)
def create_visit(patient_id: str, req: NewVisitRequest):
    try:
        metadata = visit_service.create_new_visit(patient_id, req)
        return metadata
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/detect-studies", response_model=StudyDetectionResponse)
def detect_studies(patient_id: str, filenames: List[str] = Body(..., embed=True)):
    try:
        res = visit_service.detect_studies_from_files(filenames)
        return res
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/{visit_id}", response_model=VisitDetailResponse)
def get_visit_detail(patient_id: str, visit_id: str):
    detail = visit_service.get_visit_detail(patient_id, visit_id)
    if not detail:
        raise HTTPException(status_code=404, detail=f"Visit {visit_id} not found for patient {patient_id}")
    return detail

@router.post("/{visit_id}/analyze", response_model=Dict[str, Any])
def analyze_visit(patient_id: str, visit_id: str):
    try:
        job_id = orchestrator.run_visit_analysis_async(patient_id, visit_id)
        return {
            "status": "queued",
            "job_id": job_id,
            "patient_id": patient_id,
            "visit_id": visit_id,
            "message": f"Visit {visit_id} queued for automated analysis and comparison."
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/{visit_id}/comparison", response_model=ComparisonResult)
def get_visit_comparison(patient_id: str, visit_id: str):
    detail = visit_service.get_visit_detail(patient_id, visit_id)
    if not detail:
        raise HTTPException(status_code=404, detail=f"Visit {visit_id} not found")
        
    if detail.comparison:
        return detail.comparison
        
    # If not already computed, compute on the fly using stored results
    if detail.current_result:
        prev = detail.previous_result.dict() if detail.previous_result else None
        curr = detail.current_result.dict()
        comp = comparison_service.compare_patient_results(
            patient_id=patient_id,
            current_result=curr,
            previous_result=prev,
            current_visit_id=visit_id
        )
        return comp
        
    raise HTTPException(status_code=404, detail="No execution results or comparison available for this visit.")

@router.get("/{visit_id}/results", response_model=UnifiedPatientResult)
def get_visit_results(patient_id: str, visit_id: str):
    detail = visit_service.get_visit_detail(patient_id, visit_id)
    if not detail or not detail.current_result:
        raise HTTPException(status_code=404, detail=f"No results found for visit {visit_id}")
    return detail.current_result

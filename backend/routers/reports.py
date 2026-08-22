from fastapi import APIRouter, HTTPException, Response
from typing import Dict, Any

from backend.services.report_service import report_service
from backend.services.orchestrator import orchestrator
from backend.services.llm_service import llm_service

router = APIRouter(prefix="/reports", tags=["Reports"])

@router.get("/{patient_id}/html")
def get_html_report(patient_id: str):
    manifest = orchestrator.get_manifest()
    if patient_id not in manifest.get("patients", {}):
        raise HTTPException(status_code=404, detail=f"Patient {patient_id} not found in cohort")
        
    html_content = report_service.generate_html_report(patient_id)
    return Response(content=html_content, media_type="text/html")

@router.get("/{patient_id}/json")
def get_json_report(patient_id: str):
    manifest = orchestrator.get_manifest()
    if patient_id not in manifest.get("patients", {}):
        raise HTTPException(status_code=404, detail=f"Patient {patient_id} not found in cohort")
        
    pdata = manifest["patients"][patient_id]
    unified = orchestrator.get_patient_result(patient_id)
    llm = llm_service.get_cached_explanation(patient_id)
    
    return {
        "report_type": "Medical AI Diagnostic Report",
        "patient_id": patient_id,
        "patient_metadata": pdata,
        "unified_result": unified,
        "clinical_ai_explanation": llm.dict() if llm else None
    }

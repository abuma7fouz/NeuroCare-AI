from fastapi import APIRouter, HTTPException, Query
from typing import Dict, Any, Optional, List

from backend.schemas.llm import LLMExplanationRequest, LLMExplanationResponse
from backend.schemas.new_patient import ChatRequest, ChatResponse
from backend.llm.service import llm_report_service
from backend.services.orchestrator import orchestrator

router = APIRouter(prefix="/llm", tags=["LLM & Dual RAG Clinical Reports"])

@router.post("/analyze/{patient_id}/{visit_id}", response_model=Dict[str, Any])
async def analyze_with_rag_llm(patient_id: str, visit_id: str):
    """
    Triggers full AgentRouter (gpt-5.6-sol) report generation with dual RAG context
    (PATIENT_HISTORY with strict patient isolation + GUIDELINES).
    """
    try:
        report = await llm_report_service.generate_patient_report(patient_id=patient_id, visit_id=visit_id)
        return report
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/report/{patient_id}/{visit_id}", response_model=Dict[str, Any])
async def get_patient_visit_report(patient_id: str, visit_id: str = "baseline_initial"):
    try:
        report = await llm_report_service.generate_patient_report(patient_id=patient_id, visit_id=visit_id)
        return report
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/explain", response_model=Dict[str, Any])
async def generate_explanation(req: LLMExplanationRequest):
    try:
        report = await llm_report_service.generate_patient_report(
            patient_id=req.patient_id,
            visit_id="baseline_initial"
        )
        return report
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/explain/{patient_id}", response_model=Dict[str, Any])
async def get_explanation(patient_id: str):
    try:
        report = await llm_report_service.generate_patient_report(
            patient_id=patient_id,
            visit_id="baseline_initial"
        )
        return report
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/chat", response_model=ChatResponse)
async def chat_assistant(req: ChatRequest):
    try:
        messages_dict = [{"role": m.role, "content": m.content} for m in req.messages]
        res = await llm_report_service.chat_with_assistant(
            patient_id=req.patient_id,
            messages=messages_dict
        )
        return ChatResponse(
            patient_id=req.patient_id,
            reply=res["reply"],
            model=res["model"],
            sources=res.get("sources", []),
            evidence_used=res.get("evidence_used", []),
            status=res.get("status", "grounded"),
            disclaimer=res.get("disclaimer", "AI-generated clinical assistance based on authoritative evidence.")
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/debug/{patient_id}", response_model=Dict[str, Any])
def get_rag_debug_inspection(patient_id: str, q: str = Query(default="acute stroke and dementia assessment")):
    """
    Developer/Debug mode endpoint to inspect retrieved Patient History & Medical Guideline chunks
    with relevance scores. Never exposes API keys.
    """
    try:
        debug_data = llm_report_service.get_debug_rag(patient_id=patient_id, query=q)
        return debug_data
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

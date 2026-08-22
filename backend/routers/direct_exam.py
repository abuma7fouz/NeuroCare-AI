from fastapi import APIRouter, HTTPException, Body
from typing import Dict, Any, List, Optional
from pydantic import BaseModel

from backend.services.direct_exam_service import direct_exam_service

router = APIRouter(prefix="/direct-exam", tags=["Direct Walk-in Examination"])

class DirectExamAnalyzeRequest(BaseModel):
    name: Optional[str] = None
    age: Optional[int] = None
    sex: Optional[str] = "Unspecified"
    filenames: Optional[List[str]] = []
    selected_studies: Optional[List[str]] = []
    demo_preset: Optional[str] = None

class SaveDirectExamRequest(BaseModel):
    exam_id: str
    name: str
    age: int
    sex: str
    baseline: Optional[str] = "Direct Examination Baseline"

@router.post("/detect")
def detect_studies_for_direct_exam(filenames: List[str] = Body(..., embed=True)):
    try:
        res = direct_exam_service.detect_studies_from_files(filenames)
        return res
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/analyze", response_model=Dict[str, Any])
async def run_direct_examination(req: DirectExamAnalyzeRequest):
    try:
        report = await direct_exam_service.analyze_direct_study(
            name=req.name,
            age=req.age,
            sex=req.sex,
            filenames=req.filenames,
            selected_studies=req.selected_studies,
            demo_preset=req.demo_preset
        )
        return report
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/save-patient", response_model=Dict[str, Any])
def save_direct_exam_to_patient(req: SaveDirectExamRequest):
    try:
        res = direct_exam_service.save_patient_from_direct_exam(
            exam_id=req.exam_id,
            name=req.name,
            age=req.age,
            sex=req.sex,
            baseline=req.baseline
        )
        return res
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

from fastapi import APIRouter, HTTPException, Query, Response
from typing import Dict, Any, Optional

from backend.services.image_service import image_service

router = APIRouter(prefix="/imaging", tags=["Medical Imaging"])

@router.get("/{patient_id}/metadata/{modality}")
def get_imaging_metadata(patient_id: str, modality: str):
    mod = modality.lower()
    if mod == "alzheimer":
        meta = image_service.get_alzheimer_metadata(patient_id)
    elif mod == "stroke":
        meta = image_service.get_stroke_metadata(patient_id)
    elif mod == "hemorrhage":
        meta = image_service.get_hemorrhage_metadata(patient_id)
    else:
        raise HTTPException(status_code=400, detail=f"Unsupported modality: {modality}")
        
    if not meta.get("available", False):
        raise HTTPException(status_code=404, detail=f"Imaging for modality '{modality}' not available for patient {patient_id}")
        
    return meta

@router.get("/{patient_id}/render/alzheimer/{slice_idx}")
def render_alzheimer_slice(patient_id: str, slice_idx: int, overlay: Optional[str] = Query(None)):
    try:
        img_bytes = image_service.render_alzheimer_slice(patient_id, slice_idx, overlay=overlay)
        return Response(content=img_bytes, media_type="image/png")
    except Exception as e:
        raise HTTPException(status_code=404, detail=str(e))

@router.get("/{patient_id}/render/stroke/{slice_idx}")
def render_stroke_slice(
    patient_id: str,
    slice_idx: int,
    modality: str = Query("trace", description="trace or adc"),
    overlay: str = Query("prediction", description="prediction, ground_truth, all, none")
):
    try:
        img_bytes = image_service.render_stroke_slice(patient_id, slice_idx, modality_type=modality, overlay=overlay)
        return Response(content=img_bytes, media_type="image/png")
    except Exception as e:
        raise HTTPException(status_code=404, detail=str(e))

@router.get("/{patient_id}/render/hemorrhage/{slice_idx}")
def render_hemorrhage_slice(
    patient_id: str,
    slice_idx: int,
    window: str = Query("brain", description="brain or bone"),
    overlay: bool = Query(True, description="Overlay hemorrhage mask if present")
):
    try:
        img_bytes = image_service.render_hemorrhage_slice(patient_id, slice_idx, window=window, overlay=overlay)
        return Response(content=img_bytes, media_type="image/png")
    except Exception as e:
        raise HTTPException(status_code=404, detail=str(e))

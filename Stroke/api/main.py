"""
FastAPI REST API for Stroke MRI Lesion Segmentation.
Production Endpoint: NVAUTO-BEST2 (Model 2 + Model 9)
"""
import os
import sys
import uuid
import shutil
from pathlib import Path
from typing import Optional
import torch
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, status
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware

# Ensure project root is in sys.path
PROJECT_ROOT = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    PRODUCTION_CONFIG_NAME,
    PRODUCTION_MODEL_INDICES,
    PRODUCTION_MODEL_NAMES,
    PRODUCTION_METRICS,
    OUTPUTS_DIR,
)
from src.models.nvauto import get_gpu_info
from src.inference import run_production_inference

app = FastAPI(
    title="Stroke Lesion Analyzer API",
    description="Production-grade REST API for Ischemic Stroke MRI Lesion Segmentation using NVAUTO-BEST2 (Model 2 + Model 9).",
    version="1.0.0",
)

# Enable CORS for web clients
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", tags=["General"])
def root():
    """API welcome and configuration info."""
    return {
        "title": "Stroke Lesion Analyzer API",
        "description": "NVAUTO-based ischemic stroke lesion segmentation pipeline",
        "configuration": PRODUCTION_CONFIG_NAME,
        "models": PRODUCTION_MODEL_NAMES,
        "docs_url": "/docs",
        "health_url": "/health",
    }


@app.get("/health", tags=["System"])
def health_check():
    """System health check and GPU telemetry."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_info = get_gpu_info(device)
    return {
        "status": "ok",
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu": gpu_info["name"],
        "vram_gb": gpu_info["total_vram_gb"],
        "cuda_version": gpu_info["cuda_version"],
        "pytorch_version": gpu_info["pytorch_version"],
        "configuration": PRODUCTION_CONFIG_NAME,
        "models": PRODUCTION_MODEL_NAMES,
        "benchmark_reference": PRODUCTION_METRICS,
    }


@app.post("/predict", tags=["Inference"])
async def predict_stroke_lesion(
    adc_file: UploadFile = File(..., description="3D ADC NIfTI volume (.nii or .nii.gz)"),
    trace_file: UploadFile = File(..., description="3D TRACE / DWI NIfTI volume (.nii or .nii.gz)"),
    case_id: Optional[str] = Form(None, description="Optional custom identifier for the case"),
):
    """
    Run NVAUTO-BEST2 stroke lesion segmentation on uploaded ADC and TRACE/DWI volumes.

    Input Contract:
    - `adc_file`: Valid 3D ADC NIfTI volume (.nii or .nii.gz)
    - `trace_file`: Valid 3D TRACE/DWI NIfTI volume (.nii or .nii.gz)
    """
    # 1. Validate file extension names
    def check_ext(filename: str):
        fn = filename.lower()
        return fn.endswith(".nii") or fn.endswith(".nii.gz")

    if not check_ext(adc_file.filename):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid ADC file format: '{adc_file.filename}'. Must be a 3D NIfTI file (.nii or .nii.gz).",
        )
    if not check_ext(trace_file.filename):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid TRACE file format: '{trace_file.filename}'. Must be a 3D NIfTI file (.nii or .nii.gz).",
        )

    # 2. Setup isolated case working directory
    run_id = case_id if (case_id and case_id.strip()) else f"case_{uuid.uuid4().hex[:8]}"
    case_output_dir = OUTPUTS_DIR / run_id
    case_output_dir.mkdir(parents=True, exist_ok=True)

    adc_save_path = case_output_dir / f"input_ADC_{adc_file.filename}"
    trace_save_path = case_output_dir / f"input_TRACE_{trace_file.filename}"

    # 3. Stream uploads to disk
    try:
        with open(str(adc_save_path), "wb") as f:
            shutil.copyfileobj(adc_file.file, f)
        with open(str(trace_save_path), "wb") as f:
            shutil.copyfileobj(trace_file.file, f)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to save uploaded files: {str(e)}",
        )
    finally:
        await adc_file.close()
        await trace_file.close()

    # 4. Run Production Inference Service
    try:
        result = run_production_inference(
            adc_path=str(adc_save_path),
            trace_path=str(trace_save_path),
            output_dir=str(case_output_dir),
            output_mask_filename="prediction.nii.gz",
            model_indices=PRODUCTION_MODEL_INDICES,
            configuration_name=PRODUCTION_CONFIG_NAME,
            device_str="cuda" if torch.cuda.is_available() else "cpu",
            save_viz=False,
        )
    except ValueError as e:
        # Input validation / spatial incompatibility error
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Input validation error: {str(e)}",
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference execution failed: {str(e)}",
        )

    # 5. Build clean JSON response
    response_payload = {
        "status": "success",
        "case_id": run_id,
        "configuration": result["configuration"],
        "models": result["models"],
        "lesion_detected": result["lesion_detected"],
        "lesion_volume_ml": result["lesion_volume_ml"],
        "voxel_count": result["voxel_count"],
        "inference_time_sec": result["inference_time_sec"],
        "device": result["device"],
        "peak_vram_mb": result["peak_vram_mb"],
        "mask_file": "prediction.nii.gz",
        "download_url": f"/download/{run_id}",
    }

    return JSONResponse(content=response_payload)


@app.get("/download/{case_id}", tags=["Inference"])
def download_prediction_mask(case_id: str):
    """Download the generated 3D NIfTI stroke lesion segmentation mask."""
    mask_path = OUTPUTS_DIR / case_id / "prediction.nii.gz"
    if not mask_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Prediction mask for case '{case_id}' not found.",
        )
    return FileResponse(
        path=str(mask_path),
        media_type="application/gzip",
        filename=f"{case_id}_prediction.nii.gz",
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=False)

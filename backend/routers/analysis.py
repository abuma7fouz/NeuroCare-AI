import asyncio
import json
from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect
from typing import Dict, Any, List, Optional

from backend.schemas.analysis import PipelineRunRequest, BatchRunRequest, JobStatusResponse
from backend.services.orchestrator import orchestrator

router = APIRouter(prefix="/analysis", tags=["Analysis Pipeline"])

@router.post("/run/{patient_id}", response_model=Dict[str, Any])
def run_patient_analysis(patient_id: str, req: Optional[PipelineRunRequest] = None):
    models_override = req.models_override if req else None
    try:
        job_id = orchestrator.run_patient_async(patient_id, models_override=models_override)
        return {
            "status": "queued",
            "job_id": job_id,
            "patient_id": patient_id,
            "message": f"Pipeline queued for patient {patient_id}"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/run-all", response_model=Dict[str, Any])
def run_batch_analysis(req: Optional[BatchRunRequest] = None):
    manifest = orchestrator.get_manifest()
    pids = req.patient_ids if (req and req.patient_ids) else list(manifest.get("patients", {}).keys())
    
    job_ids = {}
    for pid in pids:
        jid = orchestrator.run_patient_async(pid)
        job_ids[pid] = jid
        
    return {
        "status": "batch_queued",
        "total_queued": len(pids),
        "jobs": job_ids
    }

@router.get("/status/{job_id}", response_model=JobStatusResponse)
def get_job_status(job_id: str):
    job = orchestrator.get_job_status(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    return JobStatusResponse(
        job_id=job["job_id"],
        patient_id=job["patient_id"],
        status=job["status"],
        current_model=job.get("current_model"),
        progress_percentage=job.get("progress_percentage", 0),
        logs=job.get("logs", []),
        start_time=job.get("start_time"),
        end_time=job.get("end_time"),
        error=job.get("error")
    )

@router.websocket("/ws/{job_id}")
async def websocket_job_stream(websocket: WebSocket, job_id: str):
    await websocket.accept()
    
    queue = asyncio.Queue()
    
    def on_update(job_data: Dict[str, Any]):
        try:
            queue.put_nowait(job_data)
        except Exception:
            pass
            
    orchestrator.subscribe_listener(job_id, on_update)
    
    # Send initial state
    initial_job = orchestrator.get_job_status(job_id)
    if initial_job:
        await websocket.send_json(initial_job)
        
    try:
        while True:
            # Wait for queue message or ping
            job_data = await queue.get()
            await websocket.send_json(job_data)
            if job_data.get("status") in ["completed", "failed"]:
                # Keep open briefly then break or stay connected
                pass
    except WebSocketDisconnect:
        pass
    finally:
        orchestrator.unsubscribe_listener(job_id, on_update)

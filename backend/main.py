import os
import sys
from pathlib import Path
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import settings
from backend.routers import patients, visits, analysis, imaging, llm, reports, direct_exam

app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description="Medical AI Clinical Web Platform for Neuroimaging Analysis (Alzheimer, Stroke, Hemorrhage)",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include Routers
app.include_router(patients.router, prefix=settings.API_PREFIX)
app.include_router(visits.router, prefix=settings.API_PREFIX)
app.include_router(analysis.router, prefix=settings.API_PREFIX)
app.include_router(imaging.router, prefix=settings.API_PREFIX)
app.include_router(llm.router, prefix=settings.API_PREFIX)
app.include_router(reports.router, prefix=settings.API_PREFIX)
app.include_router(direct_exam.router, prefix=settings.API_PREFIX)



@app.get("/")
def root():
    return {
        "status": "online",
        "platform": settings.PROJECT_NAME,
        "version": settings.VERSION,
        "docs": "/docs",
        "cohort_patients": 6,
        "automation_core": "Active",
        "models": ["Alzheimer (MRI T1)", "Stroke (DWI/ADC)", "Hemorrhage (CT)"]
    }

@app.get("/api/health")
def health_check():
    return {
        "status": "healthy",
        "inputs_dir": str(settings.NEW_PATIENT_INPUTS_DIR),
        "outputs_dir": str(settings.AUTOMATION_OUTPUTS_DIR),
        "manifest_loaded": settings.COHORT_MANIFEST_PATH.exists()
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=True)

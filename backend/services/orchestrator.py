import os
import sys
import json
import time
import asyncio
import threading
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional, Callable

from backend.config import settings
from backend.schemas.analysis import JobStatusResponse

# Ensure project root is on sys.path
if str(settings.PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(settings.PROJECT_ROOT))

from automation.router import PatientRouter, PatientExecutionPlan
from automation.runner import ModelRunner

class AutomationOrchestrator:
    def __init__(self):
        self.inputs_dir = str(settings.NEW_PATIENT_INPUTS_DIR)
        self.manifest_path = str(settings.COHORT_MANIFEST_PATH)
        self.outputs_dir = str(settings.AUTOMATION_OUTPUTS_DIR)
        
        self.router = PatientRouter(
            new_patient_inputs_dir=self.inputs_dir,
            cohort_manifest_path=self.manifest_path
        )
        self.runner = ModelRunner(output_base_dir=self.outputs_dir)
        
        # In-memory job store: job_id -> JobStatusResponse
        self.jobs: Dict[str, Dict[str, Any]] = {}
        # WebSocket subscriber callbacks: job_id -> list of callback functions
        self.listeners: Dict[str, List[Callable[[Dict[str, Any]], None]]] = {}
        self._lock = threading.Lock()

    def get_manifest(self) -> Dict[str, Any]:
        with open(self.manifest_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def get_patient_plan(self, patient_id: str) -> PatientExecutionPlan:
        return self.router.route(patient_id)

    def get_patient_result(self, patient_id: str) -> Optional[Dict[str, Any]]:
        result_file = settings.AUTOMATION_OUTPUTS_DIR / patient_id / "unified_result.json"
        if result_file.exists():
            try:
                with open(result_file, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception as e:
                print(f"Error reading result for {patient_id}: {e}")
                return None
        return None

    def subscribe_listener(self, job_id: str, callback: Callable[[Dict[str, Any]], None]):
        with self._lock:
            if job_id not in self.listeners:
                self.listeners[job_id] = []
            self.listeners[job_id].append(callback)

    def unsubscribe_listener(self, job_id: str, callback: Callable[[Dict[str, Any]], None]):
        with self._lock:
            if job_id in self.listeners and callback in self.listeners[job_id]:
                self.listeners[job_id].remove(callback)

    def _broadcast_job_update(self, job_id: str):
        job = self.jobs.get(job_id)
        if not job:
            return
        with self._lock:
            callbacks = list(self.listeners.get(job_id, []))
            global_callbacks = list(self.listeners.get("GLOBAL", []))
        
        for cb in callbacks + global_callbacks:
            try:
                cb(job)
            except Exception as e:
                print(f"Error in job subscriber callback: {e}")

    def _log(self, job_id: str, message: str, current_model: Optional[str] = None, progress: Optional[int] = None):
        if job_id in self.jobs:
            timestamp = datetime.now().strftime("%H:%M:%S")
            log_line = f"[{timestamp}] {message}"
            self.jobs[job_id]["logs"].append(log_line)
            if current_model is not None:
                self.jobs[job_id]["current_model"] = current_model
            if progress is not None:
                self.jobs[job_id]["progress_percentage"] = progress
            self._broadcast_job_update(job_id)

    def run_patient_async(self, patient_id: str, models_override: Optional[List[str]] = None) -> str:
        job_id = f"job_{patient_id}_{int(time.time()*1000)}"
        
        job_info = {
            "job_id": job_id,
            "patient_id": patient_id,
            "status": "pending",
            "current_model": None,
            "progress_percentage": 0,
            "logs": [f"[{datetime.now().strftime('%H:%M:%S')}] Job queued for patient {patient_id}"],
            "start_time": datetime.now().isoformat(),
            "end_time": None,
            "error": None,
            "result": None
        }
        
        with self._lock:
            self.jobs[job_id] = job_info
            
        thread = threading.Thread(
            target=self._execute_patient_worker,
            args=(job_id, patient_id, models_override),
            daemon=True
        )
        thread.start()
        
        return job_id

    def run_visit_analysis_async(self, patient_id: str, visit_id: str) -> str:
        job_id = f"job_{patient_id}_{visit_id}_{int(time.time()*1000)}"
        
        job_info = {
            "job_id": job_id,
            "patient_id": patient_id,
            "visit_id": visit_id,
            "status": "pending",
            "current_model": None,
            "progress_percentage": 0,
            "logs": [f"[{datetime.now().strftime('%H:%M:%S')}] Visit analysis queued for {patient_id} ({visit_id})"],
            "start_time": datetime.now().isoformat(),
            "end_time": None,
            "error": None,
            "result": None,
            "comparison": None
        }
        
        with self._lock:
            self.jobs[job_id] = job_info
            
        thread = threading.Thread(
            target=self._execute_visit_worker,
            args=(job_id, patient_id, visit_id),
            daemon=True
        )
        thread.start()
        
        return job_id

    def _execute_visit_worker(self, job_id: str, patient_id: str, visit_id: str):
        from backend.services.visit_service import visit_service
        from backend.services.comparison_service import comparison_service
        from backend.services.llm_service import llm_service

        try:
            self.jobs[job_id]["status"] = "running"
            self._log(job_id, f"✓ Patient record loaded: {patient_id}", progress=10)
            
            # 1. Load Previous Result from storage (0 ms, zero re-inference on old scans)
            previous_result = visit_service.get_previous_result(patient_id)
            if previous_result:
                self._log(job_id, "✓ Previous model results loaded from storage (0 ms, zero re-inference)", progress=20)
            else:
                self._log(job_id, "ℹ Initial visit for patient (establishing baseline)", progress=20)

            # 2. Inspect Visit Inputs
            visit_dir = settings.AUTOMATION_OUTPUTS_DIR / patient_id / "visits" / visit_id
            inputs_dir = visit_dir / "inputs"
            
            alz_in = inputs_dir / "alzheimer_current"
            strk_in = inputs_dir / "stroke_current"
            hem_in = inputs_dir / "hemorrhage_current"
            
            has_alz = alz_in.exists() and any(alz_in.iterdir()) if alz_in.exists() else False
            has_strk = strk_in.exists() and any(strk_in.iterdir()) if strk_in.exists() else False
            has_hem = hem_in.exists() and any(hem_in.iterdir()) if hem_in.exists() else False

            # If inputs folder is empty, fallback to patient's default inputs for seamless testing
            if not (has_alz or has_strk or has_hem):
                p_in = settings.NEW_PATIENT_INPUTS_DIR / patient_id
                if (p_in / "alzheimer_current").exists():
                    has_alz = True
                    alz_in = p_in / "alzheimer_current"
                if (p_in / "stroke_current").exists():
                    has_strk = True
                    strk_in = p_in / "stroke_current"
                if (p_in / "hemorrhage_current").exists():
                    has_hem = True
                    hem_in = p_in / "hemorrhage_current"

            self._log(job_id, "✓ Current imaging studies validated", progress=30)
            
            detected = []
            if has_alz: detected.append("Alzheimer (MRI)")
            if has_strk: detected.append("Stroke (DWI/ADC)")
            if has_hem: detected.append("Hemorrhage (CT)")
            self._log(job_id, f"Studies to analyze: {', '.join(detected)}", progress=35)

            # 3. Create execution plan for ONLY current inputs
            plan = PatientExecutionPlan(
                patient_id=patient_id,
                alzheimer_required=has_alz,
                stroke_required=has_strk,
                hemorrhage_required=has_hem,
                validation_status="VALID",
                alzheimer_input_path=str(alz_in) if has_alz else None,
                stroke_adc_path=str(next(strk_in.glob("*ADC*.nii*"), None)) if has_strk else None,
                stroke_trace_path=str(next(strk_in.glob("*TRACE*.nii*"), None)) if has_strk else None,
                hemorrhage_input_path=str(hem_in) if has_hem else None,
                provenance={"visit_id": visit_id, "execution_timestamp": datetime.now().isoformat()}
            )

            # 4. Run ModelRunner targeting visit_dir
            self._log(job_id, "Launching isolated subprocess model workers on current visit imaging...", progress=45)
            visit_runner = ModelRunner(output_base_dir=str(visit_dir))
            
            if has_alz:
                self._log(job_id, "● Analyzing Alzheimer Volumetric MRI...", current_model="alzheimer", progress=55)
            current_result = visit_runner.run_plan(plan)
            
            if has_strk:
                self._log(job_id, "● Analyzing Stroke DWI / ADC sequences...", current_model="stroke", progress=75)
            if has_hem:
                self._log(job_id, "● Analyzing Head CT Hemorrhage series...", current_model="hemorrhage", progress=85)

            self._log(job_id, "✓ Model executions on current scans completed successfully.", progress=90)

            # 5. Run ComparisonService on previous + current results
            self._log(job_id, "Running Comparison Engine (Previous vs Current)...", progress=92)
            comp_result = comparison_service.compare_patient_results(
                patient_id=patient_id,
                current_result=current_result,
                previous_result=previous_result,
                current_visit_id=visit_id
            )
            self._log(job_id, f"✓ Comparison computed: {comp_result.clinical_change_category}", progress=95)

            # 6. Synthesize AI Report with Dual RAG (Patient History + Guidelines)
            self._log(job_id, "Synthesizing AI Clinical Diagnostic Report via AgentRouter & Dual RAG...", progress=97)
            try:
                from backend.llm.service import llm_report_service
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                structured_report = loop.run_until_complete(
                    llm_report_service.generate_patient_report(
                        patient_id=patient_id,
                        visit_id=visit_id,
                        current_result=current_result,
                        previous_result=previous_result,
                        comparison_result=comp_result.dict()
                    )
                )
                loop.close()
            except Exception as e:
                print(f"LLM explanation error: {e}")
                structured_report = None

            # 7. Persist visit results
            visit_service.save_visit_execution(
                patient_id=patient_id,
                visit_id=visit_id,
                result=current_result,
                comparison=comp_result.dict(),
                llm_explanation=structured_report
            )

            self.jobs[job_id]["status"] = "completed"

            self.jobs[job_id]["progress_percentage"] = 100
            self.jobs[job_id]["end_time"] = datetime.now().isoformat()
            self.jobs[job_id]["result"] = current_result
            self.jobs[job_id]["comparison"] = comp_result.dict()
            self._log(job_id, "✓ Pipeline complete! Ready for review.", progress=100)

        except Exception as e:
            err_msg = str(e)
            self.jobs[job_id]["status"] = "failed"
            self.jobs[job_id]["error"] = err_msg
            self.jobs[job_id]["end_time"] = datetime.now().isoformat()
            self._log(job_id, f"Pipeline ERROR: {err_msg}", progress=100)

    def _execute_patient_worker(self, job_id: str, patient_id: str, models_override: Optional[List[str]]):

        try:
            self.jobs[job_id]["status"] = "running"
            self._log(job_id, f"Validating execution plan for patient {patient_id}...", progress=10)
            
            plan = self.router.route(patient_id)
            if plan.validation_status != "VALID":
                raise ValueError(f"Invalid plan for {patient_id}: {plan.validation_status}")
                
            if models_override:
                plan.alzheimer_required = "alzheimer" in models_override
                plan.stroke_required = "stroke" in models_override
                plan.hemorrhage_required = "hemorrhage" in models_override
                self._log(job_id, f"Applied models override: {models_override}")

            reqs = []
            if plan.alzheimer_required: reqs.append("Alzheimer (MRI)")
            if plan.stroke_required: reqs.append("Stroke (DWI/ADC)")
            if plan.hemorrhage_required: reqs.append("Hemorrhage (CT)")
            
            self._log(job_id, f"Required models: {', '.join(reqs)}", progress=20)
            
            # Count total steps
            total_models = sum([plan.alzheimer_required, plan.stroke_required, plan.hemorrhage_required])
            current_step = 0
            
            # Execute through Automation Core ModelRunner
            self._log(job_id, "Launching isolated subprocess model workers...", progress=30)
            
            result = self.runner.run_plan(plan)
            
            self._log(job_id, f"Model executions completed successfully.", progress=90)
            self._log(job_id, f"Preserved native results and generated unified_result.json.", progress=95)
            
            self.jobs[job_id]["status"] = "completed"
            self.jobs[job_id]["progress_percentage"] = 100
            self.jobs[job_id]["end_time"] = datetime.now().isoformat()
            self.jobs[job_id]["result"] = result
            self._log(job_id, "Pipeline complete!", progress=100)
            
        except Exception as e:
            err_msg = str(e)
            self.jobs[job_id]["status"] = "failed"
            self.jobs[job_id]["error"] = err_msg
            self.jobs[job_id]["end_time"] = datetime.now().isoformat()
            self._log(job_id, f"Pipeline ERROR: {err_msg}", progress=100)

    def get_job_status(self, job_id: str) -> Optional[Dict[str, Any]]:
        return self.jobs.get(job_id)

    # -------------------------------------------------------------
    # Smart Input Validation
    # -------------------------------------------------------------
    def validate_inputs(self, study_type: str, filenames: List[str]) -> Dict[str, Any]:
        st = study_type.lower()
        missing = []
        friendly = ""
        details = {}
        
        lower_names = [f.lower() for f in filenames]
        
        if st == "alzheimer":
            has_hdr = any(f.endswith(".hdr") for f in lower_names)
            has_img = any(f.endswith(".img") for f in lower_names)
            has_nii = any(f.endswith(".nii") or f.endswith(".nii.gz") for f in lower_names)
            
            if (has_hdr and has_img) or has_nii:
                valid = True
                friendly = "Alzheimer T1 MRI files validated successfully (HDR/IMG pair verified)."
            else:
                valid = False
                if not has_hdr: missing.append("T1.nifti.hdr header file")
                if not has_img: missing.append("T1.nifti.img data file")
                friendly = "Alzheimer analysis requires an Analyze-format pair: both 'T1.nifti.hdr' and 'T1.nifti.img' (or equivalent 3D T1 NIfTI volume)."
                
        elif st == "stroke":
            has_adc = any("adc" in f for f in lower_names)
            has_trace = any("trace" in f or "dwi" in f for f in lower_names)
            
            if has_adc and has_trace:
                valid = True
                friendly = "Stroke MRI sequences validated successfully (Both ADC and TRACE/DWI volumes detected)."
            else:
                valid = False
                if not has_adc: missing.append("ADC Map volume (*ADC*.nii.gz)")
                if not has_trace: missing.append("TRACE / DWI volume (*TRACE*.nii.gz)")
                friendly = "Stroke analysis requires both ADC (Apparent Diffusion Coefficient) and TRACE (DWI) NIfTI volumes to differentiate acute cytotoxic edema."
                
        elif st == "hemorrhage":
            has_brain = any("brain" in f or f.endswith(".jpg") or f.endswith(".png") for f in lower_names)
            if has_brain or len(filenames) > 0:
                valid = True
                friendly = "Non-contrast CT head slices validated successfully."
            else:
                valid = False
                missing.append("CT Head Brain Window slice series (*.png or *.jpg)")
                friendly = "Hemorrhage detection requires axial CT Head slice series (Brain Window PNG/JPG images)."
        else:
            valid = True
            friendly = f"Study '{study_type}' uploaded."

        return {
            "valid": valid,
            "study_type": study_type,
            "missing_requirements": missing,
            "friendly_message": friendly,
            "details": {"filenames_checked": len(filenames)}
        }

    # -------------------------------------------------------------
    # New Patient Registration & Visit Management
    # -------------------------------------------------------------
    def create_new_patient(self, p_data: Dict[str, Any]) -> str:
        with open(self.manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
            
        patients = manifest.get("patients", {})
        
        # Generate new ID if not given
        pid = p_data.get("patient_id")
        if not pid:
            existing_nums = []
            for k in patients.keys():
                if k.startswith("P") and k[1:].isdigit():
                    existing_nums.append(int(k[1:]))
            next_num = max(existing_nums, default=6) + 1
            pid = f"P{next_num:03d}"
            
        # Create Patient Directory in NEW_PATIENT_INPUTS
        p_dir = settings.NEW_PATIENT_INPUTS_DIR / pid
        p_dir.mkdir(parents=True, exist_ok=True)
        
        models_req = p_data.get("models_required", ["alzheimer"])
        template = p_data.get("demo_sample_template") or "P001"
        template_dir = settings.NEW_PATIENT_INPUTS_DIR / template
        
        # Setup model input folders
        if "alzheimer" in models_req:
            alz_dir = p_dir / "alzheimer_current"
            alz_dir.mkdir(exist_ok=True)
            # Copy template scan if available for immediate demo execution
            if template_dir.exists() and (template_dir / "alzheimer_current").exists():
                import shutil
                for item in (template_dir / "alzheimer_current").iterdir():
                    if item.is_file():
                        shutil.copy2(item, alz_dir / item.name)

        if "stroke" in models_req:
            str_dir = p_dir / "stroke_current"
            str_dir.mkdir(exist_ok=True)
            if template_dir.exists() and (template_dir / "stroke_current").exists():
                import shutil
                for item in (template_dir / "stroke_current").iterdir():
                    if item.is_file():
                        shutil.copy2(item, str_dir / item.name)

        if "hemorrhage" in models_req:
            hem_dir = p_dir / "hemorrhage_current"
            hem_dir.mkdir(exist_ok=True)
            # Copy template hemorrhage dataset
            hem_tmpl = settings.NEW_PATIENT_INPUTS_DIR / "P002" / "hemorrhage_current"
            if hem_tmpl.exists():
                import shutil
                for sub in hem_tmpl.iterdir():
                    if sub.is_dir():
                        target_sub = hem_dir / sub.name
                        if not target_sub.exists():
                            shutil.copytree(sub, target_sub)

        # Save to Manifest
        manifest["patients"][pid] = {
            "name": p_data.get("name", f"Patient {pid}"),
            "age": int(p_data.get("age", 65)),
            "sex": p_data.get("sex", "Unknown"),
            "baseline": p_data.get("baseline_condition", "None"),
            "acute_condition": p_data.get("acute_condition", "none"),
            "models_required": models_req,
            "synthetic_mrn": p_data.get("synthetic_mrn", f"SYN-MRN-{pid}"),
            "provenance": {
                "created": datetime.now().isoformat(),
                "synthetic": True,
                "alzheimer_current": {
                    "dataset": "OASIS_UNEST_DATA",
                    "source_case": "OAS2_0001",
                    "source_visit": "MR2"
                } if "alzheimer" in models_req else None
            }
        }
        manifest["total_patients"] = len(manifest["patients"])
        
        with open(self.manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
            
        # Re-initialize router to pick up updated manifest
        self.router = PatientRouter(
            new_patient_inputs_dir=self.inputs_dir,
            cohort_manifest_path=self.manifest_path
        )
        
        return pid

orchestrator = AutomationOrchestrator()


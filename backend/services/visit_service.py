import os
import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional

from backend.config import settings
from backend.schemas.visit import (
    VisitMetadata,
    NewVisitRequest,
    VisitSummary,
    VisitDetailResponse,
    StudyDetectionResponse,
)
from backend.schemas.results import UnifiedPatientResult
from backend.schemas.comparison import ComparisonResult

class PatientVisitService:
    def __init__(self):
        self.outputs_base_dir = settings.AUTOMATION_OUTPUTS_DIR
        self.inputs_base_dir = settings.NEW_PATIENT_INPUTS_DIR

    def get_patient_visits_dir(self, patient_id: str) -> Path:
        p_dir = self.outputs_base_dir / patient_id / "visits"
        p_dir.mkdir(parents=True, exist_ok=True)
        return p_dir

    def detect_studies_from_files(self, filenames: List[str]) -> StudyDetectionResponse:
        from backend.services.input_service import study_input_provider
        insp = study_input_provider.inspect_study(filenames)
        
        detected = insp.detected_studies
        details = {}
        for s in detected:
            if s == "alzheimer":
                details["alzheimer"] = {
                    "detected": True,
                    "study_type": "Brain MRI (T1)",
                    "analysis": "Brain volumetric analysis",
                    "matched_files": insp.matched_files.get("alzheimer", [])
                }
            elif s == "stroke":
                details["stroke"] = {
                    "detected": True,
                    "study_type": "Stroke MRI",
                    "analysis": "Acute ischemic stroke detection",
                    "matched_files": insp.matched_files.get("stroke", [])
                }
            elif s == "hemorrhage":
                details["hemorrhage"] = {
                    "detected": True,
                    "study_type": "Head CT",
                    "analysis": "Intracranial hemorrhage detection",
                    "matched_files": insp.matched_files.get("hemorrhage", [])
                }

        summary = insp.message
        status = "VALID" if insp.is_complete else "INCOMPLETE"

        return StudyDetectionResponse(
            detected_studies=detected,
            friendly_summary=summary,
            analyses_required_count=len(detected),
            study_details=details,
            validation_status=status,
            ready_to_analyze=insp.is_complete,
            missing_requirement=None,
            action_prompt=insp.action_prompt
        )


    def get_previous_result(self, patient_id: str) -> Optional[Dict[str, Any]]:
        """
        Loads the existing baseline/previous model results directly from storage.
        ZERO RE-INFERENCE ON OLD SCANS.
        """
        baseline_file = self.outputs_base_dir / patient_id / "unified_result.json"
        if baseline_file.exists():
            try:
                with open(baseline_file, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception as e:
                print(f"Error loading previous baseline for {patient_id}: {e}")
        return None

    def list_patient_visits(self, patient_id: str) -> List[VisitSummary]:
        visits: List[VisitSummary] = []
        
        # 1. Baseline / Initial Cohort Visit
        baseline_result = self.get_previous_result(patient_id)
        if baseline_result:
            norm = baseline_result.get("normalized_summary", {})
            studies = []
            if norm.get("alzheimer", {}).get("available"): studies.append("alzheimer")
            if norm.get("stroke", {}).get("available"): studies.append("stroke")
            if norm.get("hemorrhage", {}).get("available"): studies.append("hemorrhage")
            
            visits.append(VisitSummary(
                visit_id="baseline_initial",
                date=baseline_result.get("execution_timestamp", "2026-08-20")[:10],
                reason_for_visit="Baseline Neurological Evaluation",
                current_symptoms="Initial diagnostic intake",
                detected_studies=studies,
                has_results=True,
                has_comparison=False,
                status="completed"
            ))

        # 2. Subsequent Visits
        v_dir = self.outputs_base_dir / patient_id / "visits"
        if v_dir.exists():
            for sub_v in sorted(v_dir.iterdir(), reverse=True):
                if sub_v.is_dir():
                    meta_file = sub_v / "visit_metadata.json"
                    meta_data = {}
                    if meta_file.exists():
                        try:
                            with open(meta_file, "r", encoding="utf-8") as f:
                                meta_data = json.load(f)
                        except Exception:
                            pass
                            
                    res_exists = (sub_v / "unified_result.json").exists()
                    comp_exists = (sub_v / "comparison.json").exists()
                    
                    visits.append(VisitSummary(
                        visit_id=sub_v.name,
                        date=meta_data.get("date", "2026-08-20"),
                        reason_for_visit=meta_data.get("reason_for_visit", "Follow-up Consultation"),
                        current_symptoms=meta_data.get("current_symptoms"),
                        detected_studies=meta_data.get("detected_studies", []),
                        has_results=res_exists,
                        has_comparison=comp_exists,
                        status=meta_data.get("status", "completed" if res_exists else "created")
                    ))

        return visits

    def create_new_visit(self, patient_id: str, req: NewVisitRequest) -> VisitMetadata:
        visit_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        visit_id = f"visit_{visit_ts}"
        
        visit_dir = self.outputs_base_dir / patient_id / "visits" / visit_id
        visit_dir.mkdir(parents=True, exist_ok=True)
        
        inputs_dir = visit_dir / "inputs"
        inputs_dir.mkdir(exist_ok=True)
        
        # Populate template scans if requested or available for demo execution
        template_id = req.demo_sample_template or patient_id
        template_input_dir = self.inputs_base_dir / template_id
        
        detected_studies = []
        if template_input_dir.exists():
            # Check Alzheimer
            alz_src = template_input_dir / "alzheimer_current"
            if alz_src.exists():
                alz_dst = inputs_dir / "alzheimer_current"
                shutil.copytree(alz_src, alz_dst, dirs_exist_ok=True)
                detected_studies.append("alzheimer")
                
            # Check Stroke
            strk_src = template_input_dir / "stroke_current"
            if strk_src.exists():
                strk_dst = inputs_dir / "stroke_current"
                shutil.copytree(strk_src, strk_dst, dirs_exist_ok=True)
                detected_studies.append("stroke")
                
            # Check Hemorrhage
            hem_src = template_input_dir / "hemorrhage_current"
            if hem_src.exists():
                hem_dst = inputs_dir / "hemorrhage_current"
                shutil.copytree(hem_src, hem_dst, dirs_exist_ok=True)
                detected_studies.append("hemorrhage")

        # If custom filenames were supplied in request, detect from filenames
        if req.uploaded_files:
            det_res = self.detect_studies_from_files(req.uploaded_files)
            for s in det_res.detected_studies:
                if s not in detected_studies:
                    detected_studies.append(s)

        metadata = VisitMetadata(
            visit_id=visit_id,
            patient_id=patient_id,
            date=datetime.now().strftime("%Y-%m-%d"),
            reason_for_visit=req.reason_for_visit,
            current_symptoms=req.current_symptoms,
            clinical_notes=req.clinical_notes,
            detected_studies=detected_studies if detected_studies else ["alzheimer"],
            models_to_run=detected_studies if detected_studies else ["alzheimer"],
            status="ready",
            created_at=datetime.now().isoformat()
        )
        
        with open(visit_dir / "visit_metadata.json", "w", encoding="utf-8") as f:
            json.dump(metadata.dict(), f, indent=2)
            
        return metadata

    def get_visit_detail(self, patient_id: str, visit_id: str) -> Optional[VisitDetailResponse]:
        if visit_id in ["baseline", "initial", "baseline_initial"]:
            base_res = self.get_previous_result(patient_id)
            if not base_res:
                return None
            meta = VisitMetadata(
                visit_id="baseline_initial",
                patient_id=patient_id,
                date=base_res.get("execution_timestamp", "2026-08-20")[:10],
                reason_for_visit="Baseline Neurological Evaluation",
                current_symptoms="Initial diagnostic intake",
                detected_studies=["alzheimer"] if base_res.get("normalized_summary", {}).get("alzheimer", {}).get("available") else [],
                models_to_run=[],
                status="completed",
                created_at=base_res.get("execution_timestamp", "2026-08-20")
            )
            return VisitDetailResponse(
                visit_id="baseline_initial",
                patient_id=patient_id,
                metadata=meta,
                current_result=UnifiedPatientResult(**base_res),
                previous_result=None,
                comparison=None,
                llm_explanation=None
            )

        v_dir = self.outputs_base_dir / patient_id / "visits" / visit_id
        if not v_dir.exists():
            return None

        # Load metadata
        meta_file = v_dir / "visit_metadata.json"
        meta_dict = {}
        if meta_file.exists():
            with open(meta_file, "r", encoding="utf-8") as f:
                meta_dict = json.load(f)
        meta = VisitMetadata(**meta_dict) if meta_dict else VisitMetadata(
            visit_id=visit_id,
            patient_id=patient_id,
            date="2026-08-20",
            reason_for_visit="Follow-up",
            created_at="2026-08-20"
        )

        # Load current results
        curr_res = None
        curr_res_file = v_dir / "unified_result.json"
        if curr_res_file.exists():
            with open(curr_res_file, "r", encoding="utf-8") as f:
                curr_res = json.load(f)

        # Load comparison
        comp_res = None
        comp_file = v_dir / "comparison.json"
        if comp_file.exists():
            with open(comp_file, "r", encoding="utf-8") as f:
                comp_res = json.load(f)

        # Load previous baseline
        prev_res = self.get_previous_result(patient_id)

        # Load LLM explanation
        llm_exp = None
        llm_file = v_dir / "llm_explanation.json"
        if llm_file.exists():
            with open(llm_file, "r", encoding="utf-8") as f:
                llm_exp = json.load(f)

        return VisitDetailResponse(
            visit_id=visit_id,
            patient_id=patient_id,
            metadata=meta,
            current_result=UnifiedPatientResult(**curr_res) if curr_res else None,
            previous_result=UnifiedPatientResult(**prev_res) if prev_res else None,
            comparison=ComparisonResult(**comp_res) if comp_res else None,
            llm_explanation=llm_exp
        )

    def save_visit_execution(
        self,
        patient_id: str,
        visit_id: str,
        result: Dict[str, Any],
        comparison: Dict[str, Any],
        llm_explanation: Optional[Dict[str, Any]] = None
    ):
        v_dir = self.outputs_base_dir / patient_id / "visits" / visit_id
        v_dir.mkdir(parents=True, exist_ok=True)
        
        with open(v_dir / "unified_result.json", "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
            
        with open(v_dir / "comparison.json", "w", encoding="utf-8") as f:
            json.dump(comparison, f, indent=2)
            
        if llm_explanation:
            with open(v_dir / "llm_explanation.json", "w", encoding="utf-8") as f:
                json.dump(llm_explanation, f, indent=2)

        # Update metadata status
        meta_file = v_dir / "visit_metadata.json"
        if meta_file.exists():
            try:
                with open(meta_file, "r", encoding="utf-8") as f:
                    meta_dict = json.load(f)
                meta_dict["status"] = "completed"
                with open(meta_file, "w", encoding="utf-8") as f:
                    json.dump(meta_dict, f, indent=2)
            except Exception:
                pass

visit_service = PatientVisitService()

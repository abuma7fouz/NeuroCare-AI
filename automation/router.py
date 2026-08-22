import os
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, List, Dict, Any

@dataclass
class PatientExecutionPlan:
    patient_id: str
    alzheimer_required: bool = False
    stroke_required: bool = False
    hemorrhage_required: bool = False
    
    alzheimer_input_path: Optional[str] = None
    stroke_input_path: Optional[str] = None
    hemorrhage_input_path: Optional[str] = None
    
    provenance: Dict[str, Any] = field(default_factory=dict)
    validation_status: str = "PENDING"

class PatientRouter:
    def __init__(self, new_patient_inputs_dir: str, cohort_manifest_path: str):
        self.inputs_dir = Path(new_patient_inputs_dir)
        self.manifest_path = Path(cohort_manifest_path)
        
        with open(self.manifest_path, "r", encoding="utf-8") as f:
            self.manifest = json.load(f)
            
    def route(self, patient_id: str) -> PatientExecutionPlan:
        plan = PatientExecutionPlan(patient_id=patient_id)
        
        patient_dir = self.inputs_dir / patient_id
        if not patient_dir.exists():
            plan.validation_status = "INVALID: Patient directory not found"
            return plan
            
        patient_meta = self.manifest.get("patients", {}).get(patient_id)
        if not patient_meta:
            plan.validation_status = "INVALID: Patient not found in cohort manifest"
            return plan
            
        plan.provenance = patient_meta.get("provenance", {})
        
        alz_dir = patient_dir / "alzheimer_current"
        if alz_dir.exists() and alz_dir.is_dir():
            plan.alzheimer_required = True
            plan.alzheimer_input_path = str(alz_dir)
            
        stroke_dir = patient_dir / "stroke_current"
        if stroke_dir.exists() and stroke_dir.is_dir():
            plan.stroke_required = True
            plan.stroke_input_path = str(stroke_dir)
            
        hem_dir = patient_dir / "hemorrhage_current"
        if hem_dir.exists() and hem_dir.is_dir():
            plan.hemorrhage_required = True
            plan.hemorrhage_input_path = str(hem_dir)
            
        if not (plan.alzheimer_required or plan.stroke_required or plan.hemorrhage_required):
            plan.validation_status = "INVALID: No model inputs found"
            return plan
            
        plan.validation_status = "VALID"
        return plan

"""
Dataset Loader for the 6-Patient History Dataset.
Selectively loads useful clinical records while excluding duplicates and technical artifacts.
"""
import os
import json
from dataclasses import dataclass
from typing import List, Dict, Any, Optional


@dataclass
class LoadedDocument:
    patient_id: str
    patient_name: str
    source_file: str
    source_type: str
    file_path: str
    raw_content: str
    metadata: Dict[str, Any]


class PatientDatasetLoader:
    """Loads and filters clinical documents for all patients in the cohort."""

    SOURCE_TYPE_MAP = {
        "medical_history.txt": "medical_history",
        "clinical_timeline.txt": "clinical_timeline",
        "medication_history.txt": "medication_history",
        "previous_alzheimer_assessment.txt": "alzheimer_assessment",
        "previous_stroke_history.txt": "stroke_history",
        "previous_neurological_events.txt": "neurological_events",
        "patient_profile.json": "patient_profile"
    }

    def __init__(self, raw_data_dir: str = "../PATIENT_HISTORY", manifest_path: Optional[str] = None):
        self.raw_data_dir = os.path.abspath(raw_data_dir)
        self.manifest_path = manifest_path or os.path.join(self.raw_data_dir, "cohort_manifest.json")
        self.cohort_manifest = self._load_manifest()

    def _load_manifest(self) -> Dict[str, Any]:
        """Loads cohort_manifest.json if available."""
        if os.path.exists(self.manifest_path):
            with open(self.manifest_path, "r", encoding="utf-8") as f:
                return json.load(f)
        return {}

    def get_patient_info(self, patient_id: str) -> Dict[str, Any]:
        """Retrieves patient summary from manifest."""
        patients = self.cohort_manifest.get("patients", {})
        return patients.get(patient_id, {})

    def inspect_dataset(self) -> Dict[str, Any]:
        """Performs pre-ingestion audit of the dataset."""
        patient_dirs = [
            d for d in os.listdir(self.raw_data_dir)
            if os.path.isdir(os.path.join(self.raw_data_dir, d)) and d.startswith("P")
        ]
        patient_dirs.sort()

        audit_summary = {
            "dataset_root": self.raw_data_dir,
            "total_patients_found": len(patient_dirs),
            "patients": patient_dirs,
            "patient_file_counts": {},
            "skipped_directories": ["medical_documents (duplicate)", "previous_imaging (binary)"],
            "skipped_files": ["case_metadata.json (technical ML artifact)"]
        }

        for pid in patient_dirs:
            p_path = os.path.join(self.raw_data_dir, pid)
            files = [f for f in os.listdir(p_path) if os.path.isfile(os.path.join(p_path, f))]
            audit_summary["patient_file_counts"][pid] = files

        return audit_summary

    def load_all_patients(self) -> List[LoadedDocument]:
        """Selectively ingests clinical text and profile for each patient."""
        documents: List[LoadedDocument] = []
        patient_dirs = [
            d for d in os.listdir(self.raw_data_dir)
            if os.path.isdir(os.path.join(self.raw_data_dir, d)) and d.startswith("P")
        ]
        patient_dirs.sort()

        for patient_id in patient_dirs:
            patient_dir = os.path.join(self.raw_data_dir, patient_id)
            patient_info = self.get_patient_info(patient_id)
            patient_name = patient_info.get("name", f"Patient {patient_id}")

            # 1. Load patient_profile.json
            profile_path = os.path.join(patient_dir, "patient_profile.json")
            if os.path.exists(profile_path):
                with open(profile_path, "r", encoding="utf-8") as f:
                    profile_data = json.load(f)
                    patient_name = profile_data.get("name", patient_name)
                    
                    # Convert profile json into a readable clinical summary document
                    profile_text = (
                        f"PATIENT PROFILE: {patient_name} ({patient_id})\n"
                        f"Age: {profile_data.get('age')} | Sex: {profile_data.get('sex')} | DOB: {profile_data.get('date_of_birth')}\n"
                        f"MRN: {profile_data.get('mrn')} | City: {profile_data.get('city')} | Address: {profile_data.get('address')}\n"
                        f"Phone: {profile_data.get('phone')}\n"
                        f"Emergency Contact: {profile_data.get('emergency_contact', {}).get('name')} "
                        f"({profile_data.get('emergency_contact', {}).get('relation')}) - {profile_data.get('emergency_contact', {}).get('phone')}\n"
                        f"Baseline Condition: Alzheimer's Disease (Stage: {profile_data.get('baseline_condition', {}).get('stage')}, Diagnosed: {profile_data.get('baseline_condition', {}).get('diagnosis_year')})\n"
                        f"Current Acute Condition: {profile_data.get('current_acute_condition', {}).get('type')}"
                    )
                    if profile_data.get("current_acute_condition", {}).get("onset"):
                        profile_text += f" (Onset: {profile_data.get('current_acute_condition', {}).get('onset')})"
                    if profile_data.get("current_acute_condition", {}).get("hemorrhage_types"):
                        profile_text += f" | Types: {', '.join(profile_data.get('current_acute_condition', {}).get('hemorrhage_types'))}"

                    documents.append(LoadedDocument(
                        patient_id=patient_id,
                        patient_name=patient_name,
                        source_file="patient_profile.json",
                        source_type="patient_profile",
                        file_path=profile_path,
                        raw_content=profile_text,
                        metadata={
                            "patient_id": patient_id,
                            "patient_name": patient_name,
                            "source_file": "patient_profile.json",
                            "source_type": "patient_profile",
                            "age": profile_data.get("age"),
                            "sex": profile_data.get("sex"),
                            "baseline": profile_data.get("baseline_condition", {}).get("stage"),
                            "acute_condition": profile_data.get("current_acute_condition", {}).get("type")
                        }
                    ))

            # 2. Load clinical text files in the root of the patient folder
            # Notice: medical_documents/ subfolder is NOT scanned, avoiding duplicates
            for filename, src_type in self.SOURCE_TYPE_MAP.items():
                if filename.endswith(".json"):
                    continue
                file_path = os.path.join(patient_dir, filename)
                if os.path.exists(file_path):
                    with open(file_path, "r", encoding="utf-8") as f:
                        text_content = f.read().strip()
                        if text_content:
                            documents.append(LoadedDocument(
                                patient_id=patient_id,
                                patient_name=patient_name,
                                source_file=filename,
                                source_type=src_type,
                                file_path=file_path,
                                raw_content=text_content,
                                metadata={
                                    "patient_id": patient_id,
                                    "patient_name": patient_name,
                                    "source_file": filename,
                                    "source_type": src_type
                                }
                            ))

        return documents

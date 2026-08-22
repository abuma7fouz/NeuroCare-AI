import os
import json
import re
from pathlib import Path
from typing import Dict, Any, List, Optional

from backend.config import settings
from backend.schemas.history import (
    PatientHistoryResponse,
    TimelineEntry,
    MedicalDocumentItem
)

class PatientHistoryService:
    def __init__(self):
        self.history_base_dir = settings.PATIENT_HISTORY_DIR

    def get_patient_history(self, patient_id: str) -> PatientHistoryResponse:
        patient_hist_dir = self.history_base_dir / patient_id
        
        # Default fallback if folder doesn't exist
        if not patient_hist_dir.exists():
            return PatientHistoryResponse(
                patient_id=patient_id,
                name=f"Patient {patient_id}",
                synthetic=True,
                synthetic_mrn=f"SYN-MRN-{patient_id}",
                baseline_condition="No recorded baseline",
                timeline=[
                    TimelineEntry(
                        date="2026-08-20",
                        event="Patient record initialized in system.",
                        category="Administrative"
                    )
                ],
                medical_history_text="No prior medical documents on file for this new record.",
                medication_history_text="No chronic medications recorded.",
                previous_alzheimer_assessment="No prior volumetric MRI assessments available.",
                previous_stroke_history="No prior documented stroke episodes.",
                previous_imaging_records=[],
                medical_documents=[]
            )

        # 1. Load patient_profile.json
        profile_file = patient_hist_dir / "patient_profile.json"
        profile_data = {}
        if profile_file.exists():
            try:
                with open(profile_file, "r", encoding="utf-8") as f:
                    profile_data = json.load(f)
            except Exception as e:
                print(f"Error reading profile for {patient_id}: {e}")

        name = profile_data.get("name", f"Patient {patient_id}")
        mrn = profile_data.get("mrn", f"SYN-MRN-{patient_id}")
        age = profile_data.get("age")
        sex = profile_data.get("sex")
        
        # Baseline condition
        baseline_raw = profile_data.get("baseline_condition", {})
        if isinstance(baseline_raw, dict):
            stage = baseline_raw.get("stage", "")
            year = baseline_raw.get("diagnosis_year", "")
            baseline_str = f"Alzheimer's Disease ({stage}, diagnosed {year})" if baseline_raw.get("alzheimer") else "None"
        else:
            baseline_str = str(baseline_raw)

        # 2. Parse clinical_timeline.txt
        timeline_entries: List[TimelineEntry] = []
        timeline_file = patient_hist_dir / "clinical_timeline.txt"
        if timeline_file.exists():
            try:
                with open(timeline_file, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line or line.startswith("=") or line.startswith("SYNTHETIC"):
                            continue
                        # Match "YYYY-MM-DD  Event" or "YYYY-MM-DD HH:MM — Event"
                        match = re.match(r"^(\d{4}-\d{2}-\d{2}(?:\s+\d{2}:\d{2})?)\s+(?:—|-)?\s*(.+)$", line)
                        if match:
                            dt_str, evt_str = match.groups()
                            # Categorize
                            cat = "Clinical Event"
                            if "MRI" in evt_str or "CT" in evt_str or "Angiography" in evt_str:
                                cat = "Diagnostic Imaging"
                            elif "MMSE" in evt_str or "Cognitive" in evt_str or "Neuropsychological" in evt_str:
                                cat = "Cognitive Assessment"
                            elif "Diagnosed" in evt_str or "Started" in evt_str or "titrated" in evt_str:
                                cat = "Diagnosis & Medication"
                            elif "Acute" in evt_str or "ED" in evt_str or "Stroke Scale" in evt_str:
                                cat = "Acute Presentation"
                                
                            timeline_entries.append(TimelineEntry(
                                date=dt_str,
                                event=evt_str,
                                category=cat
                            ))
                        else:
                            if len(line) > 10 and not line.startswith("="):
                                timeline_entries.append(TimelineEntry(
                                    date="Historical",
                                    event=line,
                                    category="Clinical Note"
                                ))
            except Exception as e:
                print(f"Error parsing timeline for {patient_id}: {e}")

        # 3. Read text files
        def read_txt(filename: str) -> Optional[str]:
            fp = patient_hist_dir / filename
            if fp.exists():
                try:
                    with open(fp, "r", encoding="utf-8") as f:
                        return f.read().strip()
                except Exception:
                    return None
            return None

        med_history = read_txt("medical_history.txt")
        medication_hist = read_txt("medication_history.txt")
        prev_alz = read_txt("previous_alzheimer_assessment.txt")
        prev_stroke = read_txt("previous_stroke_history.txt") or read_txt("previous_neurological_events.txt")

        # 4. Previous Imaging Records
        prev_imaging_records = []
        prev_img_dir = patient_hist_dir / "previous_imaging"
        if prev_img_dir.exists():
            for mod_folder in prev_img_dir.iterdir():
                if mod_folder.is_dir():
                    files = [f.name for f in mod_folder.iterdir() if f.is_file()]
                    prev_imaging_records.append({
                        "modality": mod_folder.name.upper(),
                        "folder_name": mod_folder.name,
                        "file_count": len(files),
                        "files": files[:5],
                        "status": "Archived Historical Scan"
                    })

        # 5. Medical Documents
        docs: List[MedicalDocumentItem] = []
        doc_dir = patient_hist_dir / "medical_documents"
        if doc_dir.exists():
            for doc_file in doc_dir.glob("*.txt"):
                try:
                    with open(doc_file, "r", encoding="utf-8") as f:
                        content = f.read()
                    title = doc_file.stem.replace("_", " ").title()
                    doc_type = "Radiology Report" if "imaging" in doc_file.name or "alzheimer" in doc_file.name else "Clinical Summary"
                    docs.append(MedicalDocumentItem(
                        filename=doc_file.name,
                        title=title,
                        document_type=doc_type,
                        content=content,
                        file_size_bytes=doc_file.stat().st_size
                    ))
                except Exception as e:
                    print(f"Error reading doc {doc_file}: {e}")

        return PatientHistoryResponse(
            patient_id=patient_id,
            name=name,
            synthetic=True,
            synthetic_mrn=mrn,
            age=age,
            sex=sex,
            baseline_condition=baseline_str,
            timeline=timeline_entries,
            medical_history_text=med_history,
            medication_history_text=medication_hist,
            previous_alzheimer_assessment=prev_alz,
            previous_stroke_history=prev_stroke,
            previous_imaging_records=prev_imaging_records,
            medical_documents=docs
        )

history_service = PatientHistoryService()

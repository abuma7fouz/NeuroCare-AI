from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
from pydantic import BaseModel

class StudyInspectionResult(BaseModel):
    is_complete: bool
    status: str  # "ready" | "incomplete" | "empty"
    detected_studies: List[str]  # ["alzheimer", "stroke", "hemorrhage"]
    friendly_studies: List[str]  # ["Brain MRI", "Stroke imaging", "Head CT"]
    analyses_count: int
    message: str
    action_prompt: Optional[str] = None
    matched_files: Dict[str, List[str]] = {}
    ignored_outputs_count: int = 0
    validation_files: List[str] = []

class CurrentStudyInput(ABC):
    """
    Abstract Ingestion Interface for Current Patient Imaging Studies.
    Designed so that the current ManualFolderInput can be cleanly swapped
    or augmented with automated PACS / DICOM / Device ingestion in future phases.
    """
    @property
    @abstractmethod
    def source_type(self) -> str:
        pass

    @abstractmethod
    def inspect_study(self, files_or_paths: List[str]) -> StudyInspectionResult:
        pass

class ManualFolderInput(CurrentStudyInput):
    """
    Manual Study Folder Ingestion Provider for Current Prototype.
    Allows user to select a complete study folder (e.g. P001/ containing alzheimer_current, stroke_current).
    Automatically ignores generated 'outputs/' folders and treats ground-truth masks as validation data.
    """
    @property
    def source_type(self) -> str:
        return "manual_folder"

    def inspect_study(self, files_or_paths: List[str]) -> StudyInspectionResult:
        if not files_or_paths:
            return StudyInspectionResult(
                is_complete=False,
                status="empty",
                detected_studies=[],
                friendly_studies=[],
                analyses_count=0,
                message="No study files selected. Please select the complete study folder.",
                action_prompt="Select the patient's current study folder."
            )

        # 1. Strictly filter out generated model outputs (e.g. outputs/, */outputs/)
        clean_files = []
        ignored_outputs = 0
        validation_files = []

        for f in files_or_paths:
            norm_f = f.replace("\\", "/").lower()
            if "outputs/" in norm_f or "/outputs" in norm_f or norm_f.startswith("outputs"):
                ignored_outputs += 1
                continue
            if "ground truth" in norm_f or "ground_truth" in norm_f or "mask" in norm_f:
                validation_files.append(f)
                continue
            clean_files.append(f)

        lower_clean = [f.lower() for f in clean_files]
        detected = []
        friendly = []
        matched_files = {}

        # 2. Check Brain MRI (T1)
        has_hdr = any(f.endswith(".hdr") for f in lower_clean)
        has_img = any(f.endswith(".img") for f in lower_clean)
        has_nii = any(f.endswith(".nii") or f.endswith(".nii.gz") for f in lower_clean)

        alz_matched = [f for f in clean_files if f.lower().endswith((".hdr", ".img", ".nii", ".nii.gz")) and not ("adc" in f.lower() or "trace" in f.lower() or "ct" in f.lower())]

        if (has_hdr and has_img) or (has_nii and any("t1" in f for f in lower_clean)) or (has_hdr and not has_adc_trace(lower_clean)):
            detected.append("alzheimer")
            friendly.append("Brain MRI")
            matched_files["alzheimer"] = alz_matched

        # 3. Check Stroke Diffusion (ADC + TRACE)
        has_adc = any("adc" in f for f in lower_clean)
        has_trace = any("trace" in f or ("dwi" in f and "adc" not in f) for f in lower_clean)

        if has_adc and has_trace:
            detected.append("stroke")
            friendly.append("Stroke imaging")
            matched_files["stroke"] = [f for f in clean_files if "adc" in f.lower() or "trace" in f.lower() or "dwi" in f.lower()]
        elif has_adc and not has_trace:
            return StudyInspectionResult(
                is_complete=False,
                status="incomplete",
                detected_studies=["alzheimer"] if "alzheimer" in detected else [],
                friendly_studies=friendly,
                analyses_count=len(detected),
                message="Study incomplete. Found ADC scan but missing TRACE DWI sequence.",
                action_prompt="Please select the complete study folder containing both ADC and TRACE sequences.",
                ignored_outputs_count=ignored_outputs,
                validation_files=validation_files
            )
        elif has_trace and not has_adc:
            return StudyInspectionResult(
                is_complete=False,
                status="incomplete",
                detected_studies=["alzheimer"] if "alzheimer" in detected else [],
                friendly_studies=friendly,
                analyses_count=len(detected),
                message="Study incomplete. Found TRACE scan but missing ADC map.",
                action_prompt="Please select the complete study folder containing both ADC and TRACE sequences.",
                ignored_outputs_count=ignored_outputs,
                validation_files=validation_files
            )

        # 4. Check Head CT Hemorrhage
        has_ct = any("head_ct" in f or "ct_series" in f or ("brain" in f and f.endswith((".jpg", ".png"))) for f in lower_clean)
        if has_ct and not (has_adc or has_trace):
            detected.append("hemorrhage")
            friendly.append("Head CT")
            matched_files["hemorrhage"] = clean_files

        # Final check if any study was detected
        if not detected:
            if alz_matched:
                detected.append("alzheimer")
                friendly.append("Brain MRI")
                matched_files["alzheimer"] = alz_matched

        if not detected:
            return StudyInspectionResult(
                is_complete=False,
                status="incomplete",
                detected_studies=[],
                friendly_studies=[],
                analyses_count=0,
                message="Study incomplete. We couldn't find everything needed to analyze this study.",
                action_prompt="Please select the complete study folder containing Brain MRI, Stroke DWI, or Head CT files.",
                ignored_outputs_count=ignored_outputs,
                validation_files=validation_files
            )

        studies_text = ", ".join(friendly)
        return StudyInspectionResult(
            is_complete=True,
            status="ready",
            detected_studies=detected,
            friendly_studies=friendly,
            analyses_count=len(detected),
            message=f"Study folder received. We found: {studies_text}. Ready for analysis.",
            action_prompt="Ready to begin automated AI analysis.",
            matched_files=matched_files,
            ignored_outputs_count=ignored_outputs,
            validation_files=validation_files
        )

def has_adc_trace(files: List[str]) -> bool:
    return any("adc" in f or "trace" in f for f in files)

# Future Production Ingestion Stubs (Prepared for Device & PACS Ingestion)
class PACSInput(CurrentStudyInput):
    @property
    def source_type(self) -> str:
        return "pacs_dicom"

    def inspect_study(self, files_or_paths: List[str]) -> StudyInspectionResult:
        raise NotImplementedError("PACS DICOM automatic ingestion interface will be activated in future production release.")

class DeviceInput(CurrentStudyInput):
    @property
    def source_type(self) -> str:
        return "device_stream"

    def inspect_study(self, files_or_paths: List[str]) -> StudyInspectionResult:
        raise NotImplementedError("Direct Medical Device stream interface will be activated in future production release.")

# Active Singleton Provider
study_input_provider: CurrentStudyInput = ManualFolderInput()

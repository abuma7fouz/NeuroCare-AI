import os
import io
import glob
import json
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import nibabel as nib

from backend.config import settings
from backend.services.orchestrator import orchestrator

class MedicalImageService:
    def __init__(self):
        self.inputs_dir = settings.NEW_PATIENT_INPUTS_DIR
        self.outputs_dir = settings.AUTOMATION_OUTPUTS_DIR
        self.project_root = settings.PROJECT_ROOT

    # -------------------------------------------------------------
    # Helper: Normalize 2D array to uint8 image
    # -------------------------------------------------------------
    def _normalize_to_uint8(self, arr: np.ndarray, vmin: Optional[float] = None, vmax: Optional[float] = None) -> np.ndarray:
        arr = arr.astype(np.float32)
        if vmin is None:
            vmin = np.nanmin(arr)
        if vmax is None:
            vmax = np.nanmax(arr)
        if vmax > vmin:
            norm = (arr - vmin) / (vmax - vmin)
        else:
            norm = np.zeros_like(arr)
        return (np.clip(norm, 0, 1) * 255).astype(np.uint8)

    # -------------------------------------------------------------
    # ALZHEIMER (MRI T1 & ROIs)
    # -------------------------------------------------------------
    def get_alzheimer_metadata(self, patient_id: str) -> Dict[str, Any]:
        alz_dir = self.inputs_dir / patient_id / "alzheimer_current"
        if not alz_dir.exists():
            return {"available": False}
        
        # Look for T1 file
        t1_files = list(alz_dir.glob("*.hdr")) + list(alz_dir.glob("*.nii*"))
        if not t1_files:
            return {"available": False}
            
        try:
            img = nib.load(str(t1_files[0]))
            shape = img.shape
            return {
                "available": True,
                "modality": "MRI T1",
                "dimensions": list(shape),
                "total_slices": shape[2] if len(shape) >= 3 else 1,
                "default_slice": shape[2] // 2 if len(shape) >= 3 else 0,
                "file_path": str(t1_files[0])
            }
        except Exception as e:
            return {"available": False, "error": str(e)}

    def render_alzheimer_slice(self, patient_id: str, slice_idx: int, overlay: Optional[str] = None) -> bytes:
        alz_dir = self.inputs_dir / patient_id / "alzheimer_current"
        t1_files = list(alz_dir.glob("*.hdr")) + list(alz_dir.glob("*.nii*"))
        if not t1_files:
            raise FileNotFoundError("Alzheimer T1 scan not found")
            
        img = nib.load(str(t1_files[0]))
        data = img.get_fdata()
        
        # Handle 4D or extra dimensions
        while data.ndim > 3 and data.shape[-1] == 1:
            data = data.squeeze(-1)
            
        num_slices = data.shape[2]
        slice_idx = max(0, min(slice_idx, num_slices - 1))
        
        # Extract 2D axial slice and rotate for standard radiological view
        raw_slice = data[:, :, slice_idx].T
        raw_slice = np.flipud(raw_slice)
        
        # Normalize MRI slice to 0-255
        norm_slice = self._normalize_to_uint8(raw_slice)
        rgb_image = Image.fromarray(norm_slice).convert("RGB")
        
        # Save to buffer
        buf = io.BytesIO()
        rgb_image.save(buf, format="PNG")
        return buf.getvalue()

    # -------------------------------------------------------------
    # STROKE (ADC, TRACE/DWI & Lesion Mask)
    # -------------------------------------------------------------
    def get_stroke_metadata(self, patient_id: str) -> Dict[str, Any]:
        stroke_dir = self.inputs_dir / patient_id / "stroke_current"
        if not stroke_dir.exists():
            return {"available": False}
            
        adc_files = list(stroke_dir.glob("*ADC*.nii*"))
        trace_files = list(stroke_dir.glob("*TRACE*.nii*"))
        
        if not adc_files or not trace_files:
            return {"available": False}
            
        try:
            img = nib.load(str(trace_files[0]))
            shape = img.shape
            
            # Check for prediction mask in outputs
            pred_mask_file = self.outputs_dir / patient_id / "stroke_output" / "prediction.nii.gz"
            has_prediction = pred_mask_file.exists()
            
            # Check for lesion slices in metadata if available
            meta_file = self.outputs_dir / patient_id / "stroke_output" / "metadata.json"
            affected_slices = []
            if meta_file.exists():
                with open(meta_file, "r") as f:
                    meta_data = json.load(f)
                    affected_slices = meta_data.get("lesion_properties", {}).get("affected_slices_z", [])
                    
            return {
                "available": True,
                "modality": "DWI / ADC MRI",
                "dimensions": list(shape),
                "total_slices": shape[2] if len(shape) >= 3 else 1,
                "default_slice": affected_slices[len(affected_slices)//2] if affected_slices else (shape[2] // 2),
                "affected_slices": affected_slices,
                "has_prediction": has_prediction,
                "has_ground_truth": len(list(stroke_dir.glob("*mask*.nii*"))) > 0
            }
        except Exception as e:
            return {"available": False, "error": str(e)}

    def render_stroke_slice(self, patient_id: str, slice_idx: int, modality_type: str = "trace", overlay: Optional[str] = "prediction") -> bytes:
        stroke_dir = self.inputs_dir / patient_id / "stroke_current"
        
        if modality_type.lower() == "adc":
            files = list(stroke_dir.glob("*ADC*.nii*"))
        else:
            files = list(stroke_dir.glob("*TRACE*.nii*"))
            
        if not files:
            raise FileNotFoundError(f"Stroke scan modality {modality_type} not found")
            
        base_img = nib.load(str(files[0]))
        base_data = base_img.get_fdata()
        
        while base_data.ndim > 3:
            base_data = base_data.squeeze(-1)
            
        num_slices = base_data.shape[2]
        slice_idx = max(0, min(slice_idx, num_slices - 1))
        
        # Base slice
        slice_2d = base_data[:, :, slice_idx].T
        norm_slice = self._normalize_to_uint8(slice_2d)
        
        # RGB base
        rgb_arr = np.stack([norm_slice] * 3, axis=-1).astype(np.float32)
        
        # Apply Overlay
        if overlay in ["prediction", "all"]:
            pred_file = self.outputs_dir / patient_id / "stroke_output" / "prediction.nii.gz"
            if pred_file.exists():
                pred_img = nib.load(str(pred_file))
                pred_data = pred_img.get_fdata()
                if pred_data.ndim > 3:
                    pred_data = pred_data.squeeze(-1)
                if slice_idx < pred_data.shape[2]:
                    pred_mask = pred_data[:, :, slice_idx].T > 0
                    if np.any(pred_mask):
                        # Coral Red overlay RGBA (1.0, 0.2, 0.2, 0.55)
                        alpha = 0.55
                        rgb_arr[pred_mask, 0] = (1 - alpha) * rgb_arr[pred_mask, 0] + alpha * 255
                        rgb_arr[pred_mask, 1] = (1 - alpha) * rgb_arr[pred_mask, 1] + alpha * 50
                        rgb_arr[pred_mask, 2] = (1 - alpha) * rgb_arr[pred_mask, 2] + alpha * 50
                        
        if overlay in ["ground_truth", "all"]:
            gt_files = list(stroke_dir.glob("*mask*.nii*"))
            if gt_files:
                gt_img = nib.load(str(gt_files[0]))
                gt_data = gt_img.get_fdata()
                if gt_data.ndim > 3:
                    gt_data = gt_data.squeeze(-1)
                if slice_idx < gt_data.shape[2]:
                    gt_mask = gt_data[:, :, slice_idx].T > 0
                    if np.any(gt_mask):
                        # Lime Green overlay (0.0, 1.0, 0.0)
                        alpha = 0.50
                        rgb_arr[gt_mask, 0] = (1 - alpha) * rgb_arr[gt_mask, 0] + alpha * 0
                        rgb_arr[gt_mask, 1] = (1 - alpha) * rgb_arr[gt_mask, 1] + alpha * 255
                        rgb_arr[gt_mask, 2] = (1 - alpha) * rgb_arr[gt_mask, 2] + alpha * 0
                        
        final_img = Image.fromarray(np.clip(rgb_arr, 0, 255).astype(np.uint8))
        buf = io.BytesIO()
        final_img.save(buf, format="PNG")
        return buf.getvalue()

    # -------------------------------------------------------------
    # HEMORRHAGE (CT Slices, Brain/Bone Window & Masks)
    # -------------------------------------------------------------
    def _get_sorted_ct_slices(self, directory: Path) -> List[Path]:
        if not directory.exists():
            return []
        candidates = list(directory.glob("*.jpg")) + list(directory.glob("*.jpeg")) + list(directory.glob("*.png"))
        # Exclude mask files from base slices (e.g. *Seg*)
        base_slices = [f for f in candidates if "_Seg" not in f.name and "mask" not in f.name.lower()]
        
        # Sort numerically if possible
        def sort_key(p: Path):
            try:
                return (0, int(p.stem))
            except ValueError:
                return (1, p.name)
                
        return sorted(base_slices, key=sort_key)

    def get_hemorrhage_metadata(self, patient_id: str) -> Dict[str, Any]:
        hem_dir = self.inputs_dir / patient_id / "hemorrhage_current"
        if not hem_dir.exists():
            return {"available": False}
            
        patient_folders = [f for f in hem_dir.iterdir() if f.is_dir()]
        if not patient_folders:
            return {"available": False}
            
        p_subfolder = patient_folders[0]
        brain_dir = p_subfolder / "brain"
        bone_dir = p_subfolder / "bone"
        masks_dir = p_subfolder / "masks"
        
        brain_slices = self._get_sorted_ct_slices(brain_dir)
        bone_slices = self._get_sorted_ct_slices(bone_dir)
        
        # Load unified result if exists to find positive slices
        unified = orchestrator.get_patient_result(patient_id)
        suspicious_slices = []
        dominant_subtype = "Unknown"
        max_prob = 0.0
        
        if unified and "hemorrhage" in unified.get("model_results", {}):
            hem_res = unified["model_results"]["hemorrhage"].get("normalized_summary", {})
            suspicious_slices = hem_res.get("suspicious_slice_numbers", [])
            max_probs = hem_res.get("max_probabilities_per_type", {})
            if max_probs:
                dominant_subtype = max(max_probs, key=max_probs.get)
                max_prob = max_probs[dominant_subtype]
                
        return {
            "available": True,
            "modality": "Non-Contrast Head CT",
            "patient_code": p_subfolder.name,
            "total_slices": len(brain_slices),
            "suspicious_slices": suspicious_slices,
            "dominant_subtype": dominant_subtype,
            "max_probability": max_prob,
            "has_bone_window": len(bone_slices) > 0,
            "has_masks": masks_dir.exists() and len(list(masks_dir.glob("*"))) > 0
        }

    def render_hemorrhage_slice(self, patient_id: str, slice_idx: int, window: str = "brain", overlay: bool = True) -> bytes:
        hem_dir = self.inputs_dir / patient_id / "hemorrhage_current"
        patient_folders = [f for f in hem_dir.iterdir() if f.is_dir()]
        if not patient_folders:
            raise FileNotFoundError("Hemorrhage patient folder not found")
            
        p_subfolder = patient_folders[0]
        window_dir = p_subfolder / ("bone" if window.lower() == "bone" else "brain")
        masks_dir = p_subfolder / "masks"
        
        slice_files = self._get_sorted_ct_slices(window_dir)
        if not slice_files:
            raise FileNotFoundError("CT slices not found in window directory")
            
        slice_idx = max(0, min(slice_idx, len(slice_files) - 1))
        target_slice_path = slice_files[slice_idx]
        
        base_img = Image.open(target_slice_path).convert("RGB")
        
        # Overlay mask if requested
        if overlay:
            # Find mask by stem number (e.g. "15" -> "15_HGE_Seg.jpg" or "15_HGE_Seg.png")
            stem = target_slice_path.stem
            mask_candidates = []
            if masks_dir.exists():
                mask_candidates += list(masks_dir.glob(f"{stem}_*")) + list(masks_dir.glob(f"{stem}.*"))
            mask_candidates += list(window_dir.glob(f"{stem}_*Seg*"))
            
            if mask_candidates:
                mask_img = Image.open(mask_candidates[0]).convert("L")
                mask_arr = np.array(mask_img) > 20
                if np.any(mask_arr):
                    img_arr = np.array(base_img).astype(np.float32)
                    # Bright Rose/Crimson overlay for ICH (245, 50, 50)
                    alpha = 0.50
                    img_arr[mask_arr, 0] = (1 - alpha) * img_arr[mask_arr, 0] + alpha * 245
                    img_arr[mask_arr, 1] = (1 - alpha) * img_arr[mask_arr, 1] + alpha * 30
                    img_arr[mask_arr, 2] = (1 - alpha) * img_arr[mask_arr, 2] + alpha * 30
                    base_img = Image.fromarray(np.clip(img_arr, 0, 255).astype(np.uint8))
                    
        buf = io.BytesIO()
        base_img.save(buf, format="PNG")
        return buf.getvalue()

image_service = MedicalImageService()


from typing import Any, Dict

def normalize_alzheimer(patient_analysis) -> Dict[str, Any]:
    """
    Adapter for Alzheimer PatientAnalysis result.
    Normalizes the output into a dictionary structure.
    """
    if patient_analysis is None:
        return {"available": False}
        
    num_visits = len(patient_analysis.visit_results) if patient_analysis.visit_results else 0
    current_visit_id = None
    historical_visit_ids = []
    
    if num_visits > 0:
        current_visit_id = patient_analysis.visit_results[-1].visit_id
        historical_visit_ids = [vr.visit_id for vr in patient_analysis.visit_results[:-1]]
        
    current_volumes = {}
    if num_visits > 0 and patient_analysis.visit_results[-1].volumes:
        vols = patient_analysis.visit_results[-1].volumes
        current_volumes = {
            "hippocampus_ml": vols.hippocampus.volume_ml,
            "ventricles_ml": vols.ventricles.volume_ml,
            "whole_brain_ml": vols.whole_brain.volume_ml,
            "secondary_rois": {
                name: roi.volume_ml 
                for name, roi in vols.secondary_rois.items()
            }
        }
        
    progression_summary = {}
    if patient_analysis.progression:
        prog = patient_analysis.progression
        
        # Serialize pairs manually to avoid complex object references
        consecutive_pairs = []
        for pair in prog.consecutive_pairs:
            consecutive_pairs.append({
                "from_visit": pair.from_visit,
                "to_visit": pair.to_visit,
                "interval_years": pair.interval_years,
                "hippocampus_change_percent": pair.hippocampus.percentage_change,
                "ventricles_change_percent": pair.ventricles.percentage_change,
                "whole_brain_change_percent": pair.whole_brain.percentage_change,
                "structural_deterioration_percent": pair.structural_deterioration_percent,
                "structural_deterioration_level": pair.structural_deterioration_level,
                "qc_status": pair.qc_status,
                "review_required": pair.review_required,
                "review_reasons": pair.review_reasons
            })
            
        first_to_last = None
        if prog.first_to_last:
            ftl = prog.first_to_last
            first_to_last = {
                "from_visit": ftl.from_visit,
                "to_visit": ftl.to_visit,
                "interval_years": ftl.interval_years,
                "hippocampus_change_percent": ftl.hippocampus.percentage_change,
                "ventricles_change_percent": ftl.ventricles.percentage_change,
                "whole_brain_change_percent": ftl.whole_brain.percentage_change,
                "structural_deterioration_percent": ftl.structural_deterioration_percent,
                "structural_deterioration_level": ftl.structural_deterioration_level
            }
            
        progression_summary = {
            "consecutive_pairs": consecutive_pairs,
            "first_to_last": first_to_last,
            "trajectory_has_unstable_visits": prog.trajectory_has_unstable_visits,
            "reversal_warnings": prog.reversal_warnings
        }
        
    # Get quality info from the current visit
    quality_info = None
    if num_visits > 0 and patient_analysis.visit_results[-1].quality_report:
        quality_info = patient_analysis.visit_results[-1].quality_report
        
    return {
        "available": True,
        "patient_id": patient_analysis.patient_id,
        "num_visits": num_visits,
        "current_visit": current_visit_id,
        "historical_visits": historical_visit_ids,
        "current_volumes": current_volumes,
        "progression": progression_summary,
        "quality_info": quality_info
    }


def normalize_stroke(stroke_result: Dict[str, Any]) -> Dict[str, Any]:
    """
    Adapter for Stroke inference dict result.
    """
    if not stroke_result:
        return {"available": False}
        
    return {
        "available": True,
        "status": stroke_result.get("status"),
        "lesion_detected": stroke_result.get("lesion_detected"),
        "lesion_volume_ml": stroke_result.get("lesion_volume_ml"),
        "voxel_count": stroke_result.get("voxel_count"),
        "lesion_properties": stroke_result.get("lesion_properties", {}),
        "inference_time_sec": stroke_result.get("inference_time_sec"),
        "device": stroke_result.get("device"),
        "peak_vram_mb": stroke_result.get("peak_vram_mb"),
        "mask_file": stroke_result.get("mask_file"),
        "input_adc": stroke_result.get("input_adc"),
        "input_trace": stroke_result.get("input_trace"),
        "voxel_spacing_mm": stroke_result.get("voxel_spacing_mm"),
        "metrics": stroke_result.get("metrics"),
        "metadata_file": stroke_result.get("metadata_file")
    }


def normalize_hemorrhage(patient_result) -> Dict[str, Any]:
    """
    Adapter for Hemorrhage PatientAnalysisResult.
    """
    if patient_result is None:
        return {"available": False}
        
    slice_results_normalized = []
    for sr in patient_result.slice_results:
        slice_results_normalized.append({
            "slice_number": sr.slice_number,
            "raw_probabilities": sr.raw_probabilities,
            "predictions": sr.predictions,
            "ground_truth": sr.ground_truth,
            "threshold": sr.threshold_applied,
            "is_positive_predicted": sr.is_positive_predicted,
            "confidence": sr.confidence,
            "dominant_subtype_display": sr.dominant_subtype_display
        })
        
    return {
        "available": True,
        "patient_id": patient_result.patient_id,
        "threshold": patient_result.threshold,
        "num_slices": patient_result.num_slices,
        "ground_truth_positive_slices_count": patient_result.ground_truth_positive_slices_count,
        "predicted_positive_slices_count": patient_result.predicted_positive_slices_count,
        "suspicious_slice_numbers": patient_result.suspicious_slice_numbers,
        "series_predictions": patient_result.series_predictions,
        "raw_series_probabilities": patient_result.raw_series_probabilities,
        "max_probabilities_per_type": patient_result.max_probabilities_per_type,
        "slice_results": slice_results_normalized
    }

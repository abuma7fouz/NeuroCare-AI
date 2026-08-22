from datetime import datetime
from typing import Dict, Any, Optional, List

from backend.schemas.comparison import (
    ComparisonResult,
    AlzheimerComparison,
    StrokeComparison,
    HemorrhageComparison,
    MetricDelta,
    SubtypeProbabilityComparison,
)

class ComparisonEngineService:
    """
    Dedicated Comparison Engine.
    Takes Previous Model Result + Current Model Result (as data objects).
    DOES NOT run inference; computes exact metric deltas, percentage shifts, and clinical comparison summaries.
    """

    def compare_patient_results(
        self,
        patient_id: str,
        current_result: Dict[str, Any],
        previous_result: Optional[Dict[str, Any]] = None,
        current_visit_id: str = "current_visit",
        previous_visit_id: Optional[str] = "initial_baseline"
    ) -> ComparisonResult:
        
        curr_norm = current_result.get("normalized_summary", {}) if current_result else {}
        prev_norm = previous_result.get("normalized_summary", {}) if previous_result else {}
        
        model_comps: Dict[str, Any] = {}
        category_flags: List[str] = []

        # -------------------------------------------------------------
        # 1. ALZHEIMER COMPARISON
        # -------------------------------------------------------------
        alz_curr = curr_norm.get("alzheimer", {})
        alz_prev = prev_norm.get("alzheimer", {})
        
        curr_alz_avail = alz_curr.get("available", False)
        prev_alz_avail = alz_prev.get("available", False)
        
        if curr_alz_avail and prev_alz_avail:
            curr_vols = alz_curr.get("current_volumes", {})
            prev_vols = alz_prev.get("current_volumes", {})
            
            metrics: Dict[str, MetricDelta] = {}
            summary_parts = []
            
            # Hippocampus
            p_hip = prev_vols.get("hippocampus_ml")
            c_hip = curr_vols.get("hippocampus_ml")
            if p_hip is not None and c_hip is not None and p_hip > 0:
                d_hip = c_hip - p_hip
                pct_hip = (d_hip / p_hip) * 100.0
                status = "decreased" if d_hip < -0.05 else ("increased" if d_hip > 0.05 else "stable")
                metrics["hippocampus"] = MetricDelta(
                    metric_name="Hippocampus Volume",
                    previous_value=round(p_hip, 3),
                    current_value=round(c_hip, 3),
                    change_value=round(d_hip, 3),
                    change_percent=round(pct_hip, 2),
                    unit="mL",
                    status=status,
                    interpretation=f"Hippocampal interval change of {pct_hip:.2f}% ({d_hip:+.2f} mL)"
                )
                summary_parts.append(f"Hippocampus: {p_hip:.2f} mL → {c_hip:.2f} mL ({pct_hip:+.1f}%)")
                if pct_hip < -3.0:
                    category_flags.append("PROGRESSION")

            # Ventricles
            p_vent = prev_vols.get("ventricles_ml")
            c_vent = curr_vols.get("ventricles_ml")
            if p_vent is not None and c_vent is not None and p_vent > 0:
                d_vent = c_vent - p_vent
                pct_vent = (d_vent / p_vent) * 100.0
                status = "increased" if d_vent > 1.0 else ("decreased" if d_vent < -1.0 else "stable")
                metrics["ventricles"] = MetricDelta(
                    metric_name="Ventricular Volume",
                    previous_value=round(p_vent, 2),
                    current_value=round(c_vent, 2),
                    change_value=round(d_vent, 2),
                    change_percent=round(pct_vent, 2),
                    unit="mL",
                    status=status,
                    interpretation=f"Ventricular expansion of {pct_vent:+.2f}%"
                )
                summary_parts.append(f"Ventricles: {p_vent:.1f} mL → {c_vent:.1f} mL ({pct_vent:+.1f}%)")

            # Whole Brain
            p_wb = prev_vols.get("whole_brain_ml")
            c_wb = curr_vols.get("whole_brain_ml")
            if p_wb is not None and c_wb is not None and p_wb > 0:
                d_wb = c_wb - p_wb
                pct_wb = (d_wb / p_wb) * 100.0
                metrics["whole_brain"] = MetricDelta(
                    metric_name="Whole Brain Volume",
                    previous_value=round(p_wb, 1),
                    current_value=round(c_wb, 1),
                    change_value=round(d_wb, 1),
                    change_percent=round(pct_wb, 2),
                    unit="mL",
                    status="decreased" if d_wb < -10 else "stable",
                    interpretation=f"Whole brain parenchyma shift of {pct_wb:+.2f}%"
                )

            clin_summary = " · ".join(summary_parts) if summary_parts else "Volumetric measurements compared across visits."
            
            model_comps["alzheimer"] = AlzheimerComparison(
                previous_available=True,
                current_available=True,
                comparison_status="compared",
                previous_visit_name=alz_prev.get("current_visit", "Previous Visit"),
                current_visit_name=alz_curr.get("current_visit", "Current Visit"),
                metrics=metrics,
                trajectory_assessment="Longitudinal interval evaluated against prior scan.",
                warnings=[],
                clinical_summary=clin_summary
            )
        elif curr_alz_avail and not prev_alz_avail:
            model_comps["alzheimer"] = AlzheimerComparison(
                previous_available=False,
                current_available=True,
                comparison_status="first_available",
                metrics={},
                clinical_summary="First available volumetric Alzheimer MRI assessment for this patient (initial baseline established)."
            )
        else:
            model_comps["alzheimer"] = AlzheimerComparison(
                previous_available=prev_alz_avail,
                current_available=False,
                comparison_status="not_run",
                metrics={},
                clinical_summary="Alzheimer MRI was not indicated or run for current visit."
            )

        # -------------------------------------------------------------
        # 2. STROKE COMPARISON
        # -------------------------------------------------------------
        strk_curr = curr_norm.get("stroke", {})
        strk_prev = prev_norm.get("stroke", {})
        
        curr_strk_avail = strk_curr.get("available", False)
        prev_strk_avail = strk_prev.get("available", False)
        
        if curr_strk_avail and prev_strk_avail:
            p_det = strk_prev.get("lesion_detected", False)
            c_det = strk_curr.get("lesion_detected", False)
            p_vol = strk_prev.get("lesion_volume_ml", 0.0) or 0.0
            c_vol = strk_curr.get("lesion_volume_ml", 0.0) or 0.0
            
            d_vol = c_vol - p_vol
            pct_vol = ((d_vol / p_vol) * 100.0) if p_vol > 0 else (100.0 if c_vol > 0 else 0.0)
            
            p_vox = strk_prev.get("voxel_count", 0)
            c_vox = strk_curr.get("voxel_count", 0)
            
            p_slices = strk_prev.get("lesion_properties", {}).get("affected_slices_z", [])
            c_slices = strk_curr.get("lesion_properties", {}).get("affected_slices_z", [])
            
            vol_delta = MetricDelta(
                metric_name="Infarct Core Volume",
                previous_value=round(p_vol, 3),
                current_value=round(c_vol, 3),
                change_value=round(d_vol, 3),
                change_percent=round(pct_vol, 2),
                unit="mL",
                status="increased" if d_vol > 0.5 else ("decreased" if d_vol < -0.5 else "stable"),
                interpretation=f"Infarct core volume change: {d_vol:+.2f} mL ({pct_vol:+.1f}%)"
            )
            
            if d_vol > 2.0:
                category_flags.append("ACUTE_EXPANSION")
                
            clin_summary = (
                f"Stroke Lesion: {p_vol:.2f} mL → {c_vol:.2f} mL ({pct_vol:+.1f}%), "
                f"{len(c_slices)} axial slices involved."
            )
            
            model_comps["stroke"] = StrokeComparison(
                previous_available=True,
                current_available=True,
                comparison_status="compared",
                lesion_detected_previous=p_det,
                lesion_detected_current=c_det,
                volume_delta=vol_delta,
                voxel_count_previous=p_vox,
                voxel_count_current=c_vox,
                components_previous=strk_prev.get("lesion_properties", {}).get("num_lesion_components"),
                components_current=strk_curr.get("lesion_properties", {}).get("num_lesion_components"),
                affected_slices_previous=p_slices,
                affected_slices_current=c_slices,
                warnings=[],
                clinical_summary=clin_summary
            )
        elif curr_strk_avail and not prev_strk_avail:
            c_vol = strk_curr.get("lesion_volume_ml", 0.0)
            c_slices = strk_curr.get("lesion_properties", {}).get("affected_slices_z", [])
            model_comps["stroke"] = StrokeComparison(
                previous_available=False,
                current_available=True,
                comparison_status="first_available",
                lesion_detected_current=strk_curr.get("lesion_detected", False),
                volume_delta=MetricDelta(
                    metric_name="Infarct Core Volume",
                    previous_value=None,
                    current_value=round(c_vol, 3),
                    change_value=None,
                    change_percent=None,
                    unit="mL",
                    status="first_available",
                    interpretation=f"Current infarct core: {c_vol:.2f} mL"
                ),
                affected_slices_current=c_slices,
                clinical_summary=f"First available Stroke analysis for this patient (detected lesion: {c_vol:.2f} mL across {len(c_slices)} slices)."
            )
        else:
            model_comps["stroke"] = StrokeComparison(
                previous_available=prev_strk_avail,
                current_available=False,
                comparison_status="not_run",
                clinical_summary="Stroke MRI not indicated or run for current visit."
            )

        # -------------------------------------------------------------
        # 3. HEMORRHAGE COMPARISON
        # -------------------------------------------------------------
        hem_curr = curr_norm.get("hemorrhage", {})
        hem_prev = prev_norm.get("hemorrhage", {})
        
        curr_hem_avail = hem_curr.get("available", False)
        prev_hem_avail = hem_prev.get("available", False)
        
        if curr_hem_avail and prev_hem_avail:
            p_pos = hem_prev.get("predicted_positive_slices_count", 0)
            c_pos = hem_curr.get("predicted_positive_slices_count", 0)
            p_tot = hem_prev.get("num_slices", 0)
            c_tot = hem_curr.get("num_slices", 0)
            
            p_probs = hem_prev.get("max_probabilities_per_type", {})
            c_probs = hem_curr.get("max_probabilities_per_type", {})
            
            p_dom = max(p_probs, key=p_probs.get) if p_probs else "None"
            c_dom = max(c_probs, key=c_probs.get) if c_probs else "None"
            
            subtype_comps = []
            for sub in ["any", "epidural", "intraparenchymal", "intraventricular", "subarachnoid", "subdural"]:
                pv = p_probs.get(sub, 0.0)
                cv = c_probs.get(sub, 0.0)
                subtype_comps.append(SubtypeProbabilityComparison(
                    subtype=sub,
                    previous_probability=round(pv, 4),
                    current_probability=round(cv, 4),
                    change_percent=round((cv - pv) * 100.0, 2),
                    is_positive_previous=pv >= 0.5,
                    is_positive_current=cv >= 0.5
                ))
                
            clin_summary = (
                f"Hemorrhage CT: Positive slices {p_pos}/{p_tot} → {c_pos}/{c_tot}. "
                f"Dominant subtype: {p_dom} → {c_dom}."
            )
            
            model_comps["hemorrhage"] = HemorrhageComparison(
                previous_available=True,
                current_available=True,
                comparison_status="compared",
                positive_slices_previous=p_pos,
                positive_slices_current=c_pos,
                total_slices_previous=p_tot,
                total_slices_current=c_tot,
                dominant_subtype_previous=p_dom,
                dominant_subtype_current=c_dom,
                dominant_confidence_previous=round(p_probs.get(p_dom, 0.0) * 100.0, 1),
                dominant_confidence_current=round(c_probs.get(c_dom, 0.0) * 100.0, 1),
                subtype_comparisons=subtype_comps,
                clinical_summary=clin_summary
            )
        elif curr_hem_avail and not prev_hem_avail:
            c_pos = hem_curr.get("predicted_positive_slices_count", 0)
            c_tot = hem_curr.get("num_slices", 0)
            model_comps["hemorrhage"] = HemorrhageComparison(
                previous_available=False,
                current_available=True,
                comparison_status="first_available",
                positive_slices_current=c_pos,
                total_slices_current=c_tot,
                clinical_summary=f"First available Hemorrhage CT analysis ({c_pos}/{c_tot} positive slices)."
            )
        else:
            model_comps["hemorrhage"] = HemorrhageComparison(
                previous_available=prev_hem_avail,
                current_available=False,
                comparison_status="not_run",
                clinical_summary="Head CT hemorrhage study not indicated or run for current visit."
            )

        # -------------------------------------------------------------
        # Overall Summary & Classification
        # -------------------------------------------------------------
        overall_category = (
            "ACUTE_EXPANSION" if "ACUTE_EXPANSION" in category_flags
            else ("PROGRESSION" if "PROGRESSION" in category_flags
            else ("INITIAL_BASELINE" if not previous_result
            else "STABLE"))
        )
        
        overall_summary_lines = []
        for mod, comp in model_comps.items():
            if comp.comparison_status in ["compared", "first_available"]:
                overall_summary_lines.append(f"• {comp.clinical_summary}")
                
        overall_summary = "\n".join(overall_summary_lines) if overall_summary_lines else "No longitudinal changes detected."

        return ComparisonResult(
            patient_id=patient_id,
            previous_visit_id=previous_visit_id,
            current_visit_id=current_visit_id,
            generated_at=datetime.now().isoformat(),
            model_comparisons=model_comps,
            overall_comparison_summary=overall_summary,
            clinical_change_category=overall_category
        )

comparison_service = ComparisonEngineService()

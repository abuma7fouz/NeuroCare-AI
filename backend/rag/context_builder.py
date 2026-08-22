from typing import List, Dict, Any, Optional
from backend.rag.patient_retriever import patient_history_retriever
from backend.rag.guidelines_retriever import medical_guideline_retriever

class RAGContextBuilder:
    """
    Assembles structured context combining actual model outputs, comparison deltas,
    filtered patient history, and authenticated medical guidelines.
    """
    def build_context(
        self,
        patient_id: str,
        visit_id: str,
        patient_meta: Dict[str, Any],
        current_result: Optional[Dict[str, Any]] = None,
        previous_result: Optional[Dict[str, Any]] = None,
        comparison_result: Optional[Dict[str, Any]] = None,
        custom_query: Optional[str] = None
    ) -> Dict[str, Any]:
        # 1. Determine active clinical conditions
        conditions = []
        curr_norm = current_result.get("normalized_summary", {}) if current_result else {}
        
        alz_curr = curr_norm.get("alzheimer", {})
        strk_curr = curr_norm.get("stroke", {})
        hem_curr = curr_norm.get("hemorrhage", {})

        if alz_curr.get("available"):
            conditions.append("alzheimer")
        if strk_curr.get("available") or patient_meta.get("acute_condition") == "ischemic_stroke":
            conditions.append("stroke")
        if hem_curr.get("available") or patient_meta.get("acute_condition") == "intracranial_hemorrhage":
            conditions.append("hemorrhage")

        # 2. Formulate targeted search queries for RAG
        history_query = custom_query or f"patient {patient_id} medical history previous neurological events baseline condition stroke dementia"
        guideline_query = custom_query or f"{' '.join(conditions)} thrombolysis IVT microbleeds hemorrhage risk criteria"

        # 3. Retrieve Patient History (STRICT PATIENT ISOLATION)
        history_chunks = patient_history_retriever.retrieve(
            query=history_query,
            patient_id=patient_id,
            top_k=4
        )

        # 4. Retrieve Medical Guidelines
        guideline_chunks = medical_guideline_retriever.retrieve(
            query=guideline_query,
            conditions=conditions,
            top_k=4
        )

        # 5. Extract authoritatively preserved numerical measurements
        model_results_clean = {}
        if alz_curr.get("available"):
            vols = alz_curr.get("current_volumes", {})
            model_results_clean["alzheimer"] = {
                "available": True,
                "hippocampus_volume_ml": vols.get("hippocampus_ml"),
                "ventricles_volume_ml": vols.get("ventricles_ml"),
                "whole_brain_volume_ml": vols.get("whole_brain_ml"),
                "trajectory_assessment": alz_curr.get("progression", {}).get("first_to_last", {}).get("structural_deterioration_level", "Stable")
            }

        if strk_curr.get("available"):
            props = strk_curr.get("lesion_properties", {})
            model_results_clean["stroke"] = {
                "available": True,
                "lesion_detected": strk_curr.get("lesion_detected", False),
                "lesion_volume_ml": strk_curr.get("lesion_volume_ml", 0.0),
                "voxel_count": strk_curr.get("voxel_count", 0),
                "num_components": props.get("num_lesion_components", 1),
                "affected_slices": props.get("affected_slices_z", [])
            }

        if hem_curr.get("available"):
            model_results_clean["hemorrhage"] = {
                "available": True,
                "positive_slices_count": hem_curr.get("predicted_positive_slices_count", 0),
                "total_slices": hem_curr.get("num_slices", 0),
                "max_probabilities": hem_curr.get("max_probabilities_per_type", {}),
                "suspicious_slices": hem_curr.get("suspicious_slice_numbers", [])
            }

        # 6. Build the unified context object
        return {
            "patient": {
                "patient_id": patient_id,
                "name": patient_meta.get("name", f"Patient {patient_id}"),
                "age": patient_meta.get("age", "Unknown"),
                "sex": patient_meta.get("sex", "Unknown"),
                "baseline_condition": patient_meta.get("baseline", "Unknown"),
                "acute_condition": patient_meta.get("acute_condition", "None"),
            },
            "current_visit": {
                "visit_id": visit_id,
                "detected_conditions": conditions,
            },
            "current_model_results": model_results_clean,
            "previous_model_results": previous_result.get("normalized_summary", {}) if previous_result else {},
            "comparison": comparison_result or {},
            "patient_history_context": history_chunks,
            "medical_guidelines_context": guideline_chunks
        }

rag_context_builder = RAGContextBuilder()

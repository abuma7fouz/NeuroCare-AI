import os
import json
from pathlib import Path
from typing import List, Dict, Any, Optional
from backend.config import settings
from backend.rag.vectorstore import LocalVectorStore

class PatientHistoryRetriever:
    """
    RAG Retriever for PATIENT_HISTORY/
    Enforces MANDATORY PATIENT ISOLATION (never leaks across patient IDs).
    """
    def __init__(self, vectorstore: Optional[LocalVectorStore] = None):
        self.vectorstore = vectorstore or LocalVectorStore("patient_history_store")

    def index_patient_history(self, history_dir: Optional[Path] = None) -> int:
        base_dir = history_dir or settings.PATIENT_HISTORY_DIR
        if not base_dir.exists():
            return 0

        chunks_to_index = []

        # Iterate over all patient folders (P001..P006)
        for p_folder in base_dir.iterdir():
            if not p_folder.is_dir() or not p_folder.name.startswith("P"):
                continue

            patient_id = p_folder.name

            # 1. patient_profile.json
            prof_file = p_folder / "patient_profile.json"
            if prof_file.exists():
                try:
                    with open(prof_file, "r", encoding="utf-8") as f:
                        prof_data = json.load(f)
                    content = (
                        f"PATIENT PROFILE for {patient_id} ({prof_data.get('name', 'Unknown')}):\n"
                        f"Age: {prof_data.get('age')}, Sex: {prof_data.get('sex')}\n"
                        f"Baseline Condition: {prof_data.get('baseline_condition', prof_data.get('baseline', 'Unknown'))}\n"
                        f"Known Conditions: {prof_data.get('known_conditions', 'N/A')}\n"
                        f"Clinical Summary: {prof_data.get('clinical_notes', prof_data.get('medical_history_summary', ''))}"
                    )
                    chunks_to_index.append({
                        "id": f"{patient_id}_profile",
                        "content": content,
                        "metadata": {
                            "patient_id": patient_id,
                            "source_type": "patient_history",
                            "document_name": "patient_profile.json",
                            "section": "Demographics & Clinical Baseline"
                        }
                    })
                except Exception as e:
                    print(f"Error reading {prof_file}: {e}")

            # 2. case_metadata.json
            case_file = p_folder / "case_metadata.json"
            if case_file.exists():
                try:
                    with open(case_file, "r", encoding="utf-8") as f:
                        case_data = json.load(f)
                    content = (
                        f"CASE METADATA for {patient_id}:\n"
                        f"Condition: {case_data.get('condition', 'N/A')}\n"
                        f"Target Pathology: {case_data.get('target_pathology', 'N/A')}\n"
                        f"Clinical Scenario: {case_data.get('clinical_scenario', case_data.get('scenario_description', ''))}\n"
                        f"Presenting Symptoms: {case_data.get('presenting_symptoms', 'N/A')}"
                    )
                    chunks_to_index.append({
                        "id": f"{patient_id}_case_meta",
                        "content": content,
                        "metadata": {
                            "patient_id": patient_id,
                            "source_type": "patient_history",
                            "document_name": "case_metadata.json",
                            "section": "Clinical Case Context"
                        }
                    })
                except Exception as e:
                    print(f"Error reading {case_file}: {e}")

            # 3. Text files in root of patient folder & in medical_documents/
            text_files = list(p_folder.glob("*.txt"))
            doc_dir = p_folder / "medical_documents"
            if doc_dir.exists():
                text_files.extend(list(doc_dir.glob("*.txt")))

            seen_paths = set()
            for tf in text_files:
                if tf.name in seen_paths:
                    continue
                seen_paths.add(tf.name)

                try:
                    with open(tf, "r", encoding="utf-8") as f:
                        raw_text = f.read()

                    # Chunk by paragraphs / headers
                    paragraphs = [p.strip() for p in raw_text.split("\n\n") if len(p.strip()) > 30]
                    if not paragraphs:
                        paragraphs = [raw_text.strip()] if raw_text.strip() else []

                    for idx, para in enumerate(paragraphs):
                        doc_title = tf.stem.replace("_", " ").title()
                        chunks_to_index.append({
                            "id": f"{patient_id}_{tf.stem}_{idx}",
                            "content": f"PATIENT {patient_id} - {doc_title}:\n{para}",
                            "metadata": {
                                "patient_id": patient_id,
                                "source_type": "patient_history",
                                "document_name": tf.name,
                                "section": f"{doc_title} (Section {idx + 1})"
                            }
                        })
                except Exception as e:
                    print(f"Error indexing {tf}: {e}")

        # Index into vectorstore
        self.vectorstore.documents = []
        self.vectorstore.add_documents(chunks_to_index)
        return len(chunks_to_index)

    def retrieve(
        self,
        query: str,
        patient_id: str,
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Retrieves patient history chunks.
        MANDATORY: Filters strictly by patient_id.
        """
        # Ensure patient_id filter is strictly enforced
        results = self.vectorstore.search(
            query=query,
            metadata_filter={"patient_id": patient_id},
            top_k=top_k
        )

        formatted = []
        for r in results:
            meta = r.get("metadata", {})
            formatted.append({
                "patient_id": meta.get("patient_id"),
                "document_name": meta.get("document_name"),
                "section": meta.get("section"),
                "source_type": "patient_history",
                "relevance_score": r.get("relevance_score"),
                "content": r.get("content")
            })
        return formatted

patient_history_retriever = PatientHistoryRetriever()

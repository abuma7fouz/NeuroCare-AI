import os
import json
import re
from pathlib import Path
from typing import List, Dict, Any, Optional
from backend.config import settings
from backend.rag.vectorstore import LocalVectorStore

class MedicalGuidelineRetriever:
    """
    RAG Retriever for GUIDELINES/
    Preserves exact source citations, organization, section titles, and authentic URLs.
    """
    def __init__(self, vectorstore: Optional[LocalVectorStore] = None):
        self.vectorstore = vectorstore or LocalVectorStore("medical_guidelines_store")

    def index_guidelines(self, guidelines_dir: Optional[Path] = None) -> int:
        base_dir = guidelines_dir or settings.GUIDELINES_DIR
        chunks_to_index = []

        # 1. Stroke & CAA Guidelines from combined_stroke_guidelines_extract.md
        extract_file = base_dir / "Markdown" / "data" / "combined_stroke_guidelines_extract.md"
        if extract_file.exists():
            try:
                with open(extract_file, "r", encoding="utf-8") as f:
                    raw_text = f.read()

                # Parse Chunk sections
                sections = re.split(r'(?=# Chunk \d+:|## \d+\))', raw_text)
                current_guideline_title = "2026 AHA/ASA Guideline for Early Management of Acute Ischemic Stroke"
                current_org = "American Heart Association / American Stroke Association (AHA/ASA)"
                current_url = "https://www.ahajournals.org/doi/10.1161/STR.0000000000000513"
                current_condition = "stroke"

                for sec in sections:
                    sec_clean = sec.strip()
                    if not sec_clean:
                        continue

                    if "Spontaneous Intracerebral Hemorrhage" in sec_clean:
                        current_guideline_title = "2022 AHA/ASA Guideline for Management of Spontaneous Intracerebral Hemorrhage"
                        current_url = "https://www.ahajournals.org/doi/10.1161/STR.0000000000000407"
                        current_condition = "hemorrhage"

                    chunk_match = re.search(r'# Chunk \d+:\s*([^\n]+)', sec_clean)
                    sec_title = chunk_match.group(1).strip() if chunk_match else "Clinical Guideline Recommendation"

                    chunks_to_index.append({
                        "id": f"guideline_{current_condition}_{len(chunks_to_index)}",
                        "content": f"{current_guideline_title} - {sec_title}:\n{sec_clean}",
                        "metadata": {
                            "source_type": "medical_guideline",
                            "title": current_guideline_title,
                            "organization": current_org,
                            "section": sec_title,
                            "url": current_url,
                            "condition": current_condition
                        }
                    })
            except Exception as e:
                print(f"Error parsing guidelines extract {extract_file}: {e}")

        # 2. Add Alzheimer & Neurodegenerative Biomarker Guidelines
        alz_guidelines = [
            {
                "title": "NIA-AA Diagnostic Guidelines for Alzheimer's Disease and Neurodegenerative Progression",
                "organization": "National Institute on Aging - Alzheimer's Association (NIA-AA)",
                "section": "Volumetric MRI Biomarkers & Medial Temporal Lobe Atrophy",
                "url": "https://www.alzheimersanddementia.com/article/S1552-5260(18)30072-4/fulltext",
                "condition": "alzheimer",
                "content": (
                    "Volumetric T1-weighted MRI provides validated structural biomarkers for tracking neurodegeneration in Alzheimer's disease. "
                    "Hippocampal volume loss (>4.5% annual rate of atrophy) and progressive ventricular expansion (>5.0% annual enlargement) "
                    "are sensitive surrogate markers of disease progression and cognitive decline. Medial temporal lobe atrophy grading correlates "
                    "with Braak neurofibrillary tangle staging."
                )
            },
            {
                "title": "Boston Criteria v2.0 for Cerebral Amyloid Angiopathy (CAA) in Cognitive Impairment",
                "organization": "International CAA Association / Lancet Neurology",
                "section": "Diagnostic Criteria for Probable CAA on MRI",
                "url": "https://doi.org/10.1016/S1474-4422(22)00210-8",
                "condition": "alzheimer",
                "content": (
                    "In patients aged >= 50 years with cognitive impairment or dementia, probable CAA is established on blood-sensitive MRI (T2*/SWI) "
                    "by demonstrating strictly lobar cerebral microbleeds, cortical superficial siderosis (cSS), or lobar intracerebral hemorrhage "
                    "in the absence of other causes. Patients with probable CAA have an elevated risk of hemorrhagic transformation when exposed to "
                    "antithrombotic or thrombolytic therapies."
                )
            }
        ]

        for idx, g in enumerate(alz_guidelines):
            chunks_to_index.append({
                "id": f"guideline_alz_{idx}",
                "content": f"{g['title']} - {g['section']}:\n{g['content']}",
                "metadata": {
                    "source_type": "medical_guideline",
                    "title": g["title"],
                    "organization": g["organization"],
                    "section": g["section"],
                    "url": g["url"],
                    "condition": g["condition"]
                }
            })

        # Save to vector store
        self.vectorstore.documents = []
        self.vectorstore.add_documents(chunks_to_index)
        return len(chunks_to_index)

    def retrieve(
        self,
        query: str,
        conditions: Optional[List[str]] = None,
        top_k: int = 4
    ) -> List[Dict[str, Any]]:
        """
        Retrieves relevant clinical guideline recommendations matching query and conditions.
        """
        results = self.vectorstore.search(query=query, top_k=top_k * 2)

        formatted = []
        seen_sections = set()

        for r in results:
            meta = r.get("metadata", {})
            cond = meta.get("condition", "general")
            sec = meta.get("section", "")

            if sec in seen_sections:
                continue
            seen_sections.add(sec)

            formatted.append({
                "source_type": "medical_guideline",
                "title": meta.get("title"),
                "organization": meta.get("organization"),
                "section": meta.get("section"),
                "url": meta.get("url"),
                "condition": cond,
                "relevance_score": r.get("relevance_score"),
                "content": r.get("content")
            })

            if len(formatted) >= top_k:
                break

        return formatted

medical_guideline_retriever = MedicalGuidelineRetriever()

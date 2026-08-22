"""
Retriever Module for Patient RAG.
Executes Top-K semantic search over patient records with metadata filtering and latency tracking.
"""
import time
from typing import List, Dict, Any, Optional
from src.embeddings import PatientEmbeddings
from src.vectorstore import PatientVectorStore


class PatientRetriever:
    """Retrieves most relevant patient context chunks for clinical queries."""

    def __init__(self, vectorstore: PatientVectorStore, embeddings_engine: PatientEmbeddings, default_top_k: int = 4):
        self.vectorstore = vectorstore
        self.embeddings_engine = embeddings_engine
        self.default_top_k = default_top_k

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        patient_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """Retrieves top_k relevant chunks for a clinical question."""
        import re
        k = top_k or self.default_top_k
        start_time = time.perf_counter()

        detected_pid = patient_id
        if not detected_pid:
            match = re.search(r'\b(P00[1-6])\b', query, re.IGNORECASE)
            if match:
                detected_pid = match.group(1).upper()

        query_embedding = self.embeddings_engine.embed_query(query)

        where_clause = {"patient_id": detected_pid} if detected_pid else None

        results = self.vectorstore.collection.query(
            query_embeddings=[query_embedding],
            n_results=k,
            where=where_clause,
            include=["documents", "metadatas", "distances"]
        )

        latency_ms = (time.perf_counter() - start_time) * 1000.0

        hits = []
        if results and results.get("ids") and len(results["ids"]) > 0:
            ids = results["ids"][0]
            docs = results["documents"][0] if results.get("documents") else []
            metas = results["metadatas"][0] if results.get("metadatas") else []
            dists = results["distances"][0] if results.get("distances") else []

            for i in range(len(ids)):
                dist = dists[i] if i < len(dists) else 0.0
                # For cosine distance in ChromaDB: similarity = 1.0 - distance
                similarity = max(0.0, 1.0 - dist)
                meta = metas[i] if i < len(metas) else {}

                hits.append({
                    "chunk_id": ids[i],
                    "text": docs[i] if i < len(docs) else "",
                    "similarity_score": round(float(similarity), 4),
                    "distance": round(float(dist), 4),
                    "patient_id": meta.get("patient_id", "Unknown"),
                    "patient_name": meta.get("patient_name", "Unknown"),
                    "source_file": meta.get("source_file", "Unknown"),
                    "source_type": meta.get("source_type", "Unknown"),
                    "section": meta.get("section", "Unknown")
                })

        return {
            "query": query,
            "patient_filter": patient_id,
            "top_k": k,
            "retrieval_latency_ms": round(latency_ms, 2),
            "retrieved_chunks": hits
        }

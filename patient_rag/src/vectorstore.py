"""
ChromaDB Vector Store for Patient Clinical Records.
Persists vectors with full patient metadata (patient_id, source_file, section, chunk_id).
"""
import os
import chromadb
from chromadb.config import Settings
from typing import List, Dict, Any, Optional
from src.chunker import PatientChunk
from src.embeddings import PatientEmbeddings


class PatientVectorStore:
    """Manages persistent ChromaDB vector store for patient chunks."""

    def __init__(
        self,
        persist_dir: str = "vectorstores/patient_rag",
        collection_name: str = "patient_records",
        distance_metric: str = "cosine"
    ):
        self.persist_dir = os.path.abspath(persist_dir)
        os.makedirs(self.persist_dir, exist_ok=True)
        self.collection_name = collection_name
        self.distance_metric = distance_metric

        self.client = chromadb.PersistentClient(
            path=self.persist_dir,
            settings=Settings(anonymized_telemetry=False, is_persistent=True)
        )
        self.collection = self._get_or_create_collection()

    def _get_or_create_collection(self):
        """Initializes or retrieves the persistent collection with specified distance metric."""
        space = "cosine" if self.distance_metric == "cosine" else "l2"
        return self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": space}
        )

    def reset_collection(self) -> None:
        """Deletes and recreates the collection for a clean ingestion."""
        try:
            self.client.delete_collection(name=self.collection_name)
        except Exception:
            pass
        self.collection = self._get_or_create_collection()

    def add_chunks(self, chunks: List[PatientChunk], embeddings_engine: PatientEmbeddings) -> int:
        """Embeds and indexes patient chunks into ChromaDB."""
        if not chunks:
            return 0

        ids = [c.chunk_id for c in chunks]
        texts = [c.text for c in chunks]
        metadatas = [
            {
                "patient_id": c.patient_id,
                "patient_name": c.patient_name,
                "source_file": c.source_file,
                "source_type": c.source_type,
                "section": c.section,
                "char_count": c.char_count
            }
            for c in chunks
        ]

        embeddings = embeddings_engine.embed_texts(texts)

        # ChromaDB accepts python list of lists
        emb_list = embeddings.tolist()

        self.collection.add(
            ids=ids,
            embeddings=emb_list,
            documents=texts,
            metadatas=metadatas
        )

        return len(ids)

    def count(self) -> int:
        """Returns total vectors indexed."""
        return self.collection.count()

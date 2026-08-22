"""Persistent ChromaDB vector store manager for multi-model RAG pipelines."""
import os
import json
import shutil
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import chromadb
from chromadb.config import Settings

from src.preprocessing.chunker import DocumentChunk
from src.utils.logger import logger
from src.utils.metrics_tracker import MetricsTracker

class ChromaVectorStore:
    """Encapsulates ChromaDB persistent collections separated by pipeline and embedding model."""

    def __init__(self, base_dir: str | Path, pipeline: str, model_slug: str):
        self.base_dir = Path(base_dir)
        self.pipeline = pipeline  # "pdf" or "markdown"
        self.model_slug = model_slug  # "all-MiniLM-L6-v2", "multilingual-e5-large", "bge-m3"
        self.persist_dir = (self.base_dir / self.pipeline / self.model_slug).resolve()
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        
        collection_name = f"{self.pipeline}_{self.model_slug.replace('-', '_').replace('.', '_')}"
        logger.info(f"Initializing ChromaDB vector store at: {self.persist_dir} (Collection: {collection_name})")
        
        self.client = chromadb.PersistentClient(path=str(self.persist_dir))
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine", "pipeline": self.pipeline, "embedding_model": self.model_slug}
        )

    def add_chunks(self, chunks: List[DocumentChunk], embeddings: List[List[float]]) -> None:
        """Adds chunks and their pre-computed embeddings to ChromaDB with flattened metadata."""
        if not chunks or not embeddings:
            logger.warning("No chunks or embeddings to add to vector store.")
            return

        if len(chunks) != len(embeddings):
            raise ValueError(f"Mismatch: {len(chunks)} chunks vs {len(embeddings)} embeddings.")

        ids = [c.chunk_id for c in chunks]
        texts = [c.text for c in chunks]
        metadatas = []
        for c in chunks:
            meta = {
                "chunk_id": str(c.chunk_id),
                "source": str(c.source),
                "document_name": str(c.document_name),
                "pipeline": str(c.pipeline),
                "page_start": int(c.page_start) if c.page_start is not None else -1,
                "page_end": int(c.page_end) if c.page_end is not None else -1,
                "pages_str": ",".join(map(str, c.pages)) if c.pages else "",
                "section": str(c.section or ""),
                "token_count": int(c.token_count),
                "character_count": int(c.character_count),
                "embedding_model": str(self.model_slug)
            }
            metadatas.append(meta)

        # Batch insert to avoid hitting size limits
        batch_size = 200
        logger.info(f"Inserting {len(chunks)} chunks into ChromaDB collection '{self.collection.name}'...")
        for i in range(0, len(chunks), batch_size):
            end = min(i + batch_size, len(chunks))
            self.collection.add(
                ids=ids[i:end],
                documents=texts[i:end],
                embeddings=embeddings[i:end],
                metadatas=metadatas[i:end]
            )

        logger.info(f"Successfully inserted {len(chunks)} records. Total collection count: {self.collection.count()}")

    def query(self, query_embedding: List[float], top_k: int = 5) -> List[Dict[str, Any]]:
        """Queries the vector store using a pre-computed query embedding."""
        res = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, max(1, self.collection.count())),
            include=["documents", "metadatas", "distances"]
        )

        results: List[Dict[str, Any]] = []
        if not res or not res["ids"] or not res["ids"][0]:
            return results

        ids = res["ids"][0]
        docs = res["documents"][0] if res["documents"] else []
        metas = res["metadatas"][0] if res["metadatas"] else []
        dists = res["distances"][0] if res["distances"] else []

        for idx in range(len(ids)):
            dist = dists[idx] if idx < len(dists) else 0.0
            # Cosine distance to similarity: similarity = 1.0 - distance
            similarity = 1.0 - float(dist)
            meta = metas[idx] if idx < len(metas) else {}
            
            pages = []
            if meta.get("pages_str"):
                pages = [int(p) for p in meta["pages_str"].split(",") if p]

            results.append({
                "chunk_id": ids[idx],
                "text": docs[idx] if idx < len(docs) else "",
                "score": float(similarity),
                "distance": float(dist),
                "source": meta.get("source", ""),
                "document_name": meta.get("document_name", ""),
                "pipeline": meta.get("pipeline", self.pipeline),
                "page_start": meta.get("page_start") if meta.get("page_start", -1) != -1 else None,
                "page_end": meta.get("page_end") if meta.get("page_end", -1) != -1 else None,
                "pages": pages,
                "section": meta.get("section", ""),
                "token_count": meta.get("token_count", 0),
                "embedding_model": self.model_slug
            })

        return results

    def count(self) -> int:
        return self.collection.count()

    def get_storage_size_bytes(self) -> int:
        return MetricsTracker.get_directory_size_bytes(str(self.persist_dir))

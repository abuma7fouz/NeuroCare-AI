"""PDF Persistent Vector Store Manager using ChromaDB."""
import os
from pathlib import Path
from typing import List, Dict, Any, Optional
import chromadb

class PDFVectorStore:
    """Encapsulates persistent ChromaDB collections specifically for PDF RAG."""

    def __init__(self, base_dir: Path, model_slug: str):
        self.base_dir = Path(base_dir)
        self.model_slug = model_slug
        self.persist_dir = (self.base_dir / self.model_slug).resolve()
        self.persist_dir.mkdir(parents=True, exist_ok=True)

        collection_name = f"pdf_{self.model_slug.replace('-', '_').replace('.', '_')}"
        self.client = chromadb.PersistentClient(path=str(self.persist_dir))
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine", "pipeline": "pdf", "embedding_model": self.model_slug}
        )

    def add_chunks(self, chunks: List[Dict[str, Any]], embeddings: List[List[float]]) -> None:
        """Adds document chunks and pre-computed embeddings into ChromaDB."""
        if not chunks or not embeddings:
            return

        ids = [c["chunk_id"] for c in chunks]
        texts = [c["text"] for c in chunks]
        metadatas = [
            {
                "chunk_id": str(c.get("chunk_id", "")),
                "source": str(c.get("source", "")),
                "document_name": str(c.get("document_name", "")),
                "pages_str": ",".join(map(str, c.get("pages", []))),
                "token_count": int(c.get("token_count", 0)),
                "embedding_model": str(self.model_slug)
            }
            for c in chunks
        ]

        batch_size = 200
        for i in range(0, len(chunks), batch_size):
            end = min(i + batch_size, len(chunks))
            self.collection.add(
                ids=ids[i:end],
                documents=texts[i:end],
                embeddings=embeddings[i:end],
                metadatas=metadatas[i:end]
            )

    def query(self, query_embedding: List[float], top_k: int = 5) -> List[Dict[str, Any]]:
        """Queries the vector store using a pre-computed query embedding."""
        total_items = self.collection.count()
        if total_items == 0:
            return []

        res = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, total_items),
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
                "pages": pages,
                "token_count": meta.get("token_count", 0),
                "embedding_model": self.model_slug
            })

        return results

    def count(self) -> int:
        return self.collection.count()

    def get_storage_size_bytes(self) -> int:
        total = 0
        for path in self.persist_dir.rglob('*'):
            if path.is_file():
                total += path.stat().st_size
        return total

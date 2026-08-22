import os
import json
import math
import re
from pathlib import Path
from typing import List, Dict, Any, Optional
from backend.config import settings

class LocalVectorStore:
    """
    Modular, lightweight, persistent local vector store with strict metadata filtering.
    Operates 100% offline with zero external network dependencies.
    """
    def __init__(self, collection_name: str, storage_dir: Optional[Path] = None):
        self.collection_name = collection_name
        self.storage_dir = storage_dir or (settings.RAG_VECTORSTORE_DIR / collection_name)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.index_file = self.storage_dir / "index.json"
        
        self.documents: List[Dict[str, Any]] = []
        self._vocabulary: Dict[str, int] = {}
        self._idf: Dict[str, float] = {}
        self.load()

    def _tokenize(self, text: str) -> List[str]:
        text = text.lower()
        tokens = re.findall(r'\b[a-zA-Z0-9_\-\.]{2,}\b', text)
        return tokens

    def _compute_tf(self, tokens: List[str]) -> Dict[str, float]:
        tf = {}
        for t in tokens:
            tf[t] = tf.get(t, 0) + 1
        length = len(tokens) or 1
        return {k: v / length for k, v in tf.items()}

    def build_index(self):
        """Builds TF-IDF representations across all indexed chunks."""
        doc_count = len(self.documents)
        if doc_count == 0:
            return

        df = {}
        for doc in self.documents:
            tokens = set(self._tokenize(doc["content"]))
            for t in tokens:
                df[t] = df.get(t, 0) + 1

        self._idf = {
            token: math.log((1 + doc_count) / (1 + count)) + 1.0
            for token, count in df.items()
        }

        # Store precomputed vectors
        for doc in self.documents:
            tokens = self._tokenize(doc["content"])
            tf = self._compute_tf(tokens)
            vec = {t: tf_val * self._idf.get(t, 1.0) for t, tf_val in tf.items()}
            # Normalize vector
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            doc["_vector"] = {k: v / norm for k, v in vec.items()}

    def add_documents(self, docs: List[Dict[str, Any]]):
        """
        Adds documents to collection.
        Each doc must have 'content' and 'metadata'.
        """
        for doc in docs:
            doc_entry = {
                "id": doc.get("id", f"{self.collection_name}_{len(self.documents)}_{int(math.sin(len(self.documents))*10000)}"),
                "content": doc.get("content", ""),
                "metadata": doc.get("metadata", {})
            }
            self.documents.append(doc_entry)
        self.build_index()
        self.save()

    def search(
        self,
        query: str,
        metadata_filter: Optional[Dict[str, Any]] = None,
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Searches the collection with mandatory metadata filtering.
        """
        if not self.documents:
            return []

        q_tokens = self._tokenize(query)
        q_tf = self._compute_tf(q_tokens)
        q_vec = {t: tf_val * self._idf.get(t, 1.0) for t, tf_val in q_tf.items()}
        q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0
        q_vec = {k: v / q_norm for k, v in q_vec.items()}

        results = []
        for doc in self.documents:
            meta = doc.get("metadata", {})
            
            # Apply strict metadata filtering
            if metadata_filter:
                match = True
                for k, v in metadata_filter.items():
                    if meta.get(k) != v:
                        match = False
                        break
                if not match:
                    continue

            # Compute Cosine Similarity
            doc_vec = doc.get("_vector", {})
            score = sum(q_val * doc_vec.get(term, 0.0) for term, q_val in q_vec.items())
            
            # Direct keyword matching boost
            for q_term in q_tokens:
                if q_term in doc["content"].lower():
                    score += 0.05

            results.append({
                "id": doc["id"],
                "content": doc["content"],
                "metadata": meta,
                "relevance_score": round(float(score), 4)
            })

        # Sort descending by relevance score
        results.sort(key=lambda x: x["relevance_score"], reverse=True)
        return results[:top_k]

    def save(self):
        data = {
            "collection_name": self.collection_name,
            "document_count": len(self.documents),
            "documents": [
                {
                    "id": d["id"],
                    "content": d["content"],
                    "metadata": d["metadata"]
                }
                for d in self.documents
            ]
        }
        with open(self.index_file, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    def load(self):
        if self.index_file.exists():
            try:
                with open(self.index_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    self.documents = data.get("documents", [])
                self.build_index()
            except Exception as e:
                print(f"Error loading vectorstore {self.collection_name}: {e}")
                self.documents = []

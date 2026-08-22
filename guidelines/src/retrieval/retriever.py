"""Retriever module connecting embedding models and persistent vector stores."""
import time
from typing import List, Dict, Any, Optional
from src.embeddings.base import BaseEmbedder
from src.vectorstore.vector_store import ChromaVectorStore
from src.utils.logger import logger

class RAGRetriever:
    """Retrieves top-K relevant chunks for a user query using identical model embeddings."""

    def __init__(self, embedder: BaseEmbedder, vector_store: ChromaVectorStore, top_k: int = 5):
        self.embedder = embedder
        self.vector_store = vector_store
        self.top_k = top_k

    def retrieve(self, query: str, top_k: Optional[int] = None) -> Dict[str, Any]:
        """Performs end-to-end vector search for a query and measures retrieval latency."""
        k = top_k or self.top_k
        start_time = time.perf_counter()
        
        # 1. Embed query
        query_vec = self.embedder.embed_query(query)
        
        # 2. Vector search in ChromaDB
        chunks = self.vector_store.query(query_embedding=query_vec, top_k=k)
        
        latency_ms = (time.perf_counter() - start_time) * 1000.0

        return {
            "query": query,
            "top_k": k,
            "retrieved_chunks": chunks,
            "retrieval_latency_ms": round(latency_ms, 2),
            "embedding_model": self.embedder.display_name,
            "pipeline": self.vector_store.pipeline
        }

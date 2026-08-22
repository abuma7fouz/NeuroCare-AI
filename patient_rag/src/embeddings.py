"""
Embedding Module for Patient RAG.
Uses sentence-transformers/all-MiniLM-L6-v2 (ONE selected embedding model).
"""
import os
import torch
import numpy as np
from typing import List, Union
from sentence_transformers import SentenceTransformer

# Enforce OpenMP duplicate runtime fix on Windows if needed
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


class PatientEmbeddings:
    """Manages embedding generation using sentence-transformers/all-MiniLM-L6-v2."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str = "cuda",
        normalize: bool = True,
        batch_size: int = 32
    ):
        self.model_name = model_name
        self.normalize = normalize
        self.batch_size = batch_size
        self.device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        self._load_model()

    def _load_model(self) -> None:
        """Loads the sentence-transformer model."""
        self.model = SentenceTransformer(self.model_name, device=self.device)
        self.dimension = self.model.get_sentence_embedding_dimension()

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """Embeds a list of document chunk texts."""
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)

        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=False,
            normalize_embeddings=self.normalize,
            convert_to_numpy=True
        )
        return embeddings

    def embed_query(self, query: str) -> List[float]:
        """Embeds a single query string."""
        embedding = self.model.encode(
            query,
            show_progress_bar=False,
            normalize_embeddings=self.normalize,
            convert_to_numpy=True
        )
        return embedding.tolist()

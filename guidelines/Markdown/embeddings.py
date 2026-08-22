"""Markdown Pipeline Embeddings: MiniLM-L6-v2, Multilingual-E5-Large, and BGE-M3."""
import os
from typing import List, Optional
import torch
from sentence_transformers import SentenceTransformer

# Windows HuggingFace and OpenMP settings
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
if not os.environ.get("HF_HOME"):
    os.environ["HF_HOME"] = "D:/hf_cache"
os.environ["TRANSFORMERS_CACHE"] = os.environ["HF_HOME"]

class SentenceTransformerEmbedder:
    """Wrapper for sentence-transformers embedding models with normalization and device management."""

    def __init__(
        self,
        model_name: str,
        display_name: str,
        dimension: int,
        batch_size: int = 32,
        device: str = "cuda",
        query_prefix: str = "",
        passage_prefix: str = "",
        max_seq_length: Optional[int] = None
    ):
        self.model_name = model_name
        self.display_name = display_name
        self.dimension = dimension
        self.batch_size = batch_size
        self.device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        self.query_prefix = query_prefix
        self.passage_prefix = passage_prefix
        self.max_seq_length = max_seq_length
        self._load_model()

    def _load_model(self) -> None:
        print(f"Loading embedding model '{self.model_name}' on device '{self.device}'...")
        self.model = SentenceTransformer(self.model_name, device=self.device, trust_remote_code=True)
        if self.max_seq_length:
            self.model.max_seq_length = self.max_seq_length
        actual_dim = self.model.get_sentence_embedding_dimension()
        if actual_dim != self.dimension:
            self.dimension = actual_dim

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        formatted = [f"{self.passage_prefix}{t}" if self.passage_prefix else t for t in texts]
        embeddings = self.model.encode(
            formatted,
            batch_size=self.batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True
        )
        return embeddings.tolist()

    def embed_query(self, query: str) -> List[float]:
        formatted = f"{self.query_prefix}{query}" if self.query_prefix else query
        vec = self.model.encode(
            formatted,
            normalize_embeddings=True,
            convert_to_numpy=True
        )
        return vec.tolist()

class MiniLMEmbedder(SentenceTransformerEmbedder):
    """Model 1: sentence-transformers/all-MiniLM-L6-v2 (384d)."""
    def __init__(self, device: str = "cuda"):
        super().__init__(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            display_name="MiniLM-L6-v2",
            dimension=384,
            batch_size=32,
            max_seq_length=512,
            device=device
        )

class MultilingualE5Embedder(SentenceTransformerEmbedder):
    """Model 2: intfloat/multilingual-e5-large (1024d) with prefix formatting."""
    def __init__(self, device: str = "cuda"):
        super().__init__(
            model_name="intfloat/multilingual-e5-large",
            display_name="multilingual-e5-large",
            dimension=1024,
            batch_size=16,
            max_seq_length=512,
            device=device,
            query_prefix="query: ",
            passage_prefix="passage: "
        )

class BGEM3Embedder(SentenceTransformerEmbedder):
    """Model 3: BAAI/bge-m3 (1024d) multi-granularity multilingual retrieval model."""
    def __init__(self, device: str = "cuda"):
        super().__init__(
            model_name="BAAI/bge-m3",
            display_name="bge-m3",
            dimension=1024,
            batch_size=16,
            max_seq_length=8192,
            device=device
        )

def get_embedder(model_key: str, device: str = "cuda") -> SentenceTransformerEmbedder:
    """Factory to return the appropriate embedder by key."""
    key = model_key.lower().replace("-", "_")
    if "minilm" in key:
        return MiniLMEmbedder(device=device)
    elif "e5" in key:
        return MultilingualE5Embedder(device=device)
    elif "bge" in key or "m3" in key:
        return BGEM3Embedder(device=device)
    else:
        raise ValueError(f"Unknown embedding model: {model_key}")

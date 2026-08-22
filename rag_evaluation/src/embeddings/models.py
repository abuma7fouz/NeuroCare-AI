"""Concrete embedding model implementations for MiniLM, Multilingual-E5, and BGE-M3."""
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
from typing import List, Dict, Any, Optional
from tqdm import tqdm
import torch
from sentence_transformers import SentenceTransformer

from src.embeddings.base import BaseEmbedder
from src.config.config import EmbeddingModelConfig
from src.utils.logger import logger

class SentenceTransformerEmbedder(BaseEmbedder):
    """Generic SentenceTransformer wrapper with normalization and batching."""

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
        super().__init__(model_name, display_name, dimension, batch_size, device)
        self.query_prefix = query_prefix
        self.passage_prefix = passage_prefix
        self.max_seq_length = max_seq_length
        self._load_model()

    def _load_model(self) -> None:
        """Loads model to the chosen device with fallback to CPU if CUDA is unavailable."""
        target_device = self.device
        if target_device == "cuda" and not torch.cuda.is_available():
            logger.warning(f"CUDA requested for {self.model_name} but not available. Falling back to CPU.")
            target_device = "cpu"

        logger.info(f"Loading embedding model '{self.model_name}' on device '{target_device}'...")
        self.model = SentenceTransformer(self.model_name, device=target_device, trust_remote_code=True)
        
        if self.max_seq_length:
            self.model.max_seq_length = self.max_seq_length

        actual_dim = self.model.get_sentence_embedding_dimension()
        if actual_dim != self.dimension:
            logger.warning(f"Expected dimension {self.dimension}, model reported {actual_dim}. Updating to {actual_dim}.")
            self.dimension = actual_dim

        logger.info(f"Loaded '{self.display_name}'. Dimension: {self.dimension}, Max Seq Length: {self.model.max_seq_length}")

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embeds document texts with passage prefix if configured and returns normalized vectors."""
        if not texts:
            return []

        formatted_texts = [f"{self.passage_prefix}{t}" if self.passage_prefix else t for t in texts]
        
        logger.info(f"Generating embeddings for {len(formatted_texts)} texts with '{self.display_name}' (batch_size={self.batch_size})...")
        embeddings = self.model.encode(
            formatted_texts,
            batch_size=self.batch_size,
            show_progress_bar=True,
            normalize_embeddings=True,
            convert_to_numpy=True
        )
        return embeddings.tolist()

    def embed_query(self, query: str) -> List[float]:
        """Embeds a single query with query prefix if configured."""
        formatted_query = f"{self.query_prefix}{query}" if self.query_prefix else query
        vec = self.model.encode(
            formatted_query,
            normalize_embeddings=True,
            convert_to_numpy=True
        )
        return vec.tolist()

class MiniLMEmbedder(SentenceTransformerEmbedder):
    """Model 1: Lightweight sentence-transformers baseline."""
    def __init__(self, config: Optional[EmbeddingModelConfig] = None):
        cfg = config or EmbeddingModelConfig(
            name="sentence-transformers/all-MiniLM-L6-v2",
            display_name="MiniLM-L6-v2",
            dimension=384,
            batch_size=32,
            max_seq_length=512,
            device="cuda"
        )
        super().__init__(
            model_name=cfg.name,
            display_name=cfg.display_name,
            dimension=cfg.dimension,
            batch_size=cfg.batch_size,
            device=cfg.device,
            query_prefix=cfg.query_prefix,
            passage_prefix=cfg.passage_prefix,
            max_seq_length=cfg.max_seq_length
        )

class MultilingualE5Embedder(SentenceTransformerEmbedder):
    """Model 2: Multilingual E5 Large model with query/passage prefixes."""
    def __init__(self, config: Optional[EmbeddingModelConfig] = None):
        cfg = config or EmbeddingModelConfig(
            name="intfloat/multilingual-e5-large",
            display_name="multilingual-e5-large",
            dimension=1024,
            batch_size=16,
            max_seq_length=512,
            device="cuda",
            query_prefix="query: ",
            passage_prefix="passage: "
        )
        super().__init__(
            model_name=cfg.name,
            display_name=cfg.display_name,
            dimension=cfg.dimension,
            batch_size=cfg.batch_size,
            device=cfg.device,
            query_prefix=cfg.query_prefix,
            passage_prefix=cfg.passage_prefix,
            max_seq_length=cfg.max_seq_length
        )

class BGEM3Embedder(SentenceTransformerEmbedder):
    """Model 3: Advanced multi-lingual & multi-functional retrieval model."""
    def __init__(self, config: Optional[EmbeddingModelConfig] = None):
        cfg = config or EmbeddingModelConfig(
            name="BAAI/bge-m3",
            display_name="bge-m3",
            dimension=1024,
            batch_size=16,
            max_seq_length=8192,
            device="cuda"
        )
        super().__init__(
            model_name=cfg.name,
            display_name=cfg.display_name,
            dimension=cfg.dimension,
            batch_size=cfg.batch_size,
            device=cfg.device,
            query_prefix=cfg.query_prefix,
            passage_prefix=cfg.passage_prefix,
            max_seq_length=cfg.max_seq_length
        )

class EmbedderFactory:
    """Factory to instantiate the appropriate embedder."""

    @staticmethod
    def create(model_key: str, config_map: Optional[Dict[str, EmbeddingModelConfig]] = None) -> BaseEmbedder:
        key_lower = model_key.lower().replace("-", "_")
        cfg = config_map.get(key_lower) if config_map else None

        if "minilm" in key_lower:
            return MiniLMEmbedder(cfg)
        elif "e5" in key_lower:
            return MultilingualE5Embedder(cfg)
        elif "bge" in key_lower or "m3" in key_lower:
            return BGEM3Embedder(cfg)
        else:
            if cfg:
                return SentenceTransformerEmbedder(
                    model_name=cfg.name,
                    display_name=cfg.display_name,
                    dimension=cfg.dimension,
                    batch_size=cfg.batch_size,
                    device=cfg.device,
                    query_prefix=cfg.query_prefix,
                    passage_prefix=cfg.passage_prefix,
                    max_seq_length=cfg.max_seq_length
                )
            raise ValueError(f"Unknown embedding model identifier: {model_key}")

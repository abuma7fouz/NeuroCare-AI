"""Abstract base class for embedding models."""
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
import os

class BaseEmbedder(ABC):
    """Abstract base embedder interface."""

    def __init__(self, model_name: str, display_name: str, dimension: int, batch_size: int = 32, device: str = "cuda"):
        self.model_name = model_name
        self.display_name = display_name
        self.dimension = dimension
        self.batch_size = batch_size
        self.device = device
        self._initialize_environment()

    def _initialize_environment(self) -> None:
        """Sets safe PyTorch / OpenMP / HuggingFace settings."""
        os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
        if not os.environ.get("HF_HOME"):
            os.environ["HF_HOME"] = "D:/hf_cache"

    @abstractmethod
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embeds a list of document texts."""
        pass

    @abstractmethod
    def embed_query(self, query: str) -> List[float]:
        """Embeds a single search query."""
        pass

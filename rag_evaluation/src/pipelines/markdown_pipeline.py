"""Pipeline 2: Ingestion, Chunking, Embedding, and Indexing for Markdown guidelines."""
import time
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from src.config.config import AppConfig
from src.data_loader.markdown_loader import MarkdownLoader, LoadedMarkdown
from src.preprocessing.chunker import DocumentChunker, DocumentChunk
from src.embeddings.base import BaseEmbedder
from src.vectorstore.vector_store import ChromaVectorStore
from src.utils.logger import logger
from src.utils.metrics_tracker import MetricsTracker

class MarkdownPipeline:
    """Markdown Pipeline: Loads Markdown guideline, chunks it, embeds with model, stores in separate vector store."""

    def __init__(self, config: AppConfig):
        self.config = config
        self.loader = MarkdownLoader(base_dir=config.pdf_dir)
        self.chunker = DocumentChunker(
            target_chunk_tokens=config.chunk_size_tokens,
            overlap_tokens=config.chunk_overlap_tokens,
            min_chunk_tokens=config.min_chunk_size_tokens
        )

    def prepare_chunks(self) -> List[DocumentChunk]:
        """Loads the Markdown document and chunks it."""
        logger.info("=== Starting Markdown Pipeline Chunk Preparation ===")
        loaded_md = self.loader.load_markdown(self.config.markdown_file)
        chunks = self.chunker.chunk_markdown(loaded_md)
        logger.info(f"Markdown Pipeline produced {len(chunks)} chunks.")
        return chunks

    def build_index(
        self,
        embedder: BaseEmbedder,
        chunks: Optional[List[DocumentChunk]] = None
    ) -> Tuple[ChromaVectorStore, Dict[str, Any]]:
        """Embeds Markdown chunks and persists them in a model-specific Chroma collection."""
        if chunks is None:
            chunks = self.prepare_chunks()

        model_slug = embedder.display_name.replace(" ", "_")
        logger.info(f"Building Markdown Vector Index for Model: '{embedder.display_name}' ({len(chunks)} chunks)...")

        # Initialize vector store
        vector_store = ChromaVectorStore(
            base_dir=self.config.vectorstore_base_dir,
            pipeline="markdown",
            model_slug=model_slug
        )

        texts = [c.text for c in chunks]

        start_time = time.perf_counter()
        embeddings = embedder.embed_documents(texts)
        embed_duration_sec = time.perf_counter() - start_time

        # Insert into ChromaDB
        insert_start = time.perf_counter()
        vector_store.add_chunks(chunks, embeddings)
        insert_duration_sec = time.perf_counter() - insert_start

        total_storage_bytes = vector_store.get_storage_size_bytes()
        throughput = len(chunks) / embed_duration_sec if embed_duration_sec > 0 else 0.0

        stats = {
            "pipeline": "markdown",
            "model_name": embedder.model_name,
            "display_name": embedder.display_name,
            "embedding_dimension": embedder.dimension,
            "total_chunks": len(chunks),
            "embedding_time_sec": round(embed_duration_sec, 2),
            "indexing_time_sec": round(insert_duration_sec, 2),
            "throughput_chunks_per_sec": round(throughput, 2),
            "vector_db_size_bytes": total_storage_bytes,
            "vector_db_size_formatted": MetricsTracker.format_bytes(total_storage_bytes)
        }

        logger.info(f"Markdown Index Built for '{embedder.display_name}'. Stats: {stats}")
        return vector_store, stats

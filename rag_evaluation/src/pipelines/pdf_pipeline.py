"""Pipeline 1: Ingestion, Chunking, Embedding, and Indexing for both PDF guidelines."""
import time
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from src.config.config import AppConfig, EmbeddingModelConfig
from src.data_loader.pdf_loader import PDFLoader, LoadedPDF
from src.preprocessing.chunker import DocumentChunker, DocumentChunk
from src.embeddings.base import BaseEmbedder
from src.vectorstore.vector_store import ChromaVectorStore
from src.utils.logger import logger
from src.utils.metrics_tracker import MetricsTracker

class PDFPipeline:
    """PDF Pipeline: Loads 2 PDFs separately, chunks them, combines chunks into ONE shared vector store."""

    def __init__(self, config: AppConfig):
        self.config = config
        self.loader = PDFLoader(data_dir=config.pdf_dir)
        self.chunker = DocumentChunker(
            target_chunk_tokens=config.chunk_size_tokens,
            overlap_tokens=config.chunk_overlap_tokens,
            min_chunk_tokens=config.min_chunk_size_tokens
        )

    def prepare_chunks(self) -> List[DocumentChunk]:
        """Loads both PDFs separately, chunks them, and combines all chunks."""
        logger.info("=== Starting PDF Pipeline Chunk Preparation ===")
        all_chunks: List[DocumentChunk] = []

        for pdf_filename in self.config.pdf_files:
            pdf_path = self.config.pdf_dir / pdf_filename
            logger.info(f"Ingesting PDF: {pdf_filename}")
            loaded_pdf = self.loader.load_pdf(pdf_path)
            doc_chunks = self.chunker.chunk_pdf(loaded_pdf)
            all_chunks.extend(doc_chunks)
            logger.info(f"PDF '{pdf_filename}' produced {len(doc_chunks)} chunks (Total so far: {len(all_chunks)})")

        logger.info(f"PDF Pipeline Chunking Complete. Combined Total Chunks: {len(all_chunks)}")
        return all_chunks

    def build_index(
        self,
        embedder: BaseEmbedder,
        chunks: Optional[List[DocumentChunk]] = None
    ) -> Tuple[ChromaVectorStore, Dict[str, Any]]:
        """Embeds combined PDF chunks and persists them in a model-specific Chroma collection."""
        if chunks is None:
            chunks = self.prepare_chunks()

        model_slug = embedder.display_name.replace(" ", "_")
        logger.info(f"Building PDF Vector Index for Model: '{embedder.display_name}' ({len(chunks)} chunks)...")

        # Initialize vector store
        vector_store = ChromaVectorStore(
            base_dir=self.config.vectorstore_base_dir,
            pipeline="pdf",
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
            "pipeline": "pdf",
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

        logger.info(f"PDF Index Built for '{embedder.display_name}'. Stats: {stats}")
        return vector_store, stats

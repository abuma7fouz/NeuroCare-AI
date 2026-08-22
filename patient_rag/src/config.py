"""
Configuration module for the 6-Patient RAG pipeline.
"""
import os
import yaml
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional

# Enforce OpenMP duplicate runtime fix on Windows if needed
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


@dataclass
class DatasetConfig:
    raw_data_dir: str
    cohort_manifest: str
    patient_ids: List[str]
    included_files: List[str]
    excluded_dirs: List[str]
    excluded_files: List[str]


@dataclass
class ChunkingConfig:
    max_chunk_size: int = 800
    chunk_overlap: int = 100
    preserve_sections: bool = True
    include_patient_header: bool = True


@dataclass
class EmbeddingConfig:
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    dimension: int = 384
    normalize_embeddings: bool = True
    batch_size: int = 32
    device: str = "cuda"


@dataclass
class VectorstoreConfig:
    persist_directory: str = "vectorstores/patient_rag"
    collection_name: str = "patient_records"
    distance_metric: str = "cosine"


@dataclass
class RetrievalConfig:
    top_k: int = 4
    min_similarity_threshold: float = 0.0


@dataclass
class GeneratorConfig:
    model_name: str = "google/flan-t5-base"
    max_new_tokens: int = 256
    temperature: float = 0.0
    do_sample: bool = False
    device: str = "cuda"


@dataclass
class EvaluationConfig:
    dataset_path: str = "evaluation_dataset/patient_questions.json"
    metrics: List[str] = field(default_factory=lambda: ["context_precision", "context_recall", "faithfulness"])
    relevance_threshold: float = 0.40
    coverage_threshold: float = 0.45
    faithfulness_threshold: float = 0.50


@dataclass
class PathsConfig:
    processed_dir: str = "processed"
    processed_chunks_file: str = "processed/processed_chunks.json"
    results_dir: str = "results"
    experiment_result_file: str = "results/experiment_result.json"
    reports_dir: str = "reports"
    final_report_file: str = "reports/final_evaluation_report.md"


@dataclass
class AppConfig:
    dataset: DatasetConfig
    chunking: ChunkingConfig
    embedding: EmbeddingConfig
    vectorstore: VectorstoreConfig
    retrieval: RetrievalConfig
    generator: GeneratorConfig
    evaluation: EvaluationConfig
    paths: PathsConfig

    @classmethod
    def from_yaml(cls, yaml_path: str = "config.yaml") -> "AppConfig":
        if not os.path.exists(yaml_path):
            raise FileNotFoundError(f"Configuration file not found at: {yaml_path}")

        with open(yaml_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)

        return cls(
            dataset=DatasetConfig(**data.get("dataset", {})),
            chunking=ChunkingConfig(**data.get("chunking", {})),
            embedding=EmbeddingConfig(**data.get("embedding", {})),
            vectorstore=VectorstoreConfig(**data.get("vectorstore", {})),
            retrieval=RetrievalConfig(**data.get("retrieval", {})),
            generator=GeneratorConfig(**data.get("generator", {})),
            evaluation=EvaluationConfig(**data.get("evaluation", {})),
            paths=PathsConfig(**data.get("paths", {}))
        )

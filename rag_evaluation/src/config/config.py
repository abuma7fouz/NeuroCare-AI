"""Configuration loader and schema definition."""
import os
import yaml
from pathlib import Path
from typing import Dict, Any, List
from dataclasses import dataclass, field

@dataclass
class EmbeddingModelConfig:
    name: str
    display_name: str
    dimension: int
    batch_size: int = 32
    max_seq_length: int = 512
    device: str = "cuda"
    query_prefix: str = ""
    passage_prefix: str = ""

@dataclass
class AppConfig:
    raw_config: Dict[str, Any]
    pdf_dir: Path
    pdf_files: List[str]
    markdown_file: Path
    chunk_size_tokens: int
    chunk_overlap_tokens: int
    min_chunk_size_tokens: int
    embedding_models: Dict[str, EmbeddingModelConfig]
    vectorstore_base_dir: Path
    top_k: int
    similarity_metric: str
    gen_model_name: str
    gen_max_new_tokens: int
    gen_temperature: float
    gen_device: str
    eval_dataset_path: Path
    results_dir: Path
    reports_dir: Path
    eval_metrics: List[str]

    @classmethod
    def load(cls, config_path: str = "config.yaml") -> "AppConfig":
        """Loads YAML configuration file and resolves relative paths."""
        path = Path(config_path)
        if not path.exists():
            # Try looking in parent directory or current directory
            alt_path = Path(__file__).resolve().parents[2] / config_path
            if alt_path.exists():
                path = alt_path
            else:
                raise FileNotFoundError(f"Configuration file not found at: {config_path}")

        base_dir = path.parent.resolve()
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)

        # Apply environment configurations
        env_cfg = data.get("environment", {})
        if "hf_home" in env_cfg:
            hf_path = env_cfg["hf_home"]
            os.environ["HF_HOME"] = hf_path
            os.environ["TRANSFORMERS_CACHE"] = hf_path
            Path(hf_path).mkdir(parents=True, exist_ok=True)
        
        if "kmp_duplicate_lib_ok" in env_cfg:
            os.environ["KMP_DUPLICATE_LIB_OK"] = str(env_cfg["kmp_duplicate_lib_ok"])

        # Models mapping
        models = {}
        for key, m_data in data.get("embedding_models", {}).items():
            models[key] = EmbeddingModelConfig(
                name=m_data["name"],
                display_name=m_data.get("display_name", key),
                dimension=m_data["dimension"],
                batch_size=m_data.get("batch_size", 32),
                max_seq_length=m_data.get("max_seq_length", 512),
                device=m_data.get("device", "cuda"),
                query_prefix=m_data.get("query_prefix", ""),
                passage_prefix=m_data.get("passage_prefix", "")
            )

        data_sec = data.get("data", {})
        chunk_sec = data.get("chunking", {})
        vec_sec = data.get("vectorstore", {})
        ret_sec = data.get("retrieval", {})
        gen_sec = data.get("generation", {})
        eval_sec = data.get("evaluation", {})

        return cls(
            raw_config=data,
            pdf_dir=(base_dir / data_sec.get("pdf_dir", "../data")).resolve(),
            pdf_files=data_sec.get("pdf_files", []),
            markdown_file=(base_dir / data_sec.get("markdown_file", "../data/combined_stroke_guidelines_extract.md")).resolve(),
            chunk_size_tokens=chunk_sec.get("chunk_size_tokens", 512),
            chunk_overlap_tokens=chunk_overlap_tokens if (chunk_overlap_tokens := chunk_sec.get("chunk_overlap_tokens")) else 64,
            min_chunk_size_tokens=chunk_sec.get("min_chunk_size_tokens", 50),
            embedding_models=models,
            vectorstore_base_dir=(base_dir / vec_sec.get("base_dir", "./vectorstores")).resolve(),
            top_k=ret_sec.get("top_k", 5),
            similarity_metric=ret_sec.get("similarity_metric", "cosine"),
            gen_model_name=gen_sec.get("model_name", "Qwen/Qwen2.5-0.5B-Instruct"),
            gen_max_new_tokens=gen_sec.get("max_new_tokens", 256),
            gen_temperature=gen_sec.get("temperature", 0.0),
            gen_device=gen_sec.get("device", "cuda"),
            eval_dataset_path=(base_dir / eval_sec.get("dataset_path", "./evaluation_dataset/questions.json")).resolve(),
            results_dir=(base_dir / eval_sec.get("results_dir", "./results")).resolve(),
            reports_dir=(base_dir / eval_sec.get("reports_dir", "./reports")).resolve(),
            eval_metrics=eval_sec.get("metrics", ["context_precision", "context_recall", "faithfulness"])
        )

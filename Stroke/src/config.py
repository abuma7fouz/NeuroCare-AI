"""
Configuration for Stroke MRI Lesion Segmentation Pipeline.
Single source of truth for Production (NVAUTO-BEST2) and Research Benchmark configurations.
All paths are relative to PROJECT_ROOT.
"""
import os
from pathlib import Path

# Project root
PROJECT_ROOT = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Data and weights paths
DATA_DIR = PROJECT_ROOT / "SOOP_4_cases"
WEIGHTS_DIR = PROJECT_ROOT / "weights"
RESULTS_DIR = PROJECT_ROOT / "results"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

# Benchmark and selected output directories
BENCHMARK_DIR = RESULTS_DIR / "benchmark"
SELECTED_DIR = RESULTS_DIR / "selected"
CACHE_DIR = BENCHMARK_DIR / "cache"

# NVAUTO TorchScript model directories
NVAUTO_TS_DIR = WEIGHTS_DIR / "NVAUTO" / "ts"

# =========================================================================
# PRODUCTION CONFIGURATION (Selected from Exhaustive 15-Model Benchmark)
# =========================================================================
PRODUCTION_CONFIG_NAME = "NVAUTO-BEST2"
PRODUCTION_MODEL_INDICES = [2, 9]
PRODUCTION_MODEL_NAMES = ["model2.ts", "model9.ts"]
PRODUCTION_MODEL_PATHS = [NVAUTO_TS_DIR / f"model{i}.ts" for i in PRODUCTION_MODEL_INDICES]

# Benchmark metrics for production reference
PRODUCTION_METRICS = {
    "mean_dice": 0.7569,
    "worst_case_dice": 0.6675,
    "mean_volume_error_ml": 1.623,
    "approx_inference_time_sec": 115.34,
    "speedup_vs_15_model": 8.2,
    "models": ["model2", "model9"],
}

# =========================================================================
# RESEARCH / BENCHMARK CONFIGURATION
# =========================================================================
BENCHMARK_MODELS = [NVAUTO_TS_DIR / f"model{i}.ts" for i in range(15)]
NVAUTO_MODELS = BENCHMARK_MODELS
CASES = ["sub-1", "sub-10", "sub-100", "sub-1000"]


def get_case_paths(case_id: str) -> dict:
    """Return standard file paths for a SOOP benchmark case."""
    case_dir = DATA_DIR / case_id
    paths = {
        "flair": case_dir / "anat" / f"{case_id}_FLAIR.nii.gz",
        "adc": case_dir / "dwi" / f"{case_id}_rec-ADC_dwi.nii.gz",
        "dwi": case_dir / "dwi" / f"{case_id}_rec-TRACE_dwi.nii.gz",
        "trace": case_dir / "dwi" / f"{case_id}_rec-TRACE_dwi.nii.gz",
        "ground_truth": case_dir / "labels" / f"{case_id}_space-TRACE_desc-lesionAcute_mask.nii.gz",
    }
    return paths


def get_case_benchmark_dir(case_id: str) -> Path:
    """Return the benchmark results directory for a case."""
    d = BENCHMARK_DIR / case_id
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_cache_dir() -> Path:
    """Return directory for caching intermediate probability maps."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR


def get_output_dir(case_name: str = "case_001") -> Path:
    """Return output directory for a production inference run."""
    d = OUTPUTS_DIR / case_name
    d.mkdir(parents=True, exist_ok=True)
    return d


def validate_case_files(case_id: str) -> dict:
    """Check which input files exist for a case."""
    paths = get_case_paths(case_id)
    status = {}
    for key, path in paths.items():
        status[key] = {"path": str(path), "exists": path.exists()}
    return status

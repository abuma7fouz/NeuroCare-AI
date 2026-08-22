"""RAG Evaluation System Source Package."""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
if not os.environ.get("HF_HOME"):
    os.environ["HF_HOME"] = "D:/hf_cache"
os.environ["TRANSFORMERS_CACHE"] = os.environ["HF_HOME"]

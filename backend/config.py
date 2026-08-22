import os
from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load environment from backend/.env if present
env_path = PROJECT_ROOT / "backend" / ".env"
if env_path.exists():
    load_dotenv(dotenv_path=env_path)
else:
    load_dotenv()

class Settings:
    PROJECT_NAME: str = "NeuroCare AI"
    VERSION: str = "1.0.0"
    API_PREFIX: str = "/api"

    
    # Paths
    PROJECT_ROOT: Path = PROJECT_ROOT
    NEW_PATIENT_INPUTS_DIR: Path = PROJECT_ROOT / "NEW_PATIENT_INPUTS"
    AUTOMATION_OUTPUTS_DIR: Path = PROJECT_ROOT / "AUTOMATION_OUTPUTS"
    COHORT_MANIFEST_PATH: Path = PROJECT_ROOT / "NEW_PATIENT_INPUTS" / "cohort_manifest.json"
    PATIENT_HISTORY_DIR: Path = PROJECT_ROOT / "PATIENT_HISTORY"
    GUIDELINES_DIR: Path = PROJECT_ROOT / "guidelines"
    RAG_VECTORSTORE_DIR: Path = PROJECT_ROOT / "backend" / "rag" / "vectorstores"
    
    # LLM Settings
    LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "agentrouter")
    AGENTROUTER_API_KEY: str = os.getenv("AGENTROUTER_API_KEY", "")
    AGENTROUTER_MODEL: str = os.getenv("AGENTROUTER_MODEL", "gpt-5.6-sol")
    LLM_MODEL: str = os.getenv("AGENTROUTER_MODEL", "gpt-5.6-sol")
    AGENTROUTER_BASE_URL: str = (os.getenv("AGENTROUTER_BASE_URL") or os.getenv("AGENTROUTER_URL") or "https://agentrouter.org/v1").strip().rstrip("/")

    
    # Secondary / Alternative Providers
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
    ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY", "")
    GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
    OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    CUSTOM_LLM_URL: str = os.getenv("CUSTOM_LLM_URL", "")
    CUSTOM_LLM_API_KEY: str = os.getenv("CUSTOM_LLM_API_KEY", "")
    
    # CORS
    CORS_ORIGINS: list[str] = [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
        "*"
    ]

settings = Settings()

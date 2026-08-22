import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.rag.patient_retriever import patient_history_retriever
from backend.rag.guidelines_retriever import medical_guideline_retriever

def run_indexing():
    print("========================================")
    print("INDEXING DUAL RAG SOURCES")
    print("========================================")
    
    # 1. Index Patient History
    print("\n[1/2] Indexing PATIENT_HISTORY/ ...")
    h_count = patient_history_retriever.index_patient_history()
    print(f"[OK] Indexed {h_count} patient history chunks across cohort patients (P001-P006).")
    
    # 2. Index Medical Guidelines
    print("\n[2/2] Indexing GUIDELINES/ ...")
    g_count = medical_guideline_retriever.index_guidelines()
    print(f"[OK] Indexed {g_count} medical guideline chunks (Stroke, ICH, CAA, Alzheimer's).")
    
    print("\n========================================")
    print(f"RAG INDEXING COMPLETE: {h_count + g_count} Total Chunks Indexed.")
    print("========================================")

if __name__ == "__main__":
    run_indexing()

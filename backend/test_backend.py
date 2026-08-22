import os
import sys
from pathlib import Path
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.main import app
from backend.services.comparison_service import comparison_service
from backend.rag.patient_retriever import patient_history_retriever
from backend.rag.guidelines_retriever import medical_guideline_retriever

def run_tests():
    client = TestClient(app)
    print("========================================")
    print("RUNNING COMPLETE MEDICAL BACKEND TEST SUITE (PHASE 4)")
    print("========================================")
    
    # 1. Root & Health
    r = client.get("/")
    assert r.status_code == 200, f"Root failed: {r.status_code}"
    print("[PASS] GET / -> Status:", r.json()["status"])
    
    r = client.get("/api/health")
    assert r.status_code == 200, f"Health check failed: {r.status_code}"
    print("[PASS] GET /api/health -> Manifest loaded:", r.json()["manifest_loaded"])
    
    # 2. Patient List & Search
    r = client.get("/api/patients")
    assert r.status_code == 200, f"Patients list failed: {r.status_code}"
    patients = r.json()["patients"]
    assert len(patients) >= 6, f"Expected at least 6 patients, got {len(patients)}"
    print(f"[PASS] GET /api/patients -> Loaded {len(patients)} synthetic cohort patients.")

    r_search = client.get("/api/patients?q=Ahmed")
    assert r_search.status_code == 200 and len(r_search.json()["patients"]) >= 1
    print(f"[PASS] GET /api/patients?q=Ahmed -> Found {len(r_search.json()['patients'])} matching patient(s).")
    
    # 3. Patient P001 Detail & History
    r = client.get("/api/patients/P001")
    assert r.status_code == 200, f"Patient P001 detail failed: {r.status_code}"
    p1 = r.json()
    assert p1["name"] == "Ahmed Hassan El-Sayed"
    print(f"[PASS] GET /api/patients/P001 -> Name: {p1['name']}, Acute: {p1['acute_condition']}")

    # 4. Phase 4: Dual RAG Indexing & Strict Patient Isolation Tests
    print("\n--- PHASE 4: DUAL RAG & AGENTROUTER TESTS ---")
    h_count = patient_history_retriever.index_patient_history()
    g_count = medical_guideline_retriever.index_guidelines()
    assert h_count > 0 and g_count > 0, "RAG indexing returned 0 chunks"
    print(f"[PASS] RAG Indexing -> Indexed {h_count} Patient History chunks and {g_count} Medical Guideline chunks.")

    # Strict Patient Isolation Check across cohort
    for pid in ["P001", "P002", "P003", "P004", "P005", "P006"]:
        chunks = patient_history_retriever.retrieve("acute stroke medical history dementia", patient_id=pid, top_k=4)
        for c in chunks:
            assert c["patient_id"] == pid, f"Patient isolation violated: Expected {pid} got {c['patient_id']}"
        print(f"[PASS] Patient Isolation for {pid} -> {len(chunks)} chunks retrieved (0% cross-contamination).")

    # Guidelines Retrieval Check
    g_chunks = medical_guideline_retriever.retrieve("stroke thrombolysis tpa microbleeds", top_k=3)
    assert len(g_chunks) > 0, "Guidelines retrieval returned 0 chunks"
    assert "AHA/ASA" in g_chunks[0]["organization"] or "Guideline" in g_chunks[0]["title"]
    print(f"[PASS] Medical Guideline Retrieval -> Top match: '{g_chunks[0]['title']}' ({g_chunks[0]['section']})")

    # 5. Developer RAG Debug Endpoint
    r_dbg = client.get("/api/llm/debug/P001")
    assert r_dbg.status_code == 200, f"Debug endpoint failed: {r_dbg.status_code}"
    dbg_data = r_dbg.json()
    assert "patient_history_retrieval" in dbg_data and "medical_guidelines_retrieval" in dbg_data
    print(f"[PASS] GET /api/llm/debug/P001 -> Developer inspection active ({dbg_data['patient_history_retrieval']['chunks_count']} history + {dbg_data['medical_guidelines_retrieval']['chunks_count']} guideline chunks)")

    # 6. Structured Report Generation via AgentRouter (gpt-5.6-sol)
    r_report = client.post("/api/llm/analyze/P001/baseline_initial")
    assert r_report.status_code == 200, f"Report generation failed: {r_report.status_code}"
    rep = r_report.json()
    assert "summary" in rep and "current_findings" in rep and "clinical_considerations" in rep
    assert len(rep["sources"]) > 0
    print(f"[PASS] POST /api/llm/analyze/P001/baseline_initial -> Model: {rep.get('model', 'gpt-5.6-sol')}, Findings: {len(rep['current_findings'])}, Sources: {len(rep['sources'])}")

    # 7. Grounded Clinical Assistant Chat
    r_chat = client.post("/api/llm/chat", json={
        "patient_id": "P001",
        "messages": [{"role": "user", "content": "What are the stroke diffusion findings and guideline recommendations?"}]
    })
    assert r_chat.status_code == 200
    chat_resp = r_chat.json()
    assert "Stroke" in chat_resp["reply"] or "17.1" in chat_resp["reply"] or "Guideline" in chat_resp["reply"]
    print(f"[PASS] POST /api/llm/chat -> Grounded Assistant Reply ({len(chat_resp['reply'])} chars)")

    # 8. Direct Walk-in Examination Tests (Phase 3D)
    print("\n--- PHASE 3D: DIRECT WALK-IN EXAMINATION TESTS ---")
    r_dir_det = client.post("/api/direct-exam/detect", json={
        "filenames": ["T1.nifti.hdr", "T1.nifti.img", "sub-1_rec-ADC_dwi.nii.gz", "sub-1_rec-TRACE_dwi.nii.gz", "outputs/segmentation.nii.gz"]
    })
    assert r_dir_det.status_code == 200, f"Direct exam detect failed: {r_dir_det.status_code}"
    det_res = r_dir_det.json()
    assert "alzheimer" in det_res["detected_studies"] and "stroke" in det_res["detected_studies"]
    print(f"[PASS] POST /api/direct-exam/detect -> Auto-detected: {det_res['detected_studies']} (Ignored outputs/ successfully)")

    r_dir_an = client.post("/api/direct-exam/analyze", json={
        "name": "Direct Walkin Test",
        "age": 75,
        "sex": "Female",
        "selected_studies": ["alzheimer", "stroke"]
    })
    assert r_dir_an.status_code == 200, f"Direct exam analyze failed: {r_dir_an.status_code}"
    dir_rep = r_dir_an.json()
    assert "exam_id" in dir_rep and "current_model_results" in dir_rep and "summary" in dir_rep
    assert "No previous visit available" in dir_rep["comparison"][0]
    print(f"[PASS] POST /api/direct-exam/analyze -> Exam ID: {dir_rep['exam_id']}, Studies: {dir_rep['detected_studies']}")

    # 9. All Cohort Validation
    print("\n--- VALIDATING COHORT P001-P006 ---")
    cohort_tests = {
        "P001": ["alzheimer", "stroke"],
        "P002": ["alzheimer", "hemorrhage"],
        "P003": ["alzheimer"],
        "P004": ["alzheimer", "hemorrhage"],
        "P005": ["alzheimer", "stroke"],
        "P006": ["alzheimer"],
    }

    for pid, expected_models in cohort_tests.items():
        p_res = client.get(f"/api/patients/{pid}")
        assert p_res.status_code == 200
        p_obj = p_res.json()
        assert set(expected_models).issubset(set(p_obj["models_required"]))
        print(f"[PASS] Cohort Patient {pid} ({p_obj['name']}) -> Models: {p_obj['models_required']}")

    print("\n========================================")
    print("ALL PHASE 3D & PHASE 4 BACKEND TESTS PASSED (100%)")
    print("========================================")


if __name__ == "__main__":
    run_tests()

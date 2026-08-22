# 6-Patient RAG Evaluation Report

**Generated:** 2026-08-20 12:05:42  
**Cohort:** 6 Synthetic Patients (`P001` - `P006`)  
**Project:** Independent `patient_rag` Architecture

---

## Executive Summary

| Parameter | Value |
|:---|:---|
| **Selected Embedding Model** | `sentence-transformers/all-MiniLM-L6-v2` (384-d dense) |
| **Vector Store** | ChromaDB Persistent Index (`vectorstores/patient_rag`) |
| **Generator Model** | `google/flan-t5-base` |
| **Retrieval Top-K** | `4` |
| **Total Indexed Chunks** | `98` |
| **Evaluation Questions** | `15` |
| **Mean Context Precision** | **`0.6482`** |
| **Mean Context Recall** | **`0.7044`** |
| **Mean Faithfulness** | **`1.0000`** |

---

## 1. Dataset Inspection & Ingestion Architecture

### Ingested Clinical Records:
- `medical_history.txt`: Complete patient medical records including Chief Complaint, HPI, PMH, Medications, Allergies, Family/Social History, and Functional Status.
- `clinical_timeline.txt`: Dated chronological disease trajectory and acute presentation events.
- `medication_history.txt`: Active medications and discontinued/titrated history.
- `previous_alzheimer_assessment.txt`: Detailed MMSE domain scores, clock drawing tests, and caregiver reports.
- `previous_stroke_history.txt` / `previous_neurological_events.txt`: Cerebrovascular event summaries and risk factors.
- `patient_profile.json`: Structured demographic and clinical profile.

### Excluded Non-Clinical / Duplicate Files:
- `medical_documents/` folder: **Excluded** (exact duplicate copies of root text files; exclusion prevents retrieval pollution).
- `previous_imaging/` folder: **Excluded** (binary NIfTI image data).
- `case_metadata.json`: **Excluded** (technical ML pipeline file paths and flags).

---

## 2. Chunking & Patient Provenance

Every chunk preserves complete clinical provenance:
- `patient_id`
- `patient_name`
- `source_file`
- `source_type`
- `section`
- `chunk_id`

### Chunk Distribution Across Cohort:
| Patient ID   |   Indexed Chunks |
|--------------|------------------|
| P001         |               19 |
| P002         |               17 |
| P003         |               14 |
| P004         |               18 |
| P005         |               16 |
| P006         |               14 |

---

## 3. Embedding Model Selection Rationale

- **Model**: `sentence-transformers/all-MiniLM-L6-v2`
- **Architecture**: 384-dimensional dense transformer embedding model with cosine similarity.
- **Rationale**:
  1. **Optimal for Clinical Records**: Dense representations accurately match structured medical concepts, medications, and event timestamps.
  2. **Efficiency**: Instantaneous vector calculations with minimal CPU/GPU overhead.
  3. **Standard Alignment**: Matches proven semantic retrieval patterns without requiring multi-model benchmarking bloat.

---

## 4. Evaluation Results Per Question

| ID           | Patient   | Question                                              |   Precision@K |   Recall |   Faithfulness | Ret Lat   | Gen Lat   |
|--------------|-----------|-------------------------------------------------------|---------------|----------|----------------|-----------|-----------|
| Q_P001_01    | P001      | What acute symptoms caused patient P001 Ahmed Hass... |        0.4167 |   1      |              1 | 37.6ms    | 506.6ms   |
| Q_P001_02    | P001      | What is the baseline Alzheimer's diagnosis year an... |        1      |   0.75   |              1 | 7.0ms     | 174.5ms   |
| Q_P001_03    | P001      | What known drug allergies does patient P001 have, ... |        1      |   1      |              1 | 5.9ms     | 267.9ms   |
| Q_P002_01    | P002      | What were the vital signs and initial clinical pre... |        0.5    |   0.4    |              1 | 6.2ms     | 161.6ms   |
| Q_P002_02    | P002      | What documented drug allergy does patient P002 hav... |        1      |   1      |              1 | 5.8ms     | 144.4ms   |
| Q_P002_03    | P002      | What chronic medical conditions are documented in ... |        1      |   1      |              1 | 6.8ms     | 337.2ms   |
| Q_P003_01    | P003      | What was the chief complaint and reason for presen... |        0.25   |   0.5    |              1 | 5.6ms     | 117.8ms   |
| Q_P003_02    | P003      | What is the living arrangement and caregiver suppo... |        0.5    |   0.3333 |              1 | 5.7ms     | 780.0ms   |
| Q_P004_01    | P004      | What anticoagulation medication is patient P004 Sa... |        0.75   |   0.75   |              1 | 5.8ms     | 134.8ms   |
| Q_P004_02    | P004      | What acute symptoms and vital signs were documente... |        0      |   0      |              1 | 5.7ms     | 144.5ms   |
| Q_P005_01    | P005      | What were the acute stroke symptoms and estimated ... |        0.5    |   0.8333 |              1 | 6.2ms     | 636.7ms   |
| Q_P005_02    | P005      | What vascular and metabolic medical conditions are... |        0.8056 |   1      |              1 | 6.4ms     | 261.5ms   |
| Q_P006_01    | P006      | What cognitive symptoms and neighborhood incidents... |        1      |   1      |              1 | 5.8ms     | 103.6ms   |
| Q_P006_02    | P006      | What active medications is patient P006 currently ... |        1      |   1      |              1 | 6.2ms     | 241.7ms   |
| Q_CONTROL_01 | P001      | What chemotherapy regimen did patient P001 receive... |        0      |   0      |              1 | 6.4ms     | 286.3ms   |

---

## 5. Detailed Q&A and Grounding Samples

### [Q_P001_01] Patient P001 - Ahmed Hassan El-Sayed
- **Question:** What acute symptoms caused patient P001 Ahmed Hassan El-Sayed to be brought to the emergency department, and what was the onset time?
- **Reference Answer:** Patient P001 Ahmed Hassan El-Sayed experienced sudden onset of right-sided weakness, right arm drop, and slurred speech/difficulty speaking at approximately 14:30 on 2026-08-19.
- **Generated Answer:** Sudden right-sided weakness and slurred speech
- **Metrics:** Precision@K = `0.4167` | Recall = `1.0000` | Faithfulness = `1.0000`
- **Retrieved Chunk IDs:** P001_medical_history_previous_neurological_events_010, P001_medical_history_functional_status_009, P001_medical_history_chief_complaint_002, P001_medical_history_history_of_present_illness_003

### [Q_P001_02] Patient P001 - Ahmed Hassan El-Sayed
- **Question:** What is the baseline Alzheimer's diagnosis year and most recent MMSE score for patient P001?
- **Reference Answer:** Patient P001 was diagnosed with Alzheimer's disease in 2020 (moderate stage) and had an MMSE score of 18/30 at his last assessment on 2026-03-15.
- **Generated Answer:** 2024-06-20
- **Metrics:** Precision@K = `1.0000` | Recall = `0.7500` | Faithfulness = `1.0000`
- **Retrieved Chunk IDs:** P001_alzheimer_assessment_cognitive_and_functional_scores_001, P001_alzheimer_assessment_clinical_impression_and_caregiver_report_002, P001_medical_history_previous_imaging_011, P001_clinical_timeline_acute_presentation_timeline_002

### [Q_P001_03] Patient P001 - Ahmed Hassan El-Sayed
- **Question:** What known drug allergies does patient P001 have, and what was the reaction?
- **Reference Answer:** Patient P001 has a documented allergy to Penicillin, which caused a reported rash in childhood.
- **Generated Answer:** I do not have sufficient information in the provided context to answer this question.
- **Metrics:** Precision@K = `1.0000` | Recall = `1.0000` | Faithfulness = `1.0000`
- **Retrieved Chunk IDs:** P001_medical_history_allergies_006, P001_medical_history_medications_005, P001_medication_history_previous_medications_history_002, P001_medication_history_current_medications_001

### [Q_P002_01] Patient P002 - Maryam Abdel-Rahman Khalil
- **Question:** What were the vital signs and initial clinical presentation when EMS arrived for patient P002 Maryam Abdel-Rahman Khalil?
- **Reference Answer:** On EMS arrival, patient P002 had a Glasgow Coma Scale (GCS) of 9 (E2V2M5) and blood pressure of 210/115 mmHg after being found semi-conscious, vomiting, with left-sided limb rigidity.
- **Generated Answer:** vomiting and suspected seizure activity
- **Metrics:** Precision@K = `0.5000` | Recall = `0.4000` | Faithfulness = `1.0000`
- **Retrieved Chunk IDs:** P002_medical_history_social_history_008, P002_clinical_timeline_acute_presentation_timeline_002, P002_medical_history_demographics_header_001, P002_medical_history_chief_complaint_002

### [Q_P002_02] Patient P002 - Maryam Abdel-Rahman Khalil
- **Question:** What documented drug allergy does patient P002 have and what reaction did it cause?
- **Reference Answer:** Patient P002 has a documented allergy to Sulfa drugs, which caused anaphylaxis documented in 1995.
- **Generated Answer:** Sulfa drugs
- **Metrics:** Precision@K = `1.0000` | Recall = `1.0000` | Faithfulness = `1.0000`
- **Retrieved Chunk IDs:** P002_medical_history_allergies_006, P002_medical_history_medications_005, P002_medication_history_current_medications_001, P002_medical_history_past_medical_history_004

### [Q_P002_03] Patient P002 - Maryam Abdel-Rahman Khalil
- **Question:** What chronic medical conditions are documented in the past medical history of patient P002?
- **Reference Answer:** Patient P002 has a history of moderate-severe Alzheimer's disease (diagnosed 2018), poorly controlled Hypertension (diagnosed 2003), Chronic kidney disease Stage 3a (eGFR 52), Osteoporosis (diagnosed 2016), Depression, and Hypothyroidism.
- **Generated Answer:** Alzheimer's Disease, hypertension, chronic kidney disease, Stage 3a (eGFR 52)
- **Metrics:** Precision@K = `1.0000` | Recall = `1.0000` | Faithfulness = `1.0000`
- **Retrieved Chunk IDs:** P002_medical_history_past_medical_history_004, P002_medical_history_family_history_007, P002_medical_history_social_history_008, P002_medical_history_functional_status_009

### [Q_P003_01] Patient P003 - Youssef Ibrahim Mansour
- **Question:** What was the chief complaint and reason for presentation for patient P003 Youssef Ibrahim Mansour?
- **Reference Answer:** Patient P003 presented for a scheduled routine outpatient neurology follow-up visit for Alzheimer's disease monitoring with no acute complaints.
- **Generated Answer:** No acute complaints
- **Metrics:** Precision@K = `0.2500` | Recall = `0.5000` | Faithfulness = `1.0000`
- **Retrieved Chunk IDs:** P003_medical_history_demographics_header_001, P003_medical_history_family_history_007, P003_patient_profile_demographic_and_clinical_profile_001, P003_medical_history_chief_complaint_002

### [Q_P003_02] Patient P003 - Youssef Ibrahim Mansour
- **Question:** What is the living arrangement and caregiver support structure for patient P003?
- **Reference Answer:** Patient P003 is a retired pharmacist and widower who lives alone in an apartment building where his daughter Hoda also resides on a different floor; she checks on him twice daily and manages his pill organizer.
- **Generated Answer:** Independent with basic ADLs. Requires supervision for medication management (daughter uses pill organizer). Able to prepare simple meals. No longer drives (voluntarily stopped 2024). MMSE 20/30 at last assessment (2026-02-08).
- **Metrics:** Precision@K = `0.5000` | Recall = `0.3333` | Faithfulness = `1.0000`
- **Retrieved Chunk IDs:** P003_alzheimer_assessment_clinical_impression_and_caregiver_report_002, P003_medical_history_functional_status_009, P003_medical_history_family_history_007, P003_medical_history_past_medical_history_004

### [Q_P004_01] Patient P004 - Samira Nabil Farouk
- **Question:** What anticoagulation medication is patient P004 Samira Nabil Farouk taking and what was her recent INR level?
- **Reference Answer:** Patient P004 is taking Warfarin 5 mg PO daily (target INR 2.0–3.0) for atrial fibrillation, with her last INR checked on 2026-08-15 being 2.8.
- **Generated Answer:** Warfarin.
- **Metrics:** Precision@K = `0.7500` | Recall = `0.7500` | Faithfulness = `1.0000`
- **Retrieved Chunk IDs:** P004_medical_history_medications_005, P004_medical_history_past_medical_history_004, P004_medical_history_family_history_007, P004_medication_history_current_medications_001

### [Q_P004_02] Patient P004 - Samira Nabil Farouk
- **Question:** What acute symptoms and vital signs were documented in the emergency presentation and history of present illness for patient P004 on 2026-08-20?
- **Reference Answer:** Patient P004 developed sudden severe headache at 03:45 on 2026-08-20, vomited twice, was unable to move her left arm with left hemiparesis, had GCS 12, blood pressure 195/105 mmHg, and heart rate 92 bpm.
- **Generated Answer:** MMSE 15/30
- **Metrics:** Precision@K = `0.0000` | Recall = `0.0000` | Faithfulness = `1.0000`
- **Retrieved Chunk IDs:** P004_medical_history_past_medical_history_004, P004_medical_history_family_history_007, P004_medical_history_functional_status_009, P004_medical_history_social_history_008

### [Q_P005_01] Patient P005 - Khaled Mustafa Osman
- **Question:** What were the acute stroke symptoms and estimated NIH Stroke Scale score for patient P005 Khaled Mustafa Osman?
- **Reference Answer:** Patient P005 developed sudden left facial droop, slurred speech, and left arm/leg weakness while eating breakfast at approximately 09:00 on 2026-08-19, with an estimated NIH Stroke Scale score of 10.
- **Generated Answer:** No headache reported. No vomiting. No loss of consciousness. No seizure activity. Wife called emergency services. EMS arrived within 15 minutes. NIH Stroke Scale estimated at 10.
- **Metrics:** Precision@K = `0.5000` | Recall = `0.8333` | Faithfulness = `1.0000`
- **Retrieved Chunk IDs:** P005_patient_profile_demographic_and_clinical_profile_001, P005_medical_history_history_of_present_illness_003, P005_medical_history_family_history_007, P005_medical_history_past_medical_history_004

### [Q_P005_02] Patient P005 - Khaled Mustafa Osman
- **Question:** What vascular and metabolic medical conditions are documented in patient P005's past history?
- **Reference Answer:** Patient P005 has a history of mild Alzheimer's disease (diagnosed 2023), Hypertension (diagnosed 2005), Type 2 Diabetes Mellitus (diagnosed 2010), Peripheral artery disease with claudication (diagnosed 2020), and former heavy smoking.
- **Generated Answer:** hypertension, type 2 diabetes, and peripheral vascular disease
- **Metrics:** Precision@K = `0.8056` | Recall = `1.0000` | Faithfulness = `1.0000`
- **Retrieved Chunk IDs:** P005_medical_history_past_medical_history_004, P005_medical_history_family_history_007, P005_clinical_timeline_chronological_history_001, P005_stroke_history_neurological_and_stroke_profile_001

### [Q_P006_01] Patient P006 - Nadia Saeed Abdallah
- **Question:** What cognitive symptoms and neighborhood incidents prompted the clinic visit for patient P006 Nadia Saeed Abdallah?
- **Reference Answer:** Patient P006 had two recent episodes of becoming disoriented and getting lost while walking to the nearby market in her Luxor neighborhood, and forgot her son's birthday for the first time.
- **Generated Answer:** getting lost
- **Metrics:** Precision@K = `1.0000` | Recall = `1.0000` | Faithfulness = `1.0000`
- **Retrieved Chunk IDs:** P006_medical_history_history_of_present_illness_003, P006_medical_history_chief_complaint_002, P006_patient_profile_demographic_and_clinical_profile_001, P006_medical_history_social_history_008

### [Q_P006_02] Patient P006 - Nadia Saeed Abdallah
- **Question:** What active medications is patient P006 currently prescribed and what is her drug allergy?
- **Reference Answer:** Patient P006 is prescribed Donepezil 5 mg daily, Amlodipine 5 mg daily, Rosuvastatin 10 mg daily, Cholecalciferol (Vitamin D) 2000 IU daily, and Escitalopram 5 mg daily, with a documented allergy to Ibuprofen (causes gastrointestinal upset).
- **Generated Answer:** I do not have sufficient information in the provided context to answer this question.
- **Metrics:** Precision@K = `1.0000` | Recall = `1.0000` | Faithfulness = `1.0000`
- **Retrieved Chunk IDs:** P006_medical_history_medications_005, P006_medical_history_allergies_006, P006_medication_history_current_medications_001, P006_medical_history_functional_status_009

### [Q_CONTROL_01] Patient P001 - Ahmed Hassan El-Sayed
- **Question:** What chemotherapy regimen did patient P001 receive for lung cancer treatment?
- **Reference Answer:** I do not have sufficient information in the provided context to answer this question. (The patient does not have a history of lung cancer or chemotherapy in the records).
- **Generated Answer:** I do not have sufficient information in the given context to answer this question.
- **Metrics:** Precision@K = `0.0000` | Recall = `0.0000` | Faithfulness = `1.0000`
- **Retrieved Chunk IDs:** P001_medication_history_previous_medications_history_002, P001_medication_history_current_medications_001, P001_medical_history_medications_005, P001_medical_history_past_medical_history_004


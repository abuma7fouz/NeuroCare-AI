import {
  CohortOverview,
  PatientDetail,
  PatientHistoryResponse,
  NewPatientCreateRequest,
  InputValidationResponse,
  UnifiedPatientResult,
  LLMExplanationResponse,
  JobStatusResponse,
  ImagingMetadata,
  ChatMessage,
  ChatResponse,
  VisitSummary,
  VisitMetadata,
  NewVisitRequest,
  VisitDetailResponse,
  StudyDetectionResponse,
  ComparisonResult,
  StructuredMedicalReport,
  RAGDebugResponse,
} from "./types";


const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000/api";

export async function getPatients(searchQuery?: string): Promise<CohortOverview> {
  const url = searchQuery
    ? `${API_BASE}/patients?q=${encodeURIComponent(searchQuery)}`
    : `${API_BASE}/patients`;
  const res = await fetch(url, { cache: "no-store" });
  if (!res.ok) throw new Error("Failed to fetch cohort patients");
  return res.json();
}

export async function getPatient(patientId: string): Promise<PatientDetail> {
  const res = await fetch(`${API_BASE}/patients/${patientId}`, { cache: "no-store" });
  if (!res.ok) throw new Error(`Failed to fetch patient ${patientId}`);
  return res.json();
}

export async function getPatientHistory(patientId: string): Promise<PatientHistoryResponse> {
  const res = await fetch(`${API_BASE}/patients/${patientId}/history`, { cache: "no-store" });
  if (!res.ok) throw new Error(`Failed to fetch history for ${patientId}`);
  return res.json();
}

export async function createPatient(data: NewPatientCreateRequest): Promise<{ status: string; patient_id: string; message: string }> {
  const res = await fetch(`${API_BASE}/patients`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(data),
  });
  if (!res.ok) throw new Error("Failed to create new patient record");
  return res.json();
}

export async function validateInputs(studyType: string, filenames: string[]): Promise<InputValidationResponse> {
  const res = await fetch(`${API_BASE}/patients/validate-inputs`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ study_type: studyType, filenames }),
  });
  if (!res.ok) throw new Error("Validation request failed");
  return res.json();
}

// -------------------------------------------------------------
// Visit Management & Comparison APIs
// -------------------------------------------------------------
export async function getPatientVisits(patientId: string): Promise<VisitSummary[]> {
  const res = await fetch(`${API_BASE}/patients/${patientId}/visits`, { cache: "no-store" });
  if (!res.ok) throw new Error(`Failed to fetch visits for ${patientId}`);
  return res.json();
}

export async function createVisit(patientId: string, req: NewVisitRequest): Promise<VisitMetadata> {
  const res = await fetch(`${API_BASE}/patients/${patientId}/visits`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(req),
  });
  if (!res.ok) throw new Error(`Failed to create visit for ${patientId}`);
  return res.json();
}

export async function detectStudies(patientId: string, filenames: string[]): Promise<StudyDetectionResponse> {
  const res = await fetch(`${API_BASE}/patients/${patientId}/visits/detect-studies`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ filenames }),
  });
  if (!res.ok) throw new Error("Automatic study detection failed");
  return res.json();
}

export async function getVisitDetail(patientId: string, visitId: string): Promise<VisitDetailResponse> {
  const res = await fetch(`${API_BASE}/patients/${patientId}/visits/${visitId}`, { cache: "no-store" });
  if (!res.ok) throw new Error(`Failed to fetch visit detail for ${visitId}`);
  return res.json();
}

export async function analyzeVisit(
  patientId: string,
  visitId: string
): Promise<{ status: string; job_id: string; patient_id: string; visit_id: string }> {
  const res = await fetch(`${API_BASE}/patients/${patientId}/visits/${visitId}/analyze`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
  });
  if (!res.ok) throw new Error(`Failed to start analysis for visit ${visitId}`);
  return res.json();
}

export async function getVisitComparison(patientId: string, visitId: string): Promise<ComparisonResult> {
  const res = await fetch(`${API_BASE}/patients/${patientId}/visits/${visitId}/comparison`, { cache: "no-store" });
  if (!res.ok) throw new Error(`Failed to fetch comparison for visit ${visitId}`);
  return res.json();
}

export async function getPatientResults(patientId: string): Promise<UnifiedPatientResult> {
  const res = await fetch(`${API_BASE}/patients/${patientId}/results`, { cache: "no-store" });
  if (!res.ok) throw new Error(`Failed to fetch results for ${patientId}`);
  return res.json();
}

export async function runPatientAnalysis(
  patientId: string,
  modelsOverride?: string[]
): Promise<{ status: string; job_id: string; patient_id: string }> {
  const res = await fetch(`${API_BASE}/analysis/run/${patientId}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ patient_id: patientId, models_override: modelsOverride }),
  });
  if (!res.ok) throw new Error(`Failed to start analysis for ${patientId}`);
  return res.json();
}

export async function getJobStatus(jobId: string): Promise<JobStatusResponse> {
  const res = await fetch(`${API_BASE}/analysis/status/${jobId}`, { cache: "no-store" });
  if (!res.ok) throw new Error(`Failed to fetch job status for ${jobId}`);
  return res.json();
}

export async function getImagingMetadata(
  patientId: string,
  modality: "alzheimer" | "stroke" | "hemorrhage"
): Promise<ImagingMetadata> {
  const res = await fetch(`${API_BASE}/imaging/${patientId}/metadata/${modality}`, { cache: "no-store" });
  if (!res.ok) throw new Error(`Imaging metadata not found for ${patientId}/${modality}`);
  return res.json();
}

export function getAlzheimerSliceUrl(patientId: string, sliceIdx: number, overlay?: string): string {
  const params = overlay ? `?overlay=${encodeURIComponent(overlay)}` : "";
  return `${API_BASE}/imaging/${patientId}/render/alzheimer/${sliceIdx}${params}`;
}

export function getStrokeSliceUrl(
  patientId: string,
  sliceIdx: number,
  modality: "trace" | "adc" = "trace",
  overlay: "prediction" | "ground_truth" | "all" | "none" = "prediction"
): string {
  return `${API_BASE}/imaging/${patientId}/render/stroke/${sliceIdx}?modality=${modality}&overlay=${overlay}`;
}

export function getHemorrhageSliceUrl(
  patientId: string,
  sliceIdx: number,
  window: "brain" | "bone" = "brain",
  overlay: boolean = true
): string {
  return `${API_BASE}/imaging/${patientId}/render/hemorrhage/${sliceIdx}?window=${window}&overlay=${overlay}`;
}

export async function explainPatient(
  patientId: string,
  options?: { focus_areas?: string[]; rag_context?: string; custom_instructions?: string }
): Promise<LLMExplanationResponse> {
  const res = await fetch(`${API_BASE}/llm/explain`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ patient_id: patientId, ...options }),
  });
  if (!res.ok) throw new Error(`Failed to generate clinical explanation for ${patientId}`);
  return res.json();
}

export async function chatWithAssistant(
  patientId: string,
  messages: ChatMessage[],
  focus?: string
): Promise<ChatResponse> {
  const res = await fetch(`${API_BASE}/llm/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ patient_id: patientId, messages, focus }),
  });
  if (!res.ok) throw new Error("Failed to communicate with clinical assistant");
  return res.json();
}

export function getReportHtmlUrl(patientId: string): string {
  return `${API_BASE}/reports/${patientId}/html`;
}

export async function getStructuredReport(
  patientId: string,
  visitId: string = "baseline_initial"
): Promise<StructuredMedicalReport> {
  const res = await fetch(`${API_BASE}/llm/report/${patientId}/${visitId}`, { cache: "no-store" });
  if (!res.ok) throw new Error(`Failed to fetch structured report for ${patientId}/${visitId}`);
  return res.json();
}

export async function getRAGDebug(
  patientId: string,
  query: string = "acute neurological assessment"
): Promise<RAGDebugResponse> {
  const res = await fetch(`${API_BASE}/llm/debug/${patientId}?q=${encodeURIComponent(query)}`, { cache: "no-store" });
  if (!res.ok) throw new Error(`Failed to fetch RAG debug data for ${patientId}`);
  return res.json();
}

export async function detectDirectExamStudies(filenames: string[]): Promise<StudyDetectionResponse> {
  const res = await fetch(`${API_BASE}/direct-exam/detect`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ filenames }),
  });
  if (!res.ok) throw new Error("Failed to detect studies for direct examination");
  return res.json();
}

export async function analyzeDirectExam(req: any): Promise<any> {
  const res = await fetch(`${API_BASE}/direct-exam/analyze`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(req),
  });
  if (!res.ok) throw new Error("Failed to analyze direct examination study");
  return res.json();
}

export async function saveDirectExamPatient(req: any): Promise<any> {
  const res = await fetch(`${API_BASE}/direct-exam/save-patient`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(req),
  });
  if (!res.ok) throw new Error("Failed to save patient from direct examination");
  return res.json();
}



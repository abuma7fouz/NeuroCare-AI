export interface MetricDelta {
  metric_name: string;
  previous_value?: number | null;
  current_value?: number | null;
  change_value?: number | null;
  change_percent?: number | null;
  unit: string;
  status: "increased" | "decreased" | "stable" | "first_available" | "unavailable" | string;
  interpretation?: string;
}

export interface AlzheimerComparison {
  previous_available: boolean;
  current_available: boolean;
  comparison_status: "compared" | "first_available" | "not_run" | string;
  previous_visit_name?: string;
  current_visit_name?: string;
  metrics: Record<string, MetricDelta>;
  trajectory_assessment?: string;
  warnings: string[];
  clinical_summary: string;
}

export interface StrokeComparison {
  previous_available: boolean;
  current_available: boolean;
  comparison_status: "compared" | "first_available" | "not_run" | string;
  lesion_detected_previous?: boolean | null;
  lesion_detected_current?: boolean | null;
  volume_delta?: MetricDelta;
  voxel_count_previous?: number | null;
  voxel_count_current?: number | null;
  components_previous?: number | null;
  components_current?: number | null;
  affected_slices_previous: number[];
  affected_slices_current: number[];
  warnings: string[];
  clinical_summary: string;
}

export interface SubtypeProbabilityComparison {
  subtype: string;
  previous_probability?: number | null;
  current_probability?: number | null;
  change_percent?: number | null;
  is_positive_previous?: boolean | null;
  is_positive_current?: boolean | null;
}

export interface HemorrhageComparison {
  previous_available: boolean;
  current_available: boolean;
  comparison_status: "compared" | "first_available" | "not_run" | string;
  positive_slices_previous?: number | null;
  positive_slices_current?: number | null;
  total_slices_previous?: number | null;
  total_slices_current?: number | null;
  dominant_subtype_previous?: string | null;
  dominant_subtype_current?: string | null;
  dominant_confidence_previous?: number | null;
  dominant_confidence_current?: number | null;
  subtype_comparisons: SubtypeProbabilityComparison[];
  warnings: string[];
  clinical_summary: string;
}

export interface ComparisonResult {
  patient_id: string;
  previous_visit_id?: string;
  current_visit_id: string;
  generated_at: string;
  model_comparisons: {
    alzheimer?: AlzheimerComparison;
    stroke?: StrokeComparison;
    hemorrhage?: HemorrhageComparison;
    [key: string]: any;
  };
  overall_comparison_summary: string;
  clinical_change_category: "STABLE" | "PROGRESSION" | "REGRESSION" | "ACUTE_EXPANSION" | "INITIAL_BASELINE" | string;
  comparison_metadata: Record<string, any>;
}

export interface VisitMetadata {
  visit_id: string;
  patient_id: string;
  date: string;
  reason_for_visit: string;
  current_symptoms?: string | null;
  clinical_notes?: string | null;
  detected_studies: string[];
  models_to_run: string[];
  status: string;
  created_at: string;
}

export interface VisitSummary {
  visit_id: string;
  date: string;
  created_at?: string;
  reason_for_visit: string;
  current_symptoms?: string | null;
  detected_studies: string[];
  has_results: boolean;
  has_comparison: boolean;
  status: string;
}


export interface StudyDetectionResponse {
  detected_studies: string[];
  friendly_summary: string;
  analyses_required_count: number;
  study_details: Record<string, any>;
  validation_status: "VALID" | "NEEDS_TRACE" | "NEEDS_IMG" | "INCOMPLETE" | "UNKNOWN" | string;
  ready_to_analyze: boolean;
  missing_requirement?: string | null;
  action_prompt?: string | null;
}


export interface NewVisitRequest {
  patient_id: string;
  reason_for_visit?: string;
  current_symptoms?: string;
  clinical_notes?: string;
  uploaded_files?: string[];
  filenames?: string[];
  selected_studies?: string[];
  notes?: string;
  demo_sample_template?: string;
}


export interface VisitDetailResponse {
  visit_id: string;
  patient_id: string;
  metadata: VisitMetadata;
  current_result?: UnifiedPatientResult | null;
  previous_result?: UnifiedPatientResult | null;
  comparison?: ComparisonResult | null;
  llm_explanation?: any;
}

export interface PatientSummary {
  patient_id: string;
  name: string;
  age: number;
  sex: string;
  baseline: string;
  acute_condition: string;
  models_required: string[];
  has_results: boolean;
  last_run_timestamp?: string;
  acute_flag: boolean;
}

export interface CohortOverview {
  cohort_name: string;
  total_patients: number;
  created: string;
  note: string;
  patients: PatientSummary[];
  summary_counts: {
    total: number;
    with_results: number;
    acute_stroke: number;
    acute_hemorrhage: number;
    alzheimer_tracking: number;
  };
}

export interface PatientDetail {
  patient_id: string;
  name: string;
  age: number;
  sex: string;
  baseline: string;
  acute_condition: string;
  models_required: string[];
  provenance: Record<string, any>;
  input_status: {
    alzheimer_current: boolean;
    stroke_current: boolean;
    hemorrhage_current: boolean;
  };
  has_results: boolean;
  last_run_timestamp?: string;
}

export interface TimelineEntry {
  date: string;
  event: string;
  category?: string;
}

export interface MedicalDocumentItem {
  filename: string;
  title: string;
  document_type: string;
  content: string;
  file_size_bytes?: number;
}

export interface PatientHistoryResponse {
  patient_id: string;
  name: string;
  synthetic: boolean;
  synthetic_mrn?: string;
  age?: number;
  sex?: string;
  baseline_condition?: string;
  timeline: TimelineEntry[];
  medical_history_text?: string;
  medication_history_text?: string;
  previous_alzheimer_assessment?: string;
  previous_stroke_history?: string;
  previous_imaging_records: Array<{
    modality: string;
    folder_name: string;
    file_count: number;
    files: string[];
    status: string;
  }>;
  medical_documents: MedicalDocumentItem[];
}

export interface NewPatientCreateRequest {
  name: string;
  age: number;
  sex: string;
  date_of_birth?: string;
  patient_id?: string;
  synthetic_mrn?: string;
  city?: string;
  address?: string;
  phone?: string;
  emergency_contact?: {
    name?: string;
    relation?: string;
    phone?: string;
  };
  known_conditions?: string;
  symptoms?: string;
  reason_for_visit?: string;
  clinical_notes?: string;
  medications?: string;
  allergies?: string;
  baseline_condition?: string;
  acute_condition?: string;
  models_required: string[];
  demo_sample_template?: string;
}

export interface InputValidationResponse {
  valid: boolean;
  study_type: string;
  missing_requirements: string[];
  friendly_message: string;
  details: Record<string, any>;
}

export interface AlzheimerVolumes {
  hippocampus_ml?: number;
  ventricles_ml?: number;
  whole_brain_ml?: number;
  secondary_rois: Record<string, number>;
}

export interface ProgressionPair {
  from_visit?: string;
  to_visit?: string;
  interval_years?: number | null;
  hippocampus_change_percent?: number;
  ventricles_change_percent?: number;
  whole_brain_change_percent?: number;
  structural_deterioration_percent?: number;
  structural_deterioration_level?: string;
  qc_status?: string;
  review_required?: boolean;
  review_reasons?: string[];
}

export interface AlzheimerSummary {
  available: boolean;
  patient_id?: string;
  num_visits?: number;
  current_visit?: string;
  historical_visits: string[];
  current_volumes?: AlzheimerVolumes;
  progression?: {
    consecutive_pairs: ProgressionPair[];
    first_to_last?: ProgressionPair;
    trajectory_has_unstable_visits: boolean;
    reversal_warnings: string[];
  };
  quality_info?: any;
}

export interface LesionComponent {
  id: number;
  voxel_count: number;
  volume_ml: number;
}

export interface LesionProperties {
  lesion_detected: boolean;
  voxel_count: number;
  voxel_spacing_mm?: number[];
  voxel_volume_mm3?: number;
  lesion_volume_ml?: number;
  lesion_volume_cm3?: number;
  num_lesion_components?: number;
  affected_slices_z: number[];
  affected_slice_count?: number;
  bounding_box?: {
    x_min: number;
    x_max: number;
    y_min: number;
    y_max: number;
    z_min: number;
    z_max: number;
  };
  center_of_mass_voxel?: number[];
  components: LesionComponent[];
}

export interface StrokeSummary {
  available: boolean;
  status?: string;
  lesion_detected?: boolean;
  lesion_volume_ml?: number;
  voxel_count?: number;
  lesion_properties?: LesionProperties;
  inference_time_sec?: number;
  device?: string;
  peak_vram_mb?: number;
  mask_file?: string;
  input_adc?: string;
  input_trace?: string;
  voxel_spacing_mm?: number[];
  metrics?: any;
  metadata_file?: string;
}

export interface HemorrhageSliceResult {
  slice_number: number;
  raw_probabilities: Record<string, number>;
  predictions: Record<string, number>;
  ground_truth?: any;
  threshold: number;
  is_positive_predicted: boolean;
  confidence?: number;
  dominant_subtype_display?: string;
}

export interface HemorrhageSummary {
  available: boolean;
  patient_id?: string;
  threshold?: number;
  num_slices?: number;
  ground_truth_positive_slices_count?: number;
  predicted_positive_slices_count?: number;
  suspicious_slice_numbers: number[];
  series_predictions?: Record<string, boolean>;
  raw_series_probabilities?: Record<string, number>;
  max_probabilities_per_type?: Record<string, number>;
  slice_results: HemorrhageSliceResult[];
}

export interface UnifiedPatientResult {
  patient_id: string;
  execution_timestamp: string;
  execution_plan: {
    alzheimer_required: boolean;
    stroke_required: boolean;
    hemorrhage_required: boolean;
  };
  model_results: Record<string, any>;
  normalized_summary: {
    alzheimer: AlzheimerSummary;
    stroke: StrokeSummary;
    hemorrhage: HemorrhageSummary;
  };
  provenance: Record<string, any>;
  system_metadata: {
    version: string;
    environment: string;
  };
  execution_log: Array<{
    model: string;
    start_time: string;
    input_path?: string;
    status: string;
    error?: string;
    end_time?: string;
    duration?: number;
  }>;
}

export interface ClinicalImpression {
  condition: string;
  severity: "Normal" | "Mild" | "Moderate" | "Severe" | "Critical" | string;
  finding_summary: string;
  confidence_score?: number;
}

export interface LLMExplanationResponse {
  patient_id: string;
  generated_at: string;
  provider: string;
  model: string;
  executive_summary: string;
  radiological_findings: string[];
  clinical_impressions: ClinicalImpression[];
  acute_risk_stratification: "CRITICAL" | "HIGH" | "MODERATE" | "LOW" | string;
  differential_diagnosis: string[];
  urgent_recommendations: string[];
  rag_status: string;
  raw_response?: string;
}

export interface ChatSource {
  type?: string;
  title: string;
  organization?: string;
  section?: string;
  reference?: string;
  url?: string;
}

export interface ChatMessage {
  role: "user" | "assistant" | "system";
  content: string;
  sources?: ChatSource[];
  evidence_used?: string[];
  status?: "grounded" | "insufficient_evidence" | "out_of_scope" | string;
  timestamp?: string;
}

export interface ChatResponse {
  patient_id: string;
  reply: string;
  model: string;
  sources: ChatSource[];
  evidence_used: string[];
  status: "grounded" | "insufficient_evidence" | "out_of_scope" | string;
  disclaimer?: string;
}


export interface JobStatusResponse {
  job_id: string;
  patient_id: string;
  visit_id?: string;
  status: "pending" | "running" | "completed" | "failed";
  current_model?: string;
  progress_percentage: number;
  logs: string[];
  start_time?: string;
  end_time?: string;
  error?: string;
}

export interface ImagingMetadata {
  available: boolean;
  modality: string;
  dimensions?: number[];
  total_slices: number;
  default_slice?: number;
  affected_slices?: number[];
  has_prediction?: boolean;
  has_ground_truth?: boolean;
  patient_code?: string;
  suspicious_slices?: number[];
  dominant_subtype?: string;
  max_probability?: number;
  has_bone_window?: boolean;
  has_masks?: boolean;
}

export interface RAGSource {
  title: string;
  organization: string;
  section: string;
  url: string;
}

export interface StructuredMedicalReport {
  patient_id: string;
  patient_name: string;
  visit_id: string;
  generated_at: string;
  summary: string;
  current_findings: string[];
  comparison: string[];
  relevant_history: string[];
  guideline_context: string[];
  clinical_considerations: string[];
  limitations: string[];
  sources: RAGSource[];
  disclaimer: string;
  provider: string;
  model: string;
}

export interface RAGDebugChunk {
  document_name?: string;
  section?: string;
  title?: string;
  organization?: string;
  url?: string;
  content: string;
  relevance_score?: number;
  patient_id?: string;
}

export interface RAGDebugResponse {
  patient_id: string;
  query: string;
  patient_history_retrieval: {
    collection: string;
    filter_enforced: string;
    chunks_count: number;
    chunks: RAGDebugChunk[];
  };
  medical_guidelines_retrieval: {
    collection: string;
    chunks_count: number;
    chunks: RAGDebugChunk[];
  };
}

export interface DirectExamAnalyzeRequest {
  name?: string;
  age?: number;
  sex?: string;
  filenames?: string[];
  selected_studies?: string[];
  demo_preset?: string;
}

export interface DirectExamReport {
  exam_id: string;
  patient_name: string;
  age: number;
  sex: string;
  generated_at: string;
  summary: string;
  current_findings: string[];
  previous_findings: string[];
  comparison: string[];
  relevant_history: string[];
  guideline_context: string[];
  clinical_considerations: string[];
  limitations: string[];
  sources: RAGSource[];
  disclaimer: string;
  provider: string;
  model: string;
  detected_studies: string[];
  current_model_results: Record<string, any>;
}

export interface SaveDirectExamRequest {
  exam_id: string;
  name: string;
  age: number;
  sex: string;
  baseline?: string;
}




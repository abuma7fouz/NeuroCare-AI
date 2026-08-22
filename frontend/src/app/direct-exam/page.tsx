"use client";

import React, { useState, useRef } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import {
  ArrowLeft,
  FolderOpen,
  FolderUp,
  Play,
  CheckCircle2,
  Brain,
  Layers,
  Sparkles,
  BookOpen,
  ExternalLink,
  Save,
  FileText,
  UserCheck,
  Printer,
  Info,
} from "lucide-react";
import { detectDirectExamStudies, analyzeDirectExam, saveDirectExamPatient } from "@/lib/api";
import { StudyDetectionResponse, DirectExamReport } from "@/lib/types";

export default function DirectExaminationPage() {
  const router = useRouter();
  const fileInputRef = useRef<HTMLInputElement>(null);

  // Optional Basic Info
  const [name, setName] = useState("");
  const [age, setAge] = useState<string>("");
  const [sex, setSex] = useState<string>("Male");

  // Study Files State
  const [uploadedFiles, setUploadedFiles] = useState<string[]>([
    "T1.nifti.hdr",
    "T1.nifti.img",
    "sub-1_rec-ADC_dwi.nii.gz",
    "sub-1_rec-TRACE_dwi.nii.gz",
  ]);

  // Detection & Analysis State
  const [detection, setDetection] = useState<StudyDetectionResponse | null>({
    detected_studies: ["alzheimer", "stroke"],
    friendly_summary: "Brain MRI + Stroke Imaging",
    analyses_required_count: 2,
    study_details: {},
    validation_status: "VALID",
    ready_to_analyze: true,
  });

  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [analysisStep, setAnalysisStep] = useState(0);
  const [examResult, setExamResult] = useState<DirectExamReport | null>(null);

  // Save Patient Modal
  const [showSaveModal, setShowSaveModal] = useState(false);
  const [saveBaseline, setSaveBaseline] = useState("Direct Walk-in Baseline");
  const [saving, setSaving] = useState(false);

  const handleFolderSelect = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files.length > 0) {
      const names = Array.from(e.target.files).map((f) => f.name);
      setUploadedFiles(names);
      detectDirectExamStudies(names).then(setDetection).catch(console.error);
    }
  };

  const handleApplyPreset = (presetName: string, files: string[]) => {
    setUploadedFiles(files);
    detectDirectExamStudies(files).then(setDetection).catch(console.error);
  };

  const handleStartAnalysis = async () => {
    setIsAnalyzing(true);
    setAnalysisStep(1); // Reviewing imaging

    try {
      setTimeout(() => setAnalysisStep(2), 600); // Guidelines
      setTimeout(() => setAnalysisStep(3), 1200); // Report

      const res = await analyzeDirectExam({
        name: name.trim() || undefined,
        age: age ? parseInt(age) : undefined,
        sex,
        filenames: uploadedFiles,
        selected_studies: detection?.detected_studies || ["alzheimer"],
      });

      setTimeout(() => {
        setExamResult(res);
        setIsAnalyzing(false);
      }, 1800);
    } catch (err) {
      console.error("Direct exam failed", err);
      setIsAnalyzing(false);
    }
  };

  const handleSavePatient = async () => {
    if (!examResult) return;
    setSaving(true);
    try {
      const res = await saveDirectExamPatient({
        exam_id: examResult.exam_id,
        name: examResult.patient_name,
        age: examResult.age,
        sex: examResult.sex,
        baseline: saveBaseline,
      });
      setShowSaveModal(false);
      router.push(`/patients/${res.patient_id}`);
    } catch (err) {
      console.error("Failed to save patient", err);
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="space-y-8 py-6 max-w-4xl mx-auto animate-fadeIn pb-24">
      {/* Top Breadcrumb */}
      <Link
        href="/"
        className="inline-flex items-center space-x-1.5 text-xs font-bold text-slate-500 hover:text-blue-600 transition"
      >
        <ArrowLeft className="h-3.5 w-3.5" />
        <span>Back to Home</span>
      </Link>

      {/* Header */}
      <div className="space-y-1">
        <h1 className="text-2xl sm:text-3xl font-black text-slate-900 tracking-tight">
          New / Direct Examination
        </h1>
        <p className="text-sm text-slate-600">
          Analyze a new imaging study without creating a full patient profile.
        </p>
      </div>

      {/* If Analysis Result Exists, Show Direct Examination Results */}
      {examResult ? (
        <div className="space-y-6 animate-fadeIn">
          {/* Header Action Bar */}
          <div className="med-card p-5 bg-white border-slate-200 shadow-sm flex flex-col sm:flex-row sm:items-center justify-between gap-4">
            <div>
              <div className="flex items-center space-x-2">
                <span className="text-xs font-bold text-slate-400 uppercase tracking-wider">
                  DIRECT EXAMINATION
                </span>
                <span className="font-mono text-xs font-bold text-slate-500 bg-slate-100 px-2 py-0.5 rounded">
                  {examResult.exam_id}
                </span>
              </div>
              <h2 className="text-xl font-bold text-slate-900 mt-1">
                {examResult.patient_name} ({examResult.age}y &bull; {examResult.sex})
              </h2>
            </div>

            <div className="flex items-center space-x-3">
              <button
                onClick={() => setShowSaveModal(true)}
                className="inline-flex items-center space-x-2 rounded-xl bg-blue-600 hover:bg-blue-700 text-white font-bold text-xs px-5 py-2.5 shadow-button transition"
              >
                <Save className="h-4 w-4" />
                <span>Save Patient</span>
              </button>

              <button
                onClick={() => setExamResult(null)}
                className="rounded-xl bg-slate-100 hover:bg-slate-200 text-slate-700 font-bold text-xs px-4 py-2.5 border border-slate-200 transition"
              >
                New Scan
              </button>
            </div>
          </div>

          {/* 1. AI Summary */}
          <div className="med-card p-6 bg-white border-slate-200 shadow-sm space-y-3">
            <div className="flex items-center justify-between border-b border-slate-100 pb-2.5">
              <div className="flex items-center space-x-2 text-blue-600 font-bold text-xs uppercase">
                <Sparkles className="h-4 w-4" />
                <span>AI-Assisted Summary</span>
              </div>
              <span className="text-[11px] font-semibold text-blue-700 bg-blue-50 px-2 py-0.5 rounded border border-blue-200">
                Direct Walk-In
              </span>
            </div>
            <p className="text-xs sm:text-sm text-slate-800 leading-relaxed font-medium">
              {examResult.summary}
            </p>
            <p className="text-[11px] text-slate-400 italic pt-1 border-t border-slate-100">
              {examResult.disclaimer}
            </p>
          </div>

          {/* 2. Detailed Current Findings */}
          <div className="med-card p-6 bg-white border-slate-200 shadow-sm space-y-4">
            <div className="border-b border-slate-100 pb-3">
              <h3 className="text-xs font-bold text-slate-400 uppercase tracking-wider">
                Current Findings
              </h3>
              <p className="text-xs text-slate-500 mt-0.5">Authoritative measurements generated by AI models.</p>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              {examResult.current_model_results.alzheimer && (
                <div className="med-card p-4 bg-slate-50 border-slate-200 space-y-2">
                  <div className="flex items-center space-x-2 text-blue-700 font-bold text-xs uppercase">
                    <Brain className="h-4 w-4" />
                    <span>Brain MRI Volumetry</span>
                  </div>
                  <div className="text-xs space-y-1 pt-1 font-mono">
                    <div className="flex justify-between">
                      <span className="text-slate-500 font-sans">Hippocampus:</span>
                      <span className="font-bold text-slate-900">{examResult.current_model_results.alzheimer.hippocampus_volume_ml} mL</span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-slate-500 font-sans">Whole Brain:</span>
                      <span className="font-bold text-slate-900">{examResult.current_model_results.alzheimer.whole_brain_volume_ml} mL</span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-slate-500 font-sans">Ventricles:</span>
                      <span className="font-bold text-slate-900">{examResult.current_model_results.alzheimer.ventricles_volume_ml} mL</span>
                    </div>
                  </div>
                </div>
              )}

              {examResult.current_model_results.stroke && (
                <div className="med-card p-4 bg-amber-50/40 border-amber-200 space-y-2">
                  <div className="flex items-center space-x-2 text-amber-800 font-bold text-xs uppercase">
                    <Layers className="h-4 w-4 text-amber-600" />
                    <span>Stroke Diffusion Imaging</span>
                  </div>
                  <div className="text-xs space-y-1 pt-1 font-mono">
                    <div className="flex justify-between">
                      <span className="text-slate-600 font-sans">Lesion Detected:</span>
                      <span className="font-bold text-amber-900">Yes</span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-slate-600 font-sans">Lesion Volume:</span>
                      <span className="font-bold text-amber-900">{examResult.current_model_results.stroke.lesion_volume_ml} mL</span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-slate-600 font-sans">Affected Slices:</span>
                      <span className="font-bold text-amber-900">{examResult.current_model_results.stroke.num_components} components (10 slices)</span>
                    </div>
                  </div>
                </div>
              )}
            </div>
          </div>

          {/* 3. Comparison Statement */}
          <div className="med-card p-5 bg-slate-50 border-slate-200 text-xs text-slate-600 space-y-1">
            <span className="font-bold text-slate-800">Longitudinal Comparison:</span>
            <p>No previous visit available for comparison. This direct examination establishes the patient&apos;s baseline record.</p>
          </div>

          {/* 4. Relevant Medical Guidance */}
          {examResult.sources && examResult.sources.length > 0 && (
            <div className="med-card p-6 bg-white border-slate-200 shadow-sm space-y-3">
              <div className="flex items-center space-x-2 text-xs font-bold text-slate-500 uppercase tracking-wider border-b border-slate-100 pb-2">
                <BookOpen className="h-4 w-4 text-sky-600" />
                <span>Relevant Medical Guidance</span>
              </div>
              <div className="space-y-2">
                {examResult.sources.map((s, i) => (
                  <div key={i} className="p-3 rounded-xl bg-slate-50 border border-slate-200 flex items-center justify-between text-xs">
                    <div>
                      <div className="font-bold text-slate-900">{s.title}</div>
                      <div className="text-[11px] text-slate-500">{s.organization} &bull; {s.section}</div>
                    </div>
                    <a
                      href={s.url}
                      target="_blank"
                      rel="noreferrer"
                      className="inline-flex items-center space-x-1 font-bold text-blue-600 hover:text-blue-700 bg-white px-2.5 py-1.5 rounded-lg border border-slate-200"
                    >
                      <span>Source</span>
                      <ExternalLink className="h-3 w-3" />
                    </a>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Save Patient Action Banner */}
          <div className="med-card p-6 bg-gradient-to-r from-blue-50 to-slate-50 border-blue-100 flex flex-col sm:flex-row sm:items-center justify-between gap-4">
            <div className="space-y-1">
              <h4 className="text-sm font-bold text-slate-900">
                Want to register this patient for longitudinal tracking?
              </h4>
              <p className="text-xs text-slate-600">
                Save this direct examination into the patient registry to track future follow-up visits.
              </p>
            </div>
            <button
              onClick={() => setShowSaveModal(true)}
              className="inline-flex items-center space-x-2 rounded-xl bg-blue-600 hover:bg-blue-700 text-white font-bold text-xs px-6 py-3 shadow-button transition flex-shrink-0"
            >
              <Save className="h-4 w-4" />
              <span>Save Patient Record</span>
            </button>
          </div>
        </div>
      ) : (
        /* Direct Examination Input Form */
        <div className="space-y-6">
          {/* Optional Basic Information */}
          <div className="med-card p-6 bg-white border-slate-200 shadow-sm space-y-4">
            <div>
              <h2 className="text-sm font-bold text-slate-900">
                Patient Information <span className="text-slate-400 font-normal">(Optional &bull; Can be skipped)</span>
              </h2>
              <p className="text-xs text-slate-500 mt-0.5">
                Provide basic details if known, or skip directly to study folder selection.
              </p>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 pt-1">
              <div>
                <label className="block text-xs font-semibold text-slate-600 mb-1">
                  Name (optional)
                </label>
                <input
                  type="text"
                  placeholder="e.g. John Doe"
                  value={name}
                  onChange={(e) => setName(e.target.value)}
                  className="w-full rounded-xl bg-slate-50 border border-slate-200 px-3.5 py-2 text-xs text-slate-900 focus:outline-none focus:border-blue-500"
                />
              </div>

              <div>
                <label className="block text-xs font-semibold text-slate-600 mb-1">
                  Age (optional)
                </label>
                <input
                  type="number"
                  placeholder="e.g. 72"
                  value={age}
                  onChange={(e) => setAge(e.target.value)}
                  className="w-full rounded-xl bg-slate-50 border border-slate-200 px-3.5 py-2 text-xs text-slate-900 focus:outline-none focus:border-blue-500"
                />
              </div>

              <div>
                <label className="block text-xs font-semibold text-slate-600 mb-1">
                  Sex (optional)
                </label>
                <select
                  value={sex}
                  onChange={(e) => setSex(e.target.value)}
                  className="w-full rounded-xl bg-slate-50 border border-slate-200 px-3 py-2 text-xs text-slate-900 focus:outline-none focus:border-blue-500"
                >
                  <option value="Male">Male</option>
                  <option value="Female">Female</option>
                  <option value="Unspecified">Unspecified</option>
                </select>
              </div>
            </div>
          </div>

          {/* Main Study Folder Dropzone */}
          <div className="med-card p-8 sm:p-10 bg-white border-2 border-dashed border-slate-300 hover:border-blue-500 transition text-center space-y-6">
            <div className="space-y-3">
              <div className="mx-auto flex h-16 w-16 items-center justify-center rounded-2xl bg-blue-50 text-blue-600 shadow-sm">
                <FolderOpen className="h-8 w-8" />
              </div>

              <div className="space-y-1">
                <h2 className="text-lg font-bold text-slate-900">
                  Select Study Folder
                </h2>
                <p className="text-xs text-slate-500 max-w-md mx-auto">
                  Choose the complete study folder for this examination. (The system automatically ignores any existing output folders).
                </p>
              </div>
            </div>

            {/* Native Folder Input */}
            <input
              ref={fileInputRef}
              type="file"
              // @ts-ignore
              webkitdirectory="true"
              directory="true"
              multiple
              className="hidden"
              onChange={handleFolderSelect}
            />

            <div>
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                className="inline-flex items-center space-x-2 rounded-xl bg-blue-600 hover:bg-blue-700 text-white font-bold text-xs sm:text-sm px-6 py-3 shadow-button transition"
              >
                <FolderUp className="h-4 w-4" />
                <span>Select Study Folder</span>
              </button>
            </div>
          </div>

          {/* Quick Demo Preset Selection */}
          <div className="med-card p-5 bg-slate-50 border-slate-200 space-y-2.5">
            <div className="text-xs font-bold text-slate-700">Quick Demo Study Selection:</div>
            <div className="flex flex-wrap gap-2">
              <button
                onClick={() => handleApplyPreset("Brain MRI + Stroke", ["T1.nifti.hdr", "T1.nifti.img", "sub-1_rec-ADC_dwi.nii.gz", "sub-1_rec-TRACE_dwi.nii.gz"])}
                className="rounded-xl bg-white hover:bg-blue-50 text-slate-800 hover:text-blue-700 px-3.5 py-2 text-xs font-semibold border border-slate-200 shadow-sm transition"
              >
                Brain MRI + Stroke DWI
              </button>
              <button
                onClick={() => handleApplyPreset("Brain MRI + Head CT", ["T1.nifti.hdr", "T1.nifti.img", "head_ct_series.nii.gz"])}
                className="rounded-xl bg-white hover:bg-blue-50 text-slate-800 hover:text-blue-700 px-3.5 py-2 text-xs font-semibold border border-slate-200 shadow-sm transition"
              >
                Brain MRI + Head CT
              </button>
              <button
                onClick={() => handleApplyPreset("Brain MRI Only", ["T1.nifti.hdr", "T1.nifti.img"])}
                className="rounded-xl bg-white hover:bg-blue-50 text-slate-800 hover:text-blue-700 px-3.5 py-2 text-xs font-semibold border border-slate-200 shadow-sm transition"
              >
                Brain MRI Only
              </button>
            </div>
          </div>

          {/* Automatic Detection Confirmation & Start */}
          {detection && (
            <div className="med-card p-6 bg-white border-slate-200 shadow-sm space-y-4 animate-fadeIn">
              <div className="space-y-2">
                <h3 className="text-sm font-bold text-slate-900">
                  Study folder ready.
                </h3>
                <p className="text-xs text-slate-500">We found:</p>

                <div className="space-y-1.5 pt-1">
                  {detection.detected_studies.includes("alzheimer") && (
                    <div className="flex items-center space-x-2 text-xs font-semibold text-slate-800">
                      <CheckCircle2 className="h-4 w-4 text-emerald-600" />
                      <span>Brain MRI (T1 Volumetric)</span>
                    </div>
                  )}
                  {detection.detected_studies.includes("stroke") && (
                    <div className="flex items-center space-x-2 text-xs font-semibold text-slate-800">
                      <CheckCircle2 className="h-4 w-4 text-emerald-600" />
                      <span>Stroke imaging (DWI / ADC)</span>
                    </div>
                  )}
                  {detection.detected_studies.includes("hemorrhage") && (
                    <div className="flex items-center space-x-2 text-xs font-semibold text-slate-800">
                      <CheckCircle2 className="h-4 w-4 text-emerald-600" />
                      <span>Head CT Hemorrhage series</span>
                    </div>
                  )}
                </div>
              </div>

              <div className="pt-3 border-t border-slate-100 flex justify-end">
                <button
                  onClick={handleStartAnalysis}
                  className="inline-flex items-center space-x-2 rounded-xl bg-blue-600 hover:bg-blue-700 text-white font-bold text-xs sm:text-sm px-8 py-3.5 shadow-button transition"
                >
                  <Play className="h-4 w-4" />
                  <span>Start Analysis</span>
                </button>
              </div>
            </div>
          )}
        </div>
      )}

      {/* ============================================================= */}
      {/* MODAL: ANALYSIS PROGRESS */}
      {/* ============================================================= */}
      {isAnalyzing && (
        <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-slate-900/60 backdrop-blur-sm animate-fadeIn">
          <div className="med-card w-full max-w-md p-8 bg-white border-slate-200 shadow-2xl text-center space-y-6">
            <div className="space-y-2">
              <div className="h-12 w-12 mx-auto flex items-center justify-center rounded-2xl bg-blue-50 text-blue-600">
                <Sparkles className="h-6 w-6 animate-spin" />
              </div>
              <h3 className="text-lg font-bold text-slate-900">
                Analyzing this study...
              </h3>
            </div>

            <div className="space-y-3 text-left max-w-xs mx-auto text-xs">
              <div className="flex items-center space-x-3 text-slate-800 font-medium">
                <CheckCircle2 className={`h-4 w-4 ${analysisStep >= 1 ? "text-emerald-600" : "text-slate-300"}`} />
                <span>Reviewing brain imaging</span>
              </div>

              <div className="flex items-center space-x-3 text-slate-800 font-medium">
                <CheckCircle2 className={`h-4 w-4 ${analysisStep >= 2 ? "text-emerald-600" : "text-slate-300"}`} />
                <span>Evaluating clinical guidelines</span>
              </div>

              <div className="flex items-center space-x-3 text-slate-800 font-medium">
                <span className={`text-sm ${analysisStep >= 3 ? "animate-pulse" : "text-slate-300"}`}>⏳</span>
                <span>Preparing your report</span>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* ============================================================= */}
      {/* MODAL: SAVE PATIENT CONFIRMATION */}
      {/* ============================================================= */}
      {showSaveModal && examResult && (
        <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-slate-900/50 backdrop-blur-sm animate-fadeIn">
          <div className="med-card w-full max-w-md bg-white border-slate-200 shadow-2xl p-6 space-y-4">
            <div className="space-y-1">
              <h3 className="text-base font-bold text-slate-900">
                Save to Patient Registry
              </h3>
              <p className="text-xs text-slate-500">
                Create a permanent record for this patient to enable longitudinal follow-up tracking.
              </p>
            </div>

            <div className="space-y-3 text-xs">
              <div>
                <label className="block font-semibold text-slate-700 mb-1">Patient Name</label>
                <input
                  type="text"
                  value={examResult.patient_name}
                  onChange={(e) => setExamResult({ ...examResult, patient_name: e.target.value })}
                  className="w-full rounded-xl bg-slate-50 border border-slate-200 px-3 py-2 text-xs text-slate-900"
                />
              </div>

              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label className="block font-semibold text-slate-700 mb-1">Age</label>
                  <input
                    type="number"
                    value={examResult.age}
                    onChange={(e) => setExamResult({ ...examResult, age: parseInt(e.target.value) || 70 })}
                    className="w-full rounded-xl bg-slate-50 border border-slate-200 px-3 py-2 text-xs text-slate-900"
                  />
                </div>
                <div>
                  <label className="block font-semibold text-slate-700 mb-1">Sex</label>
                  <select
                    value={examResult.sex}
                    onChange={(e) => setExamResult({ ...examResult, sex: e.target.value })}
                    className="w-full rounded-xl bg-slate-50 border border-slate-200 px-3 py-2 text-xs text-slate-900"
                  >
                    <option value="Male">Male</option>
                    <option value="Female">Female</option>
                    <option value="Unspecified">Unspecified</option>
                  </select>
                </div>
              </div>

              <div>
                <label className="block font-semibold text-slate-700 mb-1">Baseline Condition Note</label>
                <input
                  type="text"
                  value={saveBaseline}
                  onChange={(e) => setSaveBaseline(e.target.value)}
                  className="w-full rounded-xl bg-slate-50 border border-slate-200 px-3 py-2 text-xs text-slate-900"
                />
              </div>
            </div>

            <div className="pt-2 flex items-center justify-end space-x-2">
              <button
                onClick={() => setShowSaveModal(false)}
                className="rounded-xl bg-slate-100 hover:bg-slate-200 text-slate-700 font-bold text-xs px-4 py-2 transition"
              >
                Cancel
              </button>
              <button
                onClick={handleSavePatient}
                disabled={saving}
                className="rounded-xl bg-blue-600 hover:bg-blue-700 text-white font-bold text-xs px-5 py-2 shadow-button transition"
              >
                {saving ? "Saving..." : "Confirm & Save"}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

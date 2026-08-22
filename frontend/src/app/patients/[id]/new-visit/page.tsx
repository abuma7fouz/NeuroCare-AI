"use client";

import React, { useState, useEffect, useRef } from "react";
import Link from "next/link";
import { useParams, useRouter } from "next/navigation";
import {
  ArrowLeft,
  FolderUp,
  FolderOpen,
  CheckCircle2,
  AlertCircle,
  Play,
  Brain,
  Layers,
  Sparkles,
  Info,
  RefreshCw,
} from "lucide-react";
import { getPatient, createVisit, detectStudies, analyzeVisit } from "@/lib/api";
import { PatientDetail, StudyDetectionResponse } from "@/lib/types";

export default function NewVisitPage() {
  const params = useParams();
  const router = useRouter();
  const patientId = params.id as string;
  const fileInputRef = useRef<HTMLInputElement>(null);

  const [patient, setPatient] = useState<PatientDetail | null>(null);
  const [loading, setLoading] = useState(true);

  // Selected files in study folder
  const [uploadedFiles, setUploadedFiles] = useState<string[]>([
    "T1.nifti.hdr",
    "T1.nifti.img",
  ]);

  // Detection & Analysis State
  const [detection, setDetection] = useState<StudyDetectionResponse | null>(null);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [analysisStep, setAnalysisStep] = useState<number>(0);

  useEffect(() => {
    async function loadPatient() {
      try {
        setLoading(true);
        const pData = await getPatient(patientId);
        setPatient(pData);

        // Pre-configure files matching patient's current study
        if (pData.acute_condition === "ischemic_stroke") {
          const strokeFiles = [
            "T1.nifti.hdr",
            "T1.nifti.img",
            "sub-1_rec-ADC_dwi.nii.gz",
            "sub-1_rec-TRACE_dwi.nii.gz",
          ];
          setUploadedFiles(strokeFiles);
          const det = await detectStudies(patientId, strokeFiles);
          setDetection(det);
        } else if (pData.acute_condition === "intracranial_hemorrhage") {
          const hemFiles = ["T1.nifti.hdr", "T1.nifti.img", "head_ct_series.nii.gz"];
          setUploadedFiles(hemFiles);
          const det = await detectStudies(patientId, hemFiles);
          setDetection(det);
        } else {
          const alzFiles = ["T1.nifti.hdr", "T1.nifti.img"];
          setUploadedFiles(alzFiles);
          const det = await detectStudies(patientId, alzFiles);
          setDetection(det);
        }
      } catch (err) {
        console.error("Error initializing new visit", err);
      } finally {
        setLoading(false);
      }
    }
    loadPatient();
  }, [patientId]);

  const handleFolderSelect = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files.length > 0) {
      const names = Array.from(e.target.files).map((f) => f.name);
      setUploadedFiles(names);
      detectStudies(patientId, names).then(setDetection).catch(console.error);
    }
  };

  const handlePresetSelect = (presetName: string, files: string[]) => {
    setUploadedFiles(files);
    detectStudies(patientId, files).then(setDetection).catch(console.error);
  };

  const handleStartAnalysis = async () => {
    setIsAnalyzing(true);
    setAnalysisStep(1); // Reviewing imaging

    try {
      // 1. Create Visit Record
      const visitRes = await createVisit(patientId, {
        patient_id: patientId,
        filenames: uploadedFiles,
        selected_studies: detection?.detected_studies || ["alzheimer"],
        notes: "Current clinic visit study",
      });

      // Step 2: Comparing with previous results
      setTimeout(() => setAnalysisStep(2), 700);

      // 2. Launch Analysis
      await analyzeVisit(patientId, visitRes.visit_id);

      // Step 3: Preparing report
      setTimeout(() => setAnalysisStep(3), 1300);

      // Navigate to patient profile
      setTimeout(() => {
        setIsAnalyzing(false);
        router.push(`/patients/${patientId}`);
      }, 1900);
    } catch (err) {
      console.error("Analysis execution failed", err);
      setIsAnalyzing(false);
    }
  };

  if (loading && !patient) {
    return (
      <div className="flex flex-col items-center justify-center min-h-[50vh]">
        <div className="h-8 w-8 animate-spin rounded-full border-3 border-blue-600 border-t-transparent mb-3" />
        <p className="text-xs font-semibold text-slate-500">Preparing study upload...</p>
      </div>
    );
  }

  return (
    <div className="space-y-8 py-6 max-w-3xl mx-auto animate-fadeIn pb-24">
      {/* Top Breadcrumb */}
      <Link
        href={`/patients/${patientId}`}
        className="inline-flex items-center space-x-1.5 text-xs font-bold text-slate-500 hover:text-blue-600 transition"
      >
        <ArrowLeft className="h-3.5 w-3.5" />
        <span>Back to {patient?.name || "Patient"}</span>
      </Link>

      {/* Header */}
      <div className="space-y-1.5">
        <h1 className="text-2xl sm:text-3xl font-black text-slate-900 tracking-tight">
          New Visit
        </h1>
        <p className="text-sm text-slate-600">
          Add the patient&apos;s latest imaging study for <span className="font-bold text-slate-900">{patient?.name}</span>.
        </p>
      </div>

      {/* Prototype Context Notice */}
      <div className="med-card p-4 bg-slate-50 border-slate-200 flex items-start space-x-3 text-xs text-slate-600">
        <Info className="h-4 w-4 text-blue-600 flex-shrink-0 mt-0.5" />
        <div>
          <span className="font-bold text-slate-900">Current Prototype:</span> Select the study folder manually. (Downstream pipeline is structured for future automated PACS / imaging device ingestion).
        </div>
      </div>

      {/* Main Single Folder Dropzone */}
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
              Choose the complete folder for this patient&apos;s current visit (e.g. {patientId}/). Generated output folders are automatically ignored.
            </p>
          </div>
        </div>

        {/* Native Webkit Directory Input */}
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
            onClick={() => handlePresetSelect("Brain MRI + Stroke", ["T1.nifti.hdr", "T1.nifti.img", "sub-1_rec-ADC_dwi.nii.gz", "sub-1_rec-TRACE_dwi.nii.gz"])}
            className="rounded-xl bg-white hover:bg-blue-50 text-slate-800 hover:text-blue-700 px-3.5 py-2 text-xs font-semibold border border-slate-200 shadow-sm transition"
          >
            Brain MRI + Stroke DWI
          </button>
          <button
            onClick={() => handlePresetSelect("Brain MRI + Head CT", ["T1.nifti.hdr", "T1.nifti.img", "head_ct_series.nii.gz"])}
            className="rounded-xl bg-white hover:bg-blue-50 text-slate-800 hover:text-blue-700 px-3.5 py-2 text-xs font-semibold border border-slate-200 shadow-sm transition"
          >
            Brain MRI + Head CT
          </button>
          <button
            onClick={() => handlePresetSelect("Brain MRI Only", ["T1.nifti.hdr", "T1.nifti.img"])}
            className="rounded-xl bg-white hover:bg-blue-50 text-slate-800 hover:text-blue-700 px-3.5 py-2 text-xs font-semibold border border-slate-200 shadow-sm transition"
          >
            Brain MRI Only
          </button>
        </div>
      </div>

      {/* Study Incomplete Notice */}
      {detection && !detection.ready_to_analyze && (
        <div className="med-card p-6 bg-amber-50/50 border-amber-200 shadow-sm space-y-3 animate-fadeIn">
          <div className="flex items-center space-x-2 text-amber-900 font-bold text-sm">
            <AlertCircle className="h-5 w-5 text-amber-600" />
            <span>Study incomplete</span>
          </div>
          <p className="text-xs text-amber-800 leading-relaxed">
            {detection.friendly_summary || "We couldn't find everything needed to analyze this study. Please select the complete study folder."}
          </p>
          <div className="pt-2">
            <button
              onClick={() => fileInputRef.current?.click()}
              className="inline-flex items-center space-x-1.5 rounded-xl bg-white hover:bg-slate-50 text-slate-800 font-bold text-xs px-4 py-2 border border-slate-200 shadow-sm transition"
            >
              <RefreshCw className="h-3.5 w-3.5" />
              <span>Choose Another Folder</span>
            </button>
          </div>
        </div>
      )}

      {/* Confirmation & Start Analysis Card */}
      {detection && detection.ready_to_analyze && (
        <div className="med-card p-6 bg-white border-slate-200 shadow-sm space-y-4 animate-fadeIn">
          <div className="space-y-2">
            <div className="flex items-center space-x-2 text-xs font-bold text-slate-400 uppercase tracking-wider">
              <span>CURRENT STUDY</span>
            </div>
            <h3 className="text-sm font-bold text-slate-900">
              ✓ Study folder received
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

            <p className="text-xs text-slate-600 pt-1 font-medium">Ready for analysis.</p>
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

      {/* ============================================================= */}
      {/* MODAL: ANALYSIS PROGRESS SCREEN */}
      {/* ============================================================= */}
      {isAnalyzing && (
        <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-slate-900/60 backdrop-blur-sm animate-fadeIn">
          <div className="med-card w-full max-w-md p-8 bg-white border-slate-200 shadow-2xl text-center space-y-6">
            <div className="space-y-2">
              <div className="h-12 w-12 mx-auto flex items-center justify-center rounded-2xl bg-blue-50 text-blue-600">
                <Sparkles className="h-6 w-6 animate-spin" />
              </div>
              <h3 className="text-lg font-bold text-slate-900">
                Analyzing this visit...
              </h3>
            </div>

            <div className="space-y-3 text-left max-w-xs mx-auto text-xs">
              <div className="flex items-center space-x-3 text-slate-800 font-medium">
                <CheckCircle2 className={`h-4 w-4 ${analysisStep >= 1 ? "text-emerald-600" : "text-slate-300"}`} />
                <span>Reviewing brain imaging</span>
              </div>

              <div className="flex items-center space-x-3 text-slate-800 font-medium">
                <CheckCircle2 className={`h-4 w-4 ${analysisStep >= 2 ? "text-emerald-600" : "text-slate-300"}`} />
                <span>Comparing with previous results</span>
              </div>

              <div className="flex items-center space-x-3 text-slate-800 font-medium">
                <span className={`text-sm ${analysisStep >= 3 ? "animate-pulse" : "text-slate-300"}`}>⏳</span>
                <span>Preparing your report</span>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

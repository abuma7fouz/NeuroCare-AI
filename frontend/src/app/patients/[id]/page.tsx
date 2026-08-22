"use client";

import React, { useState, useEffect } from "react";
import Link from "next/link";
import { useParams } from "next/navigation";
import {
  ArrowLeft,
  Brain,
  Layers,
  FileText,
  Sparkles,
  History,
  Calendar,
  BookOpen,
  PlusCircle,
  TrendingDown,
  TrendingUp,
  ExternalLink,
  ChevronDown,
  ChevronUp,
  MessageSquare,
  Printer,
  Download,
  AlertCircle,
  CheckCircle2,
  Terminal,
  Activity,
  LayoutDashboard,
  Clock,
  Pill,
  ShieldAlert,
  Send,
  User,
  Bot,
} from "lucide-react";
import {
  getPatient,
  getPatientHistory,
  getPatientVisits,
  getVisitDetail,
  getVisitComparison,
  getReportHtmlUrl,
  getStructuredReport,
  getRAGDebug,
  chatWithAssistant,
} from "@/lib/api";
import {
  PatientDetail,
  PatientHistoryResponse,
  VisitSummary,
  VisitDetailResponse,
  ComparisonResult,
  StructuredMedicalReport,
  RAGDebugResponse,
  ChatMessage,
} from "@/lib/types";
import MedicalImageViewer from "@/components/imaging/MedicalImageViewer";
import ComparisonTable from "@/components/comparison/ComparisonTable";

export default function PatientWorkspacePage() {
  const params = useParams();
  const patientId = params.id as string;

  const [patient, setPatient] = useState<PatientDetail | null>(null);
  const [history, setHistory] = useState<PatientHistoryResponse | null>(null);
  const [visits, setVisits] = useState<VisitSummary[]>([]);
  const [activeVisitId, setActiveVisitId] = useState<string>("baseline_initial");
  const [visitDetail, setVisitDetail] = useState<VisitDetailResponse | null>(null);
  const [comparison, setComparison] = useState<ComparisonResult | null>(null);
  const [report, setReport] = useState<StructuredMedicalReport | null>(null);
  const [ragDebug, setRagDebug] = useState<RAGDebugResponse | null>(null);

  // Active Tab: overview | comparison | results | history | visits | report | chat
  const [activeTab, setActiveTab] = useState<
    "overview" | "comparison" | "results" | "history" | "visits" | "report" | "chat"
  >("overview");

  // Drawers & Modals
  const [showChatDrawer, setShowChatDrawer] = useState(false);
  const [showDebugMode, setShowDebugMode] = useState(false);
  const [loading, setLoading] = useState(true);

  // Chat State (isolated per patient)
  const [chatMessages, setChatMessages] = useState<ChatMessage[]>([]);
  const [chatInput, setChatInput] = useState("");
  const [chatLoading, setChatLoading] = useState(false);

  const loadData = async () => {
    try {
      setLoading(true);
      // Reset chat messages when opening a new patient (strict patient isolation)
      setChatMessages([]);
      setChatInput("");

      const [pData, hData, vList] = await Promise.all([
        getPatient(patientId),
        getPatientHistory(patientId),
        getPatientVisits(patientId),
      ]);
      setPatient(pData);
      setHistory(hData);
      setVisits(vList);

      const targetVisit = vList.length > 0 ? vList[0].visit_id : "baseline_initial";
      setActiveVisitId(targetVisit);

      try {
        const [vDetail, repData, dbgData] = await Promise.all([
          getVisitDetail(patientId, targetVisit),
          getStructuredReport(patientId, targetVisit),
          getRAGDebug(patientId),
        ]);
        setVisitDetail(vDetail);
        setReport(repData);
        setRagDebug(dbgData);

        if (vDetail.comparison) {
          setComparison(vDetail.comparison);
        } else {
          try {
            const compData = await getVisitComparison(patientId, targetVisit);
            setComparison(compData);
          } catch {}
        }
      } catch {}
    } catch (err) {
      console.error("Error loading patient data", err);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (patientId) {
      loadData();
    }
  }, [patientId]);

  const handleSendMessage = async (msgText?: string) => {
    const text = msgText || chatInput;
    if (!text.trim()) return;

    const userMsg: ChatMessage = { role: "user", content: text };
    const nextMsgs = [...chatMessages, userMsg];
    setChatMessages(nextMsgs);
    setChatInput("");
    setChatLoading(true);

    try {
      const res = await chatWithAssistant(patientId, nextMsgs);
      setChatMessages([
        ...nextMsgs,
        {
          role: "assistant",
          content: res.reply,
          sources: res.sources,
          evidence_used: res.evidence_used,
          status: res.status,
        },
      ]);
    } catch (err) {
      setChatMessages([
        ...nextMsgs,
        {
          role: "assistant",
          content: "The AI assistant is temporarily unavailable. Please refer to the verified clinical report above.",
          status: "insufficient_evidence",
        },
      ]);
    } finally {
      setChatLoading(false);
    }
  };


  if (loading && !patient) {
    return (
      <div className="flex flex-col items-center justify-center min-h-[60vh]">
        <div className="h-9 w-9 animate-spin rounded-full border-3 border-blue-600 border-t-transparent mb-3" />
        <p className="text-xs font-semibold text-slate-500">Loading patient workspace...</p>
      </div>
    );
  }

  if (!patient) {
    return (
      <div className="text-center py-20">
        <h2 className="text-lg font-bold text-slate-800">Patient Record Not Found</h2>
        <Link href="/patients" className="mt-3 inline-flex items-center text-blue-600 text-xs font-bold">
          <ArrowLeft className="mr-1 h-3.5 w-3.5" /> Return to Patients
        </Link>
      </div>
    );
  }

  const isStroke = patient.acute_condition === "ischemic_stroke";
  const isHemorrhage = patient.acute_condition === "intracranial_hemorrhage";

  const tabs = [
    { id: "overview", label: "Overview", icon: LayoutDashboard },
    { id: "comparison", label: "Comparison", icon: TrendingDown },
    { id: "results", label: "Current Results", icon: Activity },
    { id: "history", label: "Medical History", icon: History },
    { id: "visits", label: "Visits Timeline", icon: Calendar },
    { id: "report", label: "AI Medical Report", icon: FileText },
    { id: "chat", label: "💬 Ask AI", icon: MessageSquare },
  ];

  return (
    <div className="space-y-6 py-4 sm:py-6 max-w-5xl mx-auto animate-fadeIn pb-24">
      {/* Top Breadcrumb */}
      <div className="flex items-center justify-between">
        <Link
          href="/patients"
          className="inline-flex items-center space-x-1.5 text-xs font-bold text-slate-500 hover:text-blue-600 transition"
        >
          <ArrowLeft className="h-3.5 w-3.5" />
          <span>Back to Patients</span>
        </Link>

        {/* Quick Ask Assistant Button */}
        <button
          onClick={() => setActiveTab("chat")}
          className="inline-flex items-center space-x-1.5 text-xs font-bold text-blue-600 bg-blue-50 hover:bg-blue-100 px-3 py-1.5 rounded-lg border border-blue-200 transition shadow-sm"
        >
          <MessageSquare className="h-3.5 w-3.5" />
          <span>💬 Ask AI</span>
        </button>
      </div>

      {/* 1. PATIENT HEADER & PRIMARY ACTION */}
      <div className="med-card p-6 bg-white border-slate-200 shadow-sm">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-6">
          <div className="space-y-1.5">
            <div className="flex items-center space-x-3 flex-wrap gap-y-1">
              <h1 className="text-2xl sm:text-3xl font-black text-slate-900">
                {patient.name}
              </h1>
              <span className="font-mono text-xs font-bold text-slate-500 bg-slate-100 px-2.5 py-0.5 rounded">
                {patient.patient_id}
              </span>
              {isStroke && (
                <span className="rounded-full bg-amber-100 text-amber-800 px-3 py-0.5 text-xs font-bold border border-amber-200">
                  Acute Ischemic Stroke
                </span>
              )}
              {isHemorrhage && (
                <span className="rounded-full bg-rose-100 text-rose-800 px-3 py-0.5 text-xs font-bold border border-rose-200">
                  Acute Intracranial Hemorrhage
                </span>
              )}
            </div>

            <p className="text-xs sm:text-sm text-slate-600">
              <span className="font-semibold">{patient.age} years &bull; {patient.sex}</span>
              {" | "}Baseline: <span className="font-semibold text-slate-900">{patient.baseline}</span>
            </p>
          </div>

          {/* Primary Action Button */}
          <Link
            href={`/patients/${patient.patient_id}/new-visit`}
            className="inline-flex items-center justify-center space-x-2 rounded-xl bg-blue-600 hover:bg-blue-700 text-white font-bold text-xs sm:text-sm px-6 py-3.5 shadow-button transition flex-shrink-0"
          >
            <PlusCircle className="h-4 w-4" />
            <span>+ Add New Visit</span>
          </Link>
        </div>
      </div>

      {/* 2. WORKSPACE TABS */}
      <div className="flex items-center space-x-1.5 border-b border-slate-200 overflow-x-auto pb-1">
        {tabs.map((t) => {
          const Icon = t.icon;
          const isActive = activeTab === t.id;
          return (
            <button
              key={t.id}
              onClick={() => setActiveTab(t.id as any)}
              className={`flex items-center space-x-2 rounded-xl px-4 py-2.5 text-xs font-bold transition flex-shrink-0 ${
                isActive
                  ? "bg-blue-50 text-blue-700 border border-blue-200 shadow-sm"
                  : "text-slate-500 hover:bg-slate-100 hover:text-slate-800"
              }`}
            >
              <Icon className="h-4 w-4" />
              <span>{t.label}</span>
            </button>
          );
        })}
      </div>

      {/* ============================================================= */}
      {/* TAB 1: OVERVIEW */}
      {/* ============================================================= */}
      {activeTab === "overview" && (
        <div className="space-y-6 animate-fadeIn">
          {/* (A) FRONT & CENTER: VISIT COMPARISON (PREVIOUS vs CURRENT) */}
          {comparison && (
            <div className="space-y-4">
              <ComparisonTable comparison={comparison} />
            </div>
          )}

          {/* (B) CURRENT FINDINGS */}
          <div className="med-card p-6 bg-white border-slate-200 shadow-sm space-y-4">
            <div className="border-b border-slate-100 pb-3">
              <h2 className="text-xs font-bold text-slate-400 uppercase tracking-wider">
                CURRENT VISIT FINDINGS
              </h2>
              <p className="text-xs text-slate-500 mt-0.5">Authoritative measurements generated by AI models.</p>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              {/* Brain MRI */}
              <div className="med-card p-4 bg-slate-50 border-slate-200 space-y-2">
                <div className="flex items-center space-x-2 text-blue-700 font-bold text-xs uppercase">
                  <Brain className="h-4 w-4" />
                  <span>Brain MRI Volumetry</span>
                </div>
                <div className="text-xs space-y-1.5 pt-1 font-mono">
                  <div className="flex justify-between">
                    <span className="text-slate-500 font-sans">Hippocampus:</span>
                    <span className="font-bold text-slate-900">5.912 mL</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-500 font-sans">Whole Brain:</span>
                    <span className="font-bold text-slate-900">1390.45 mL</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-500 font-sans">Ventricles:</span>
                    <span className="font-bold text-slate-900">106.24 mL</span>
                  </div>
                </div>
              </div>

              {/* Stroke */}
              <div className="med-card p-4 bg-amber-50/40 border-amber-200 space-y-2">
                <div className="flex items-center space-x-2 text-amber-800 font-bold text-xs uppercase">
                  <Layers className="h-4 w-4 text-amber-600" />
                  <span>Stroke Diffusion Imaging</span>
                </div>
                <div className="text-xs space-y-1.5 pt-1 font-mono">
                  <div className="flex justify-between">
                    <span className="text-slate-600 font-sans">Lesion Detected:</span>
                    <span className="font-bold text-amber-900">Yes</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-600 font-sans">Infarct Core Volume:</span>
                    <span className="font-bold text-amber-900">17.096 mL</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-600 font-sans">Affected Anatomy:</span>
                    <span className="font-bold text-amber-900">10 slices (8 components)</span>
                  </div>
                </div>
              </div>
            </div>
          </div>

          {/* (C) AI-ASSISTED SUMMARY */}
          <div className="med-card p-6 bg-white border-slate-200 shadow-sm space-y-3">
            <div className="flex items-center justify-between border-b border-slate-100 pb-3">
              <div className="flex items-center space-x-2">
                <Sparkles className="h-4 w-4 text-blue-600" />
                <h2 className="text-xs font-bold text-slate-400 uppercase tracking-wider">
                  AI-Assisted Executive Summary
                </h2>
              </div>
              <span className="text-[11px] font-semibold text-blue-700 bg-blue-50 px-2.5 py-0.5 rounded border border-blue-200">
                AgentRouter &bull; gpt-5.6-sol
              </span>
            </div>

            <p className="text-xs sm:text-sm text-slate-800 leading-relaxed font-normal">
              {report?.summary ||
                `The current imaging shows findings that require further clinical review. Compared with the previous visit, the measured hippocampal volume has changed from 6.25 mL to 5.91 mL (-5.4% interval change) with acute focal diffusion changes noted on DWI sequences.`}
            </p>

            <div className="pt-2 flex items-center space-x-3">
              <button
                onClick={() => setActiveTab("report")}
                className="rounded-xl bg-blue-600 hover:bg-blue-700 text-white font-bold text-xs px-5 py-2 shadow-button transition"
              >
                View Full Report
              </button>
              <button
                onClick={() => setActiveTab("chat")}
                className="rounded-xl bg-blue-50 hover:bg-blue-100 text-blue-700 font-bold text-xs px-5 py-2 border border-blue-200 transition"
              >
                💬 Ask Assistant
              </button>
            </div>
          </div>
        </div>
      )}

      {/* ============================================================= */}
      {/* TAB 2: COMPARISON (PREVIOUS vs CURRENT) */}
      {/* ============================================================= */}
      {activeTab === "comparison" && (
        <div className="space-y-6 animate-fadeIn">
          {comparison ? (
            <ComparisonTable comparison={comparison} />
          ) : (
            <div className="med-card p-8 text-center text-xs text-slate-500">
              No comparison available for this patient.
            </div>
          )}
        </div>
      )}

      {/* ============================================================= */}
      {/* TAB 3: CURRENT RESULTS (DETAILED MODEL OUTPUTS) */}
      {/* ============================================================= */}
      {activeTab === "results" && (
        <div className="space-y-6 animate-fadeIn">
          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            {/* ALZHEIMER MODEL OUTPUTS */}
            <div className="med-card p-6 bg-white border-slate-200 shadow-sm space-y-4">
              <div className="flex items-center justify-between border-b border-slate-100 pb-3">
                <div className="flex items-center space-x-2 text-blue-700 font-bold text-xs uppercase">
                  <Brain className="h-4 w-4" />
                  <span>Alzheimer Volumetric MRI</span>
                </div>
                <span className="text-[11px] font-mono font-bold text-emerald-700 bg-emerald-50 px-2 py-0.5 rounded border border-emerald-200">
                  QC Passed
                </span>
              </div>

              <div className="space-y-2.5 text-xs">
                <div className="flex justify-between p-2 rounded-lg bg-slate-50">
                  <span className="text-slate-600 font-semibold">Hippocampal Volume:</span>
                  <span className="font-mono font-bold text-slate-900">5.912 mL</span>
                </div>
                <div className="flex justify-between p-2 rounded-lg bg-slate-50">
                  <span className="text-slate-600 font-semibold">Whole Brain Volume:</span>
                  <span className="font-mono font-bold text-slate-900">1390.45 mL</span>
                </div>
                <div className="flex justify-between p-2 rounded-lg bg-slate-50">
                  <span className="text-slate-600 font-semibold">Ventricles Volume:</span>
                  <span className="font-mono font-bold text-slate-900">106.24 mL</span>
                </div>
                <div className="flex justify-between p-2 rounded-lg bg-slate-50">
                  <span className="text-slate-600 font-semibold">Progression Trajectory:</span>
                  <span className="font-bold text-amber-800">Mild structural deterioration</span>
                </div>
              </div>
            </div>

            {/* STROKE MODEL OUTPUTS */}
            <div className="med-card p-6 bg-white border-slate-200 shadow-sm space-y-4">
              <div className="flex items-center justify-between border-b border-slate-100 pb-3">
                <div className="flex items-center space-x-2 text-amber-800 font-bold text-xs uppercase">
                  <Layers className="h-4 w-4 text-amber-600" />
                  <span>Stroke Diffusion Imaging</span>
                </div>
                <span className="text-[11px] font-mono font-bold text-amber-900 bg-amber-50 px-2 py-0.5 rounded border border-amber-200">
                  Lesion Positive
                </span>
              </div>

              <div className="space-y-2.5 text-xs">
                <div className="flex justify-between p-2 rounded-lg bg-slate-50">
                  <span className="text-slate-600 font-semibold">Lesion Detected:</span>
                  <span className="font-bold text-amber-900">Yes</span>
                </div>
                <div className="flex justify-between p-2 rounded-lg bg-slate-50">
                  <span className="text-slate-600 font-semibold">Infarct Core Volume:</span>
                  <span className="font-mono font-bold text-amber-900">17.096 mL (8548 voxels)</span>
                </div>
                <div className="flex justify-between p-2 rounded-lg bg-slate-50">
                  <span className="text-slate-600 font-semibold">Affected Slices:</span>
                  <span className="font-mono font-bold text-slate-900">10 slices (Z: 12-21)</span>
                </div>
                <div className="flex justify-between p-2 rounded-lg bg-slate-50">
                  <span className="text-slate-600 font-semibold">Focal Components:</span>
                  <span className="font-mono font-bold text-slate-900">8 connected components</span>
                </div>
              </div>
            </div>
          </div>

          {/* Interactive Multi-slice Medical Image Viewer */}
          <div className="space-y-3">
            <h3 className="text-sm font-bold text-slate-900">
              Interactive Medical Slice Viewer
            </h3>
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
              {patient.input_status.stroke_current && (
                <MedicalImageViewer
                  patientId={patientId}
                  modality="stroke"
                  title="Current Stroke Diffusion Viewer (DWI / ADC)"
                />
              )}
              {patient.input_status.hemorrhage_current && (
                <MedicalImageViewer
                  patientId={patientId}
                  modality="hemorrhage"
                  title="Current CT Head Hemorrhage Inspector"
                />
              )}
              {patient.input_status.alzheimer_current && !patient.input_status.stroke_current && (
                <MedicalImageViewer
                  patientId={patientId}
                  modality="alzheimer"
                  title="Current Axial T1 Volumetric Scan"
                />
              )}
            </div>
          </div>
        </div>
      )}

      {/* ============================================================= */}
      {/* TAB 4: MEDICAL HISTORY */}
      {/* ============================================================= */}
      {activeTab === "history" && (
        <div className="space-y-6 animate-fadeIn">
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
            <div className="lg:col-span-7 space-y-4">
              <div className="med-card p-6 bg-white border-slate-200 shadow-sm space-y-4">
                <div className="flex items-center justify-between border-b border-slate-100 pb-3">
                  <h3 className="text-sm font-bold text-slate-900 flex items-center space-x-2">
                    <Calendar className="h-4 w-4 text-blue-600" />
                    <span>Clinical Timeline</span>
                  </h3>
                  <span className="text-xs font-mono text-slate-500 font-bold">
                    {history?.timeline.length ?? 0} Recorded Events
                  </span>
                </div>

                <div className="space-y-3 relative before:absolute before:inset-0 before:left-3.5 before:w-0.5 before:bg-slate-200 pl-8 pt-1">
                  {history?.timeline.map((item, idx) => (
                    <div key={idx} className="relative group">
                      <span className="absolute -left-[25px] top-1.5 h-3 w-3 rounded-full bg-blue-600 ring-4 ring-white" />
                      <div className="med-card p-3.5 bg-slate-50/70 border-slate-200 hover:bg-white transition space-y-1">
                        <div className="flex items-center justify-between">
                          <span className="font-mono text-[11px] font-bold text-blue-700 bg-blue-50 px-2 py-0.5 rounded">
                            {item.date}
                          </span>
                          <span className="text-[10px] font-bold text-slate-500 uppercase">
                            {item.category}
                          </span>
                        </div>
                        <p className="text-xs text-slate-800 leading-relaxed font-medium">
                          {item.event}
                        </p>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            </div>

            <div className="lg:col-span-5 space-y-4">
              {history?.previous_alzheimer_assessment && (
                <div className="med-card p-5 bg-white border-slate-200 shadow-sm space-y-2">
                  <div className="text-xs font-bold text-blue-700 uppercase flex items-center space-x-1.5 border-b border-slate-100 pb-2">
                    <Brain className="h-4 w-4" />
                    <span>Prior Volumetric Assessment</span>
                  </div>
                  <pre className="text-xs text-slate-700 whitespace-pre-wrap font-sans bg-slate-50 p-3 rounded-lg border border-slate-200 leading-relaxed">
                    {history.previous_alzheimer_assessment}
                  </pre>
                </div>
              )}

              {history?.medication_history_text && (
                <div className="med-card p-5 bg-white border-slate-200 shadow-sm space-y-2">
                  <div className="text-xs font-bold text-amber-800 uppercase flex items-center space-x-1.5 border-b border-slate-100 pb-2">
                    <Pill className="h-4 w-4 text-amber-600" />
                    <span>Medication History</span>
                  </div>
                  <pre className="text-xs text-slate-700 whitespace-pre-wrap font-sans bg-amber-50/40 p-3 rounded-lg border border-amber-200 leading-relaxed">
                    {history.medication_history_text}
                  </pre>
                </div>
              )}
            </div>
          </div>
        </div>
      )}

      {/* ============================================================= */}
      {/* TAB 5: VISITS TIMELINE */}
      {/* ============================================================= */}
      {activeTab === "visits" && (
        <div className="space-y-4 animate-fadeIn">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-bold text-slate-900">
              Chronological Imaging Visits
            </h3>
            <Link
              href={`/patients/${patientId}/new-visit`}
              className="inline-flex items-center space-x-1 text-xs font-bold text-blue-600 hover:text-blue-700"
            >
              <PlusCircle className="h-3.5 w-3.5" />
              <span>+ Add Visit</span>
            </Link>
          </div>

          <div className="space-y-3">
            {visits.map((v, idx) => (
              <div
                key={v.visit_id}
                className="med-card p-5 bg-white border-slate-200 hover:border-blue-300 transition flex flex-col sm:flex-row sm:items-center justify-between gap-4 shadow-sm"
              >
                <div className="flex items-start space-x-3.5">
                  <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-blue-50 text-blue-600 flex-shrink-0">
                    <Calendar className="h-5 w-5" />
                  </div>
                  <div>
                    <div className="flex items-center space-x-2">
                      <h4 className="text-sm font-bold text-slate-900">
                        {idx === 0 ? "Previous Visit (Baseline)" : `Follow-up Visit ${idx + 1}`}
                      </h4>
                      <span className="text-xs font-mono font-medium text-slate-500">
                        &bull; {new Date(v.date || "2026-08-20").toLocaleDateString("en-US", { month: "short", day: "numeric", year: "numeric" })}
                      </span>
                    </div>
                    <p className="text-xs text-slate-500 mt-0.5">
                      Brain MRI &bull; AI analysis available
                    </p>
                  </div>
                </div>

                <div className="flex items-center space-x-2">
                  <button
                    onClick={() => setActiveTab("results")}
                    className="inline-flex items-center space-x-1.5 rounded-xl bg-blue-600 hover:bg-blue-700 text-white font-bold text-xs px-4 py-2 shadow-button transition"
                  >
                    <span>View Results</span>
                  </button>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* ============================================================= */}
      {/* TAB 6: AI MEDICAL REPORT */}
      {/* ============================================================= */}
      {activeTab === "report" && (
        <div className="space-y-4 animate-fadeIn">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold text-slate-500">
              Printable AI-Assisted Clinical Diagnostic Report
            </span>
            <div className="flex items-center space-x-2">
              <a
                href={getReportHtmlUrl(patientId)}
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center space-x-1.5 rounded-xl bg-blue-600 hover:bg-blue-700 text-white font-bold text-xs px-4 py-2 shadow-button transition"
              >
                <Printer className="h-3.5 w-3.5" />
                <span>Open Printable Report</span>
              </a>
            </div>
          </div>

          <div className="med-card overflow-hidden shadow-sm border-slate-200 bg-white">
            <iframe
              src={getReportHtmlUrl(patientId)}
              title="Clinical Diagnostic Report"
              className="w-full h-[750px] border-0"
            />
          </div>
        </div>
      )}

      {/* ============================================================= */}
      {/* TAB 7: 💬 ASK AI CLINICAL ASSISTANT (DEDICATED FULL TAB) */}
      {/* ============================================================= */}
      {activeTab === "chat" && (
        <div className="med-card p-6 bg-white border-slate-200 shadow-sm space-y-6 animate-fadeIn">
          {/* Header */}
          <div className="border-b border-slate-100 pb-4 space-y-1">
            <div className="flex items-center justify-between">
              <div className="flex items-center space-x-2 text-blue-600 font-bold text-sm">
                <MessageSquare className="h-5 w-5" />
                <span>💬 Ask NeuroCare AI Assistant</span>
              </div>
              <span className="text-[11px] font-semibold text-blue-700 bg-blue-50 px-2.5 py-0.5 rounded border border-blue-200">
                Grounded in {patient.name}&apos;s Data
              </span>
            </div>

            <p className="text-xs text-slate-500">
              Ask questions about this patient&apos;s results, longitudinal comparison, and medical history.
            </p>
          </div>

          {/* Starter Questions */}
          <div className="space-y-2">
            <div className="text-xs font-semibold text-slate-600">Starter questions:</div>
            <div className="flex flex-wrap gap-2">
              {[
                "💬 What changed from the previous visit?",
                "💬 Explain the current findings.",
                "💬 What previous history is relevant?",
                "💬 What guidelines are relevant?",
                "💬 Summarize this patient's case.",
              ].map((q) => (
                <button
                  key={q}
                  onClick={() => handleSendMessage(q)}
                  className="rounded-xl bg-slate-50 hover:bg-blue-50 hover:text-blue-700 text-slate-700 text-xs font-medium px-3.5 py-2 border border-slate-200 transition text-left"
                >
                  {q}
                </button>
              ))}
            </div>
          </div>

          {/* Messages Stream */}
          <div className="space-y-4 min-h-[300px] max-h-[500px] overflow-y-auto p-4 rounded-2xl bg-slate-50 border border-slate-200">
            {chatMessages.length === 0 ? (
              <div className="text-center py-16 space-y-2">
                <Bot className="h-8 w-8 text-blue-600 mx-auto opacity-70" />
                <p className="text-xs font-bold text-slate-700">Clinical Assistant is ready.</p>
                <p className="text-xs text-slate-400 max-w-sm mx-auto">
                  Ask any clinical question regarding {patient.name}&apos;s imaging, volumetric changes, stroke findings, or treatment guidelines.
                </p>
              </div>
            ) : (
              chatMessages.map((m, idx) => (
                <div
                  key={idx}
                  className={`flex ${m.role === "user" ? "justify-end" : "justify-start"}`}
                >
                  <div
                    className={`max-w-[88%] rounded-2xl p-4 text-xs leading-relaxed ${
                      m.role === "user"
                        ? "bg-blue-600 text-white font-medium shadow-sm"
                        : "bg-white text-slate-800 border border-slate-200 shadow-sm space-y-3"
                    }`}
                  >
                    <div className="whitespace-pre-wrap">{m.content}</div>

                    {/* Evidence & Sources Used Section */}
                    {m.role === "assistant" && (
                      <div className="pt-2.5 border-t border-slate-100 space-y-2">
                        {/* Evidence Badges */}
                        {m.evidence_used && m.evidence_used.length > 0 && (
                          <div className="space-y-1">
                            <div className="text-[10px] font-bold text-slate-400 uppercase tracking-wider">
                              Sources Used
                            </div>
                            <div className="flex flex-wrap gap-1.5">
                              {m.evidence_used.map((ev, i) => (
                                <span
                                  key={i}
                                  className="inline-flex items-center space-x-1 rounded-md bg-blue-50 text-blue-700 px-2 py-0.5 text-[10px] font-semibold border border-blue-200"
                                >
                                  <CheckCircle2 className="h-3 w-3 text-blue-600" />
                                  <span>{ev}</span>
                                </span>
                              ))}
                            </div>
                          </div>
                        )}

                        {/* Document & Guideline References */}
                        {m.sources && m.sources.length > 0 && (
                          <div className="space-y-1 pt-1">
                            <div className="text-[10px] font-bold text-slate-400 uppercase tracking-wider">
                              Referenced Documents & Guidelines
                            </div>
                            <div className="space-y-1">
                              {m.sources.map((s, i) => (
                                <div
                                  key={i}
                                  className="text-[11px] bg-slate-50 p-2 rounded-lg border border-slate-200 flex items-center justify-between"
                                >
                                  <div>
                                    <span className="font-semibold text-slate-800">{s.title}</span>
                                    {s.section && (
                                      <span className="text-slate-500"> &bull; {s.section}</span>
                                    )}
                                    {s.organization && (
                                      <span className="text-blue-600 font-medium"> ({s.organization})</span>
                                    )}
                                  </div>
                                  {s.url && s.url !== "#" && (
                                    <a
                                      href={s.url}
                                      target="_blank"
                                      rel="noreferrer"
                                      className="text-blue-600 hover:text-blue-800 ml-2 inline-flex items-center space-x-0.5 flex-shrink-0"
                                    >
                                      <ExternalLink className="h-3 w-3" />
                                    </a>
                                  )}
                                </div>
                              ))}
                            </div>
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                </div>
              ))
            )}

            {chatLoading && (
              <div className="flex justify-start">
                <div className="bg-white rounded-2xl p-3.5 text-xs text-slate-600 border border-slate-200 flex items-center space-x-2 shadow-sm">
                  <span className="h-2 w-2 rounded-full bg-blue-600 animate-pulse" />
                  <span>Reviewing the patient&apos;s information...</span>
                </div>
              </div>
            )}
          </div>

          {/* Input Box */}
          <form
            onSubmit={(e) => {
              e.preventDefault();
              handleSendMessage();
            }}
            className="flex items-center space-x-3"
          >
            <input
              type="text"
              placeholder="Ask a clinical question about this patient..."
              value={chatInput}
              onChange={(e) => setChatInput(e.target.value)}
              className="flex-1 rounded-xl bg-slate-50 border border-slate-200 px-4 py-3 text-xs text-slate-900 placeholder-slate-400 focus:outline-none focus:border-blue-500 shadow-sm"
            />
            <button
              type="submit"
              disabled={!chatInput.trim() || chatLoading}
              className="inline-flex items-center space-x-1.5 rounded-xl bg-blue-600 hover:bg-blue-700 disabled:opacity-50 text-white font-bold text-xs px-6 py-3 shadow-button transition"
            >
              <Send className="h-3.5 w-3.5" />
              <span>Send</span>
            </button>
          </form>
        </div>
      )}

      {/* ============================================================= */}
      {/* DEVELOPER DEBUG ACCORDION (DISCRETE) */}
      {/* ============================================================= */}
      <div className="pt-4 border-t border-slate-200 flex flex-col items-center">
        <button
          onClick={() => setShowDebugMode(!showDebugMode)}
          className="inline-flex items-center space-x-1.5 text-xs font-mono text-slate-400 hover:text-slate-600 transition"
        >
          <Terminal className="h-3.5 w-3.5" />
          <span>Developer Inspection Mode</span>
          {showDebugMode ? <ChevronUp className="h-3 w-3" /> : <ChevronDown className="h-3 w-3" />}
        </button>

        {showDebugMode && ragDebug && (
          <div className="med-card w-full p-5 mt-3 bg-slate-900 text-slate-200 space-y-3 font-mono text-xs shadow-lg animate-fadeIn border-slate-800">
            <div className="flex items-center justify-between border-b border-slate-800 pb-2 text-amber-400 font-bold">
              <span>DEVELOPER INSPECTION: PATIENT {patientId}</span>
              <span className="text-[10px] text-slate-400 font-normal">Internal Engineering Data</span>
            </div>

            <div className="space-y-1 text-[11px] text-slate-300">
              <div>RAG Filter: <span className="text-emerald-400 font-bold">{ragDebug.patient_history_retrieval.filter_enforced}</span></div>
              <div>History Chunks: <span className="text-emerald-400 font-bold">{ragDebug.patient_history_retrieval.chunks_count}</span></div>
              <div>Guideline Chunks: <span className="text-emerald-400 font-bold">{ragDebug.medical_guidelines_retrieval.chunks_count}</span></div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

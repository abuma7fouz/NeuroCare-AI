"use client";

import React, { useState, useEffect, useRef } from "react";
import {
  CheckCircle2,
  XCircle,
  Clock,
  Sparkles,
  ChevronDown,
  ChevronUp,
  Terminal,
  Activity,
  Check,
  Circle,
  Loader2,
} from "lucide-react";
import { JobStatusResponse } from "@/lib/types";

interface Props {
  jobId: string;
  patientId: string;
  patientName?: string;
  isOpen: boolean;
  onClose: () => void;
  onComplete?: () => void;
}

export default function LiveExecutionModal({
  jobId,
  patientId,
  patientName = "Patient",
  isOpen,
  onClose,
  onComplete,
}: Props) {
  const [job, setJob] = useState<JobStatusResponse | null>(null);
  const [elapsedSec, setElapsedSec] = useState<number>(0);
  const [showTechnicalDetails, setShowTechnicalDetails] = useState(false);
  const wsRef = useRef<WebSocket | null>(null);

  // Timer
  useEffect(() => {
    if (!isOpen) return;
    const start = Date.now();
    const interval = setInterval(() => {
      setElapsedSec(Math.floor((Date.now() - start) / 1000));
    }, 1000);
    return () => clearInterval(interval);
  }, [isOpen]);

  // WebSocket Connection
  useEffect(() => {
    if (!isOpen || !jobId) return;

    const wsUrl = `ws://127.0.0.1:8000/api/analysis/ws/${jobId}`;
    const ws = new WebSocket(wsUrl);
    wsRef.current = ws;

    ws.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data);
        setJob(data);
        if (data.status === "completed") {
          if (onComplete) onComplete();
        }
      } catch (err) {
        console.error("WS Parse error", err);
      }
    };

    ws.onerror = () => {
      // Fallback polling if WS fails
      const poll = setInterval(async () => {
        try {
          const res = await fetch(`http://127.0.0.1:8000/api/analysis/status/${jobId}`);
          if (res.ok) {
            const data = await res.json();
            setJob(data);
            if (data.status === "completed" || data.status === "failed") {
              clearInterval(poll);
              if (data.status === "completed" && onComplete) onComplete();
            }
          }
        } catch {}
      }, 1500);
      return () => clearInterval(poll);
    };

    return () => {
      ws.close();
    };
  }, [isOpen, jobId, onComplete]);

  if (!isOpen) return null;

  const pct = job?.progress_percentage || 0;
  const isFinished = job?.status === "completed" || job?.status === "failed";
  const isFailed = job?.status === "failed";

  // Clean Clinical Milestones
  const steps = [
    { label: "Input validated", threshold: 25 },
    { label: "Previous results loaded", threshold: 35 },
    { label: "Running analysis on current scan", threshold: 85 },
    { label: "Comparing results with previous baseline", threshold: 95 },
    { label: "Preparing summary & report", threshold: 100 },
  ];

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/50 backdrop-blur-sm p-4 animate-fadeIn">
      <div className="med-card w-full max-w-lg border-slate-200 shadow-2xl overflow-hidden flex flex-col bg-white p-6 sm:p-8 space-y-6">
        {/* Header */}
        <div className="text-center space-y-1.5 border-b border-slate-100 pb-5">
          <div className="inline-flex items-center space-x-1.5 rounded-full bg-brand-mint px-3 py-1 text-xs font-bold text-brand-teal-dark">
            <Activity className="h-3.5 w-3.5" />
            <span>CLINICAL AI WORKSTATION</span>
          </div>
          <h2 className="text-xl sm:text-2xl font-black text-slate-900">
            {isFinished ? "Analysis Completed" : "Analyzing Current Visit"}
          </h2>
          <p className="text-xs text-slate-500 font-semibold">
            {patientName} &bull; <span className="font-mono">{patientId}</span>
          </p>
        </div>

        {/* Clean Clinical Step Progress List */}
        <div className="space-y-3.5 py-2">
          {steps.map((step, idx) => {
            const isDone = pct >= step.threshold || isFinished;
            const isCurrent = !isFinished && pct >= (steps[idx - 1]?.threshold || 0) && pct < step.threshold;

            return (
              <div key={idx} className="flex items-center space-x-3 text-xs">
                <div
                  className={`flex h-6 w-6 items-center justify-center rounded-full flex-shrink-0 transition-colors ${
                    isDone
                      ? "bg-emerald-100 text-emerald-700"
                      : isCurrent
                      ? "bg-brand-mint text-brand-teal-dark animate-pulse"
                      : "bg-slate-100 text-slate-400"
                  }`}
                >
                  {isDone ? (
                    <Check className="h-3.5 w-3.5 font-bold" />
                  ) : isCurrent ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin text-brand-teal" />
                  ) : (
                    <Circle className="h-2.5 w-2.5 fill-slate-300 text-slate-300" />
                  )}
                </div>

                <span
                  className={`font-semibold ${
                    isDone
                      ? "text-slate-800"
                      : isCurrent
                      ? "text-brand-teal-dark font-bold"
                      : "text-slate-400"
                  }`}
                >
                  {step.label}
                </span>
              </div>
            );
          })}
        </div>

        {/* Status Message */}
        <div className="text-center pt-2">
          {!isFinished ? (
            <p className="text-xs text-slate-400 font-medium">Please wait...</p>
          ) : isFailed ? (
            <div className="rounded-xl bg-rose-50 border border-rose-200 p-3 text-xs text-rose-800 font-bold">
              Analysis failed: {job?.error || "Unknown error occurred"}
            </div>
          ) : (
            <div className="rounded-xl bg-emerald-50 border border-emerald-200 p-3 text-xs text-emerald-800 font-bold flex items-center justify-center space-x-2">
              <CheckCircle2 className="h-4 w-4 text-emerald-600" />
              <span>Results & Comparison Ready</span>
            </div>
          )}
        </div>

        {/* Optional Collapsible Technical Details (Hidden by Default) */}
        <div className="pt-2 border-t border-slate-100">
          <button
            onClick={() => setShowTechnicalDetails(!showTechnicalDetails)}
            className="flex items-center justify-between w-full text-[11px] font-semibold text-slate-400 hover:text-slate-600 transition py-1"
          >
            <span>Technical Details</span>
            {showTechnicalDetails ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
          </button>

          {showTechnicalDetails && (
            <div className="mt-2 rounded-xl bg-slate-950 p-3 font-mono text-[11px] text-slate-300 max-h-36 overflow-y-auto space-y-1">
              {job?.logs?.map((l, i) => (
                <div key={i} className="text-slate-300">{l}</div>
              )) || <div className="text-slate-500 italic">No logs recorded.</div>}
            </div>
          )}
        </div>

        {/* Action Button */}
        {isFinished && (
          <button
            onClick={onClose}
            className="w-full rounded-xl bg-brand-teal hover:bg-brand-teal-dark text-white font-bold py-3 text-xs shadow-md transition"
          >
            View Results & Comparison
          </button>
        )}
      </div>
    </div>
  );
}

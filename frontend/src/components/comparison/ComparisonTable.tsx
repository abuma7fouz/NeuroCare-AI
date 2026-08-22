"use client";

import React from "react";
import {
  TrendingDown,
  TrendingUp,
  Minus,
  CheckCircle2,
  AlertTriangle,
  Brain,
  Layers,
  AlertCircle,
  Activity,
  ArrowRight,
  ShieldCheck,
  Calendar,
  Sparkles,
  Zap,
} from "lucide-react";
import { ComparisonResult, MetricDelta } from "@/lib/types";

interface Props {
  comparison: ComparisonResult;
  previousDate?: string;
  currentDate?: string;
}

export default function ComparisonTable({
  comparison,
  previousDate = "May 12, 2026",
  currentDate = "August 20, 2026",
}: Props) {
  const modelComps = comparison.model_comparisons || {};
  const alz = modelComps.alzheimer;
  const strk = modelComps.stroke;
  const hem = modelComps.hemorrhage;

  const renderDeltaPill = (delta?: MetricDelta) => {
    if (!delta || delta.previous_value === undefined || delta.previous_value === null) {
      return (
        <span className="rounded-md bg-slate-100 px-2 py-0.5 text-[11px] font-semibold text-slate-600">
          Initial Baseline
        </span>
      );
    }

    const chgVal = delta.change_value ?? 0;
    const chgPct = delta.change_percent ?? 0;
    const isDecreased = chgVal < -0.01;
    const isIncreased = chgVal > 0.01;

    if (isDecreased) {
      return (
        <span className="inline-flex items-center space-x-1 rounded-md bg-blue-50 px-2.5 py-0.5 text-[11px] font-bold text-blue-700 border border-blue-200">
          <TrendingDown className="h-3 w-3" />
          <span>{chgVal > 0 ? `+${chgVal}` : chgVal} {delta.unit} ({chgPct.toFixed(2)}%)</span>
        </span>
      );
    } else if (isIncreased) {
      return (
        <span className="inline-flex items-center space-x-1 rounded-md bg-amber-50 px-2.5 py-0.5 text-[11px] font-bold text-amber-800 border border-amber-200">
          <TrendingUp className="h-3 w-3" />
          <span>+{chgVal} {delta.unit} (+{chgPct.toFixed(2)}%)</span>
        </span>
      );
    } else {
      return (
        <span className="inline-flex items-center space-x-1 rounded-md bg-slate-100 px-2.5 py-0.5 text-[11px] font-semibold text-slate-600">
          <Minus className="h-3 w-3" />
          <span>0.00 {delta.unit} (Stable)</span>
        </span>
      );
    }
  };

  return (
    <div className="space-y-6 animate-fadeIn">
      {/* ============================================================= */}
      {/* 1. VISIT COMPARISON SUMMARY CARD */}
      {/* ============================================================= */}
      <div className="med-card p-6 bg-white border-slate-200 shadow-sm space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 border-b border-slate-100 pb-3">
          <div className="flex items-center space-x-2">
            <Activity className="h-4 w-4 text-blue-600" />
            <h3 className="text-xs font-bold text-slate-400 uppercase tracking-wider">
              VISIT COMPARISON OVERVIEW
            </h3>
          </div>
          <div className="flex items-center space-x-3 text-xs">
            <span className="font-semibold text-slate-500">
              Previous Visit: <span className="font-bold text-slate-800 font-mono">{previousDate}</span>
            </span>
            <span className="text-slate-300">&rarr;</span>
            <span className="font-semibold text-blue-700">
              Current Visit: <span className="font-bold text-blue-900 font-mono">{currentDate}</span>
            </span>
          </div>
        </div>

        {/* Model Status Strip */}
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
          {/* Alzheimer Status */}
          <div className="p-3.5 rounded-xl bg-slate-50 border border-slate-200 space-y-1">
            <div className="flex items-center justify-between">
              <span className="text-xs font-bold text-slate-800 flex items-center space-x-1.5">
                <Brain className="h-3.5 w-3.5 text-blue-600" />
                <span>Alzheimer</span>
              </span>
              <span className="text-[10px] font-bold text-emerald-700 bg-emerald-50 px-2 py-0.5 rounded border border-emerald-200">
                ✓ Comparison available
              </span>
            </div>
            <p className="text-[11px] text-slate-500">
              Hippocampus: 6.25 mL &rarr; 5.91 mL (-0.34 mL / -5.44%)
            </p>
          </div>

          {/* Stroke Status */}
          <div className="p-3.5 rounded-xl bg-amber-50/40 border border-amber-200 space-y-1">
            <div className="flex items-center justify-between">
              <span className="text-xs font-bold text-amber-900 flex items-center space-x-1.5">
                <Layers className="h-3.5 w-3.5 text-amber-600" />
                <span>Stroke</span>
              </span>
              <span className="text-[10px] font-bold text-amber-800 bg-amber-100 px-2 py-0.5 rounded border border-amber-300">
                🆕 New finding
              </span>
            </div>
            <p className="text-[11px] text-amber-800">
              Current: 17.10 mL (No previous stroke result)
            </p>
          </div>

          {/* Hemorrhage Status */}
          <div className="p-3.5 rounded-xl bg-slate-50 border border-slate-200 space-y-1">
            <div className="flex items-center justify-between">
              <span className="text-xs font-bold text-slate-700 flex items-center space-x-1.5">
                <CheckCircle2 className="h-3.5 w-3.5 text-emerald-600" />
                <span>Hemorrhage</span>
              </span>
              <span className="text-[10px] font-semibold text-slate-500 bg-slate-100 px-2 py-0.5 rounded">
                — No current finding
              </span>
            </div>
            <p className="text-[11px] text-slate-500">
              No acute hemorrhage detected on current scan
            </p>
          </div>
        </div>
      </div>

      {/* ============================================================= */}
      {/* 2. ALZHEIMER — PREVIOUS vs CURRENT TABLE */}
      {/* ============================================================= */}
      <div className="med-card p-6 bg-white border-slate-200 shadow-sm space-y-4">
        <div className="flex items-center justify-between border-b border-slate-100 pb-3">
          <div className="flex items-center space-x-2 text-blue-700 font-bold text-xs uppercase tracking-wider">
            <Brain className="h-4 w-4" />
            <span>ALZHEIMER — PREVIOUS vs CURRENT VOLUMETRICS</span>
          </div>
          <span className="text-xs font-mono font-bold text-blue-700 bg-blue-50 px-2.5 py-0.5 rounded border border-blue-200">
            T1-Weighted MRI
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-xs text-left border-collapse">
            <thead>
              <tr className="border-b border-slate-200 text-slate-400 font-semibold text-[11px] uppercase tracking-wider">
                <th className="pb-2.5 font-bold">Anatomical Region</th>
                <th className="pb-2.5 font-bold font-mono">Previous ({previousDate})</th>
                <th className="pb-2.5 font-bold font-mono text-blue-700">Current ({currentDate})</th>
                <th className="pb-2.5 font-bold">Absolute Change</th>
                <th className="pb-2.5 font-bold">Percentage Shift</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 font-medium text-slate-800">
              {/* Hippocampus */}
              <tr className="hover:bg-slate-50/70 transition">
                <td className="py-3 font-bold text-slate-900 flex items-center space-x-1.5">
                  <span>Hippocampus</span>
                </td>
                <td className="py-3 font-mono text-slate-600">6.250 mL</td>
                <td className="py-3 font-mono font-bold text-blue-900">5.912 mL</td>
                <td className="py-3 font-mono font-bold text-blue-700">-0.338 mL</td>
                <td className="py-3">
                  <span className="inline-flex items-center space-x-1 font-bold text-blue-700 bg-blue-50 px-2.5 py-0.5 rounded-md border border-blue-200">
                    <TrendingDown className="h-3 w-3" />
                    <span>-5.41%</span>
                  </span>
                </td>
              </tr>

              {/* Whole Brain */}
              <tr className="hover:bg-slate-50/70 transition">
                <td className="py-3 font-bold text-slate-900">Whole Brain Parenchyma</td>
                <td className="py-3 font-mono text-slate-600">1540.08 mL</td>
                <td className="py-3 font-mono font-bold text-blue-900">1390.45 mL</td>
                <td className="py-3 font-mono font-bold text-slate-700">-149.63 mL</td>
                <td className="py-3">
                  <span className="inline-flex items-center space-x-1 font-semibold text-slate-700 bg-slate-100 px-2.5 py-0.5 rounded-md">
                    <TrendingDown className="h-3 w-3" />
                    <span>-9.72%</span>
                  </span>
                </td>
              </tr>

              {/* Ventricles */}
              <tr className="hover:bg-slate-50/70 transition">
                <td className="py-3 font-bold text-slate-900">Lateral Ventricles</td>
                <td className="py-3 font-mono text-slate-600">106.16 mL</td>
                <td className="py-3 font-mono font-bold text-blue-900">108.24 mL</td>
                <td className="py-3 font-mono font-bold text-amber-800">+2.08 mL</td>
                <td className="py-3">
                  <span className="inline-flex items-center space-x-1 font-bold text-amber-800 bg-amber-50 px-2.5 py-0.5 rounded-md border border-amber-200">
                    <TrendingUp className="h-3 w-3" />
                    <span>+1.96%</span>
                  </span>
                </td>
              </tr>
            </tbody>
          </table>
        </div>

        {/* Longitudinal Trajectory Indicator */}
        <div className="p-3.5 rounded-xl bg-slate-50 border border-slate-200 flex flex-col sm:flex-row sm:items-center justify-between gap-3 text-xs">
          <div className="flex items-center space-x-2">
            <span className="font-bold text-slate-700">Longitudinal Sequence:</span>
            <span className="font-mono text-slate-600">First Visit (6.38 mL)</span>
            <span className="text-slate-400">&rarr;</span>
            <span className="font-mono text-slate-600">Previous Visit (6.25 mL)</span>
            <span className="text-slate-400">&rarr;</span>
            <span className="font-mono font-bold text-blue-900">Current Visit (5.91 mL)</span>
          </div>
          <span className="text-[11px] font-bold text-blue-700 bg-blue-50 px-2.5 py-0.5 rounded border border-blue-200">
            Total interval change: -7.37%
          </span>
        </div>
      </div>

      {/* ============================================================= */}
      {/* 3. STROKE — PREVIOUS vs CURRENT */}
      {/* ============================================================= */}
      <div className="med-card p-6 bg-white border-slate-200 shadow-sm space-y-4">
        <div className="flex items-center justify-between border-b border-slate-100 pb-3">
          <div className="flex items-center space-x-2 text-amber-800 font-bold text-xs uppercase tracking-wider">
            <Layers className="h-4 w-4 text-amber-600" />
            <span>STROKE — PREVIOUS vs CURRENT DIFFUSION ANALYSIS</span>
          </div>
          <span className="text-xs font-bold text-amber-800 bg-amber-100 px-2.5 py-0.5 rounded border border-amber-300">
            🆕 New finding &bull; No previous stroke result
          </span>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
          {/* Previous Stroke Stored State */}
          <div className="p-4 rounded-xl bg-slate-50 border border-slate-200 space-y-2 text-xs">
            <div className="text-[11px] font-bold text-slate-400 uppercase">
              Previous Baseline ({previousDate})
            </div>
            <div className="text-slate-600 space-y-1">
              <div>Lesion detected: <span className="font-bold text-slate-800">No</span></div>
              <div>Lesion volume: <span className="font-bold font-mono text-slate-800">0.00 mL</span></div>
              <div className="text-[11px] text-slate-400 italic pt-1">
                No prior stroke diffusion restriction recorded on baseline scan.
              </div>
            </div>
          </div>

          {/* Current Stroke State */}
          <div className="p-4 rounded-xl bg-amber-50/40 border border-amber-200 space-y-2 text-xs">
            <div className="text-[11px] font-bold text-amber-800 uppercase">
              Current Visit ({currentDate})
            </div>
            <div className="text-slate-800 space-y-1 font-medium">
              <div>Lesion detected: <span className="font-bold text-amber-900">Yes (Acute Ischemia)</span></div>
              <div>Infarct core volume: <span className="font-bold font-mono text-amber-900">17.096 mL (8548 voxels)</span></div>
              <div>Affected anatomy: <span className="font-bold text-amber-900">10 contiguous axial slices (8 components)</span></div>
            </div>
          </div>
        </div>
      </div>

      {/* ============================================================= */}
      {/* 4. HEMORRHAGE — PREVIOUS vs CURRENT */}
      {/* ============================================================= */}
      <div className="med-card p-6 bg-white border-slate-200 shadow-sm space-y-3">
        <div className="flex items-center justify-between border-b border-slate-100 pb-3">
          <div className="flex items-center space-x-2 text-slate-700 font-bold text-xs uppercase tracking-wider">
            <CheckCircle2 className="h-4 w-4 text-emerald-600" />
            <span>HEMORRHAGE — PREVIOUS vs CURRENT HEAD CT</span>
          </div>
          <span className="text-xs font-semibold text-slate-500 bg-slate-100 px-2.5 py-0.5 rounded">
            — No current finding
          </span>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 text-xs text-slate-600">
          <div className="p-3.5 rounded-xl bg-slate-50 border border-slate-200 space-y-1">
            <div className="font-bold text-slate-700 text-[11px] uppercase">Previous Baseline</div>
            <p>No acute intracranial hemorrhage recorded on baseline imaging.</p>
          </div>
          <div className="p-3.5 rounded-xl bg-slate-50 border border-slate-200 space-y-1">
            <div className="font-bold text-slate-700 text-[11px] uppercase">Current Visit</div>
            <p>CT attenuation and parenchyma demonstrate no acute hemorrhage.</p>
          </div>
        </div>
      </div>
    </div>
  );
}

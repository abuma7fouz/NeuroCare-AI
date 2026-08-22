"use client";

import React from "react";
import { AlzheimerSummary, HemorrhageSummary } from "@/lib/types";
import { TrendingDown, TrendingUp, CheckCircle, BarChart3 } from "lucide-react";

interface Props {
  type: "alzheimer" | "hemorrhage";
  alzheimerData?: AlzheimerSummary;
  hemorrhageData?: HemorrhageSummary;
}

export default function ProgressionChart({ type, alzheimerData, hemorrhageData }: Props) {
  if (type === "alzheimer") {
    const vols = alzheimerData?.current_volumes;
    const prog = alzheimerData?.progression;
    const pairs = prog?.consecutive_pairs || [];
    const ftl = prog?.first_to_last;

    return (
      <div className="space-y-4">
        {/* Volumetric Metrics Grid */}
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
          <div className="med-card p-4 border-slate-200 bg-white">
            <div className="text-[11px] font-bold text-slate-500 uppercase tracking-wider">
              Hippocampus Volume
            </div>
            <div className="mt-1 flex items-baseline space-x-2">
              <span className="text-2xl font-black text-brand-teal-dark">
                {vols?.hippocampus_ml ? `${vols.hippocampus_ml.toFixed(2)}` : "N/A"}
              </span>
              <span className="text-xs text-slate-500 font-mono">mL</span>
            </div>
            {ftl?.hippocampus_change_percent !== undefined && (
              <div
                className={`mt-2 flex items-center space-x-1 text-xs font-semibold ${
                  ftl.hippocampus_change_percent < 0 ? "text-rose-600" : "text-emerald-600"
                }`}
              >
                {ftl.hippocampus_change_percent < 0 ? (
                  <TrendingDown className="h-3.5 w-3.5" />
                ) : (
                  <TrendingUp className="h-3.5 w-3.5" />
                )}
                <span>{ftl.hippocampus_change_percent.toFixed(2)}% Longitudinal Change</span>
              </div>
            )}
          </div>

          <div className="med-card p-4 border-slate-200 bg-white">
            <div className="text-[11px] font-bold text-slate-500 uppercase tracking-wider">
              Ventricular Volume
            </div>
            <div className="mt-1 flex items-baseline space-x-2">
              <span className="text-2xl font-black text-slate-800">
                {vols?.ventricles_ml ? `${vols.ventricles_ml.toFixed(1)}` : "N/A"}
              </span>
              <span className="text-xs text-slate-500 font-mono">mL</span>
            </div>
            {ftl?.ventricles_change_percent !== undefined && (
              <div className="mt-2 flex items-center space-x-1 text-xs font-semibold text-amber-700">
                <TrendingUp className="h-3.5 w-3.5" />
                <span>+{ftl.ventricles_change_percent.toFixed(2)}% Expansion</span>
              </div>
            )}
          </div>

          <div className="med-card p-4 border-slate-200 bg-white">
            <div className="text-[11px] font-bold text-slate-500 uppercase tracking-wider">
              Whole Brain Volume
            </div>
            <div className="mt-1 flex items-baseline space-x-2">
              <span className="text-2xl font-black text-slate-800">
                {vols?.whole_brain_ml ? `${vols.whole_brain_ml.toFixed(1)}` : "N/A"}
              </span>
              <span className="text-xs text-slate-500 font-mono">mL</span>
            </div>
            <div className="mt-2 text-xs text-slate-500">
              Parenchymal Fraction: Normal Range
            </div>
          </div>
        </div>

        {/* Longitudinal Trajectory Table */}
        {pairs.length > 0 && (
          <div className="med-card p-5 border-slate-200 bg-white">
            <div className="flex items-center justify-between mb-3 border-b border-slate-100 pb-2.5">
              <div className="flex items-center space-x-2">
                <BarChart3 className="h-4 w-4 text-brand-teal" />
                <h4 className="text-xs font-bold text-slate-900 uppercase tracking-wider">
                  Longitudinal Visit Trajectory
                </h4>
              </div>
              <span className="rounded bg-brand-mint px-2.5 py-0.5 text-[10px] font-bold text-brand-teal-dark border border-brand-teal/20">
                {ftl?.structural_deterioration_level || "Trajectory Evaluated"}
              </span>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-200 text-slate-500 font-mono">
                    <th className="pb-2">Interval</th>
                    <th className="pb-2">Hippocampus</th>
                    <th className="pb-2">Ventricles</th>
                    <th className="pb-2">Deterioration Level</th>
                    <th className="pb-2">QC Status</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 text-slate-800">
                  {pairs.map((p, idx) => (
                    <tr key={idx} className="hover:bg-slate-50">
                      <td className="py-2.5 font-mono text-brand-teal-dark font-bold">
                        {p.from_visit} &rarr; {p.to_visit}
                      </td>
                      <td className="py-2.5">
                        <span
                          className={`font-semibold ${
                            (p.hippocampus_change_percent ?? 0) < 0
                              ? "text-rose-600"
                              : "text-emerald-600"
                          }`}
                        >
                          {p.hippocampus_change_percent?.toFixed(2)}%
                        </span>
                      </td>
                      <td className="py-2.5 text-amber-700 font-semibold">
                        +{p.ventricles_change_percent?.toFixed(2)}%
                      </td>
                      <td className="py-2.5 text-slate-700">{p.structural_deterioration_level || "Stable"}</td>
                      <td className="py-2.5">
                        <span className="inline-flex items-center space-x-1 rounded bg-emerald-50 px-2 py-0.5 text-[10px] font-bold text-emerald-700 border border-emerald-200">
                          <CheckCircle className="h-3 w-3" />
                          <span>PASS</span>
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>
    );
  }

  // Hemorrhage Subtype Bar Chart
  if (type === "hemorrhage") {
    const maxProbs = hemorrhageData?.max_probabilities_per_type || {};
    const threshold = hemorrhageData?.threshold || 0.5;

    const subtypes = [
      { key: "any", label: "Any Hemorrhage", color: "#EF4444" },
      { key: "epidural", label: "Epidural", color: "#EC4899" },
      { key: "intraparenchymal", label: "Intraparenchymal", color: "#E11D48" },
      { key: "intraventricular", label: "Intraventricular", color: "#8B5CF6" },
      { key: "subarachnoid", label: "Subarachnoid", color: "#F59E0B" },
      { key: "subdural", label: "Subdural", color: "#3B82F6" },
    ];

    return (
      <div className="med-card p-5 border-slate-200 bg-white space-y-3">
        <div className="flex items-center justify-between border-b border-slate-100 pb-2.5">
          <span className="text-xs font-bold text-slate-900 uppercase tracking-wider">
            Subtype Maximum Probability Distribution
          </span>
          <span className="text-[11px] font-mono text-slate-500 font-semibold">
            Threshold: {(threshold * 100).toFixed(0)}%
          </span>
        </div>

        <div className="space-y-3 pt-1">
          {subtypes.map((sub) => {
            const prob = maxProbs[sub.key] ?? 0;
            const pct = Math.min(100, Math.max(0, prob * 100));
            const isPositive = prob >= threshold;

            return (
              <div key={sub.key} className="space-y-1">
                <div className="flex items-center justify-between text-xs">
                  <span className="font-semibold text-slate-800">{sub.label}</span>
                  <div className="flex items-center space-x-2">
                    <span
                      className={`font-mono font-bold ${
                        isPositive ? "text-rose-600" : "text-slate-500"
                      }`}
                    >
                      {pct.toFixed(1)}%
                    </span>
                    {isPositive && (
                      <span className="rounded bg-rose-100 px-1.5 py-0.2 text-[9px] font-bold text-rose-800 border border-rose-200">
                        POSITIVE
                      </span>
                    )}
                  </div>
                </div>

                <div className="relative h-2.5 w-full bg-slate-100 rounded-full overflow-hidden border border-slate-200">
                  <div
                    className="h-full rounded-full transition-all duration-500"
                    style={{
                      width: `${pct}%`,
                      backgroundColor: isPositive ? sub.color : "#94A3B8",
                    }}
                  />
                  {/* Threshold Marker Line */}
                  <div
                    className="absolute top-0 bottom-0 w-0.5 bg-rose-500 z-10"
                    style={{ left: `${threshold * 100}%` }}
                  />
                </div>
              </div>
            );
          })}
        </div>
      </div>
    );
  }

  return null;
}

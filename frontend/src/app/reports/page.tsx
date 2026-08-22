"use client";

import React, { useState, useEffect } from "react";
import Link from "next/link";
import { FileText, Printer, Download, Search, ArrowRight, Brain, CheckCircle2 } from "lucide-react";
import { getPatients, getReportHtmlUrl } from "@/lib/api";
import { CohortOverview, PatientSummary } from "@/lib/types";

export default function ReportsDirectoryPage() {
  const [cohort, setCohort] = useState<CohortOverview | null>(null);
  const [searchTerm, setSearchTerm] = useState("");
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    async function loadReports() {
      try {
        setLoading(true);
        const data = await getPatients();
        setCohort(data);
      } catch (err) {
        console.error("Error fetching reports", err);
      } finally {
        setLoading(false);
      }
    }
    loadReports();
  }, []);

  const patients = (cohort?.patients || []).filter((p) =>
    p.name.toLowerCase().includes(searchTerm.toLowerCase()) ||
    p.patient_id.toLowerCase().includes(searchTerm.toLowerCase())
  );

  return (
    <div className="space-y-8 py-6 max-w-5xl mx-auto animate-fadeIn pb-20">
      {/* Header */}
      <div className="space-y-1">
        <h1 className="text-2xl sm:text-3xl font-black text-slate-900 tracking-tight">
          Diagnostic Reports
        </h1>
        <p className="text-sm text-slate-600">
          Printable and exportable AI-assisted medical diagnostic reports for registered patients.
        </p>
      </div>

      {/* Search Input */}
      <div className="med-card p-3 sm:p-4 bg-white border-slate-200 shadow-sm">
        <div className="relative">
          <Search className="absolute left-3.5 top-1/2 -translate-y-1/2 h-4 w-4 text-slate-400" />
          <input
            type="text"
            placeholder="Search reports by patient name or ID..."
            value={searchTerm}
            onChange={(e) => setSearchTerm(e.target.value)}
            className="w-full rounded-xl bg-slate-50 border border-slate-200 pl-10 pr-4 py-2.5 text-xs sm:text-sm text-slate-900 placeholder-slate-400 focus:outline-none focus:border-blue-500 focus:ring-2 focus:ring-blue-100"
          />
        </div>
      </div>

      {/* Reports Table / Card List */}
      {loading ? (
        <div className="flex flex-col items-center justify-center py-16">
          <div className="h-8 w-8 animate-spin rounded-full border-3 border-blue-600 border-t-transparent mb-3" />
          <p className="text-xs font-semibold text-slate-500">Loading diagnostic reports...</p>
        </div>
      ) : patients.length === 0 ? (
        <div className="med-card p-12 text-center bg-white space-y-2">
          <p className="text-sm font-bold text-slate-800">No reports found</p>
          <p className="text-xs text-slate-500">
            Reports will appear here after a patient visit is analyzed.
          </p>
        </div>
      ) : (
        <div className="space-y-3">
          {patients.map((p) => (
            <div
              key={p.patient_id}
              className="med-card p-5 bg-white border-slate-200 hover:border-blue-300 transition flex flex-col sm:flex-row sm:items-center justify-between gap-4 shadow-sm"
            >
              <div className="flex items-start space-x-3.5">
                <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-blue-50 text-blue-600 flex-shrink-0">
                  <FileText className="h-5 w-5" />
                </div>

                <div className="space-y-0.5">
                  <div className="flex items-center space-x-2">
                    <h3 className="text-sm font-bold text-slate-900">
                      {p.name}
                    </h3>
                    <span className="font-mono text-xs text-slate-500 bg-slate-100 px-2 py-0.2 rounded">
                      {p.patient_id}
                    </span>
                  </div>
                  <p className="text-xs text-slate-500">
                    {p.age} yrs &bull; {p.sex} &bull; Condition: <span className="font-semibold text-slate-700">{p.baseline}</span>
                  </p>
                </div>
              </div>

              <div className="flex items-center space-x-2">
                <a
                  href={getReportHtmlUrl(p.patient_id)}
                  target="_blank"
                  rel="noreferrer"
                  className="inline-flex items-center space-x-1.5 rounded-xl bg-blue-600 hover:bg-blue-700 text-white font-bold text-xs px-4 py-2.5 shadow-button transition"
                >
                  <Printer className="h-3.5 w-3.5" />
                  <span>View / Print Report</span>
                </a>

                <Link
                  href={`/patients/${p.patient_id}`}
                  className="inline-flex items-center space-x-1 rounded-xl bg-slate-100 hover:bg-slate-200 text-slate-700 font-bold text-xs px-3.5 py-2.5 transition border border-slate-200"
                >
                  <span>Open Patient</span>
                  <ArrowRight className="h-3 w-3" />
                </Link>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

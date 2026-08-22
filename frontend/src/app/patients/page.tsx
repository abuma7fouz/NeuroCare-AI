"use client";

import React, { useState, useEffect } from "react";
import Link from "next/link";
import { Search, UserCheck, ArrowRight, UserPlus, Brain, ChevronRight } from "lucide-react";
import { getPatients } from "@/lib/api";
import { CohortOverview, PatientSummary } from "@/lib/types";

export default function PatientsPage() {
  const [searchTerm, setSearchTerm] = useState("");
  const [cohort, setCohort] = useState<CohortOverview | null>(null);
  const [loading, setLoading] = useState(true);

  const fetchPatients = async (q?: string) => {
    try {
      setLoading(true);
      const data = await getPatients(q);
      setCohort(data);
    } catch (err) {
      console.error("Error fetching patients", err);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    const delayDebounce = setTimeout(() => {
      fetchPatients(searchTerm);
    }, 150);
    return () => clearTimeout(delayDebounce);
  }, [searchTerm]);

  const patients = cohort?.patients || [];

  return (
    <div className="space-y-8 py-6 max-w-5xl mx-auto animate-fadeIn pb-16">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div className="space-y-1">
          <h1 className="text-2xl sm:text-3xl font-black text-slate-900 tracking-tight">
            Patients
          </h1>
          <p className="text-sm text-slate-600">
            Select a patient to view their history or add a new visit.
          </p>
        </div>

        <Link
          href="/new-patient"
          className="inline-flex items-center space-x-2 rounded-xl bg-slate-100 hover:bg-slate-200 text-slate-700 font-bold text-xs px-4 py-2.5 transition border border-slate-200"
        >
          <UserPlus className="h-4 w-4 text-slate-500" />
          <span>+ Register Patient</span>
        </Link>
      </div>

      {/* Simple Search */}
      <div className="med-card p-3 sm:p-4 bg-white border-slate-200 shadow-sm">
        <div className="relative">
          <Search className="absolute left-3.5 top-1/2 -translate-y-1/2 h-4 w-4 text-slate-400" />
          <input
            type="text"
            placeholder="Search patients by name or ID (e.g. Ahmed, P001)..."
            value={searchTerm}
            onChange={(e) => setSearchTerm(e.target.value)}
            className="w-full rounded-xl bg-slate-50 border border-slate-200 pl-10 pr-4 py-2.5 text-xs sm:text-sm text-slate-900 placeholder-slate-400 focus:outline-none focus:border-blue-500 focus:ring-2 focus:ring-blue-100"
          />
        </div>
      </div>

      {/* Patient Cards Grid */}
      {loading ? (
        <div className="flex flex-col items-center justify-center py-16">
          <div className="h-8 w-8 animate-spin rounded-full border-3 border-blue-600 border-t-transparent mb-3" />
          <p className="text-xs font-semibold text-slate-500">Loading patients...</p>
        </div>
      ) : patients.length === 0 ? (
        <div className="med-card p-12 text-center bg-white space-y-3">
          <p className="text-sm font-bold text-slate-800">No patients found</p>
          <p className="text-xs text-slate-500">
            No matching records for &quot;{searchTerm}&quot;. Try a different search term.
          </p>
        </div>
      ) : (
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          {patients.map((p) => {
            const hasAcute = p.acute_condition && p.acute_condition !== "none";
            return (
              <div
                key={p.patient_id}
                className="med-card p-5 bg-white border-slate-200 hover:border-blue-300 med-card-hover flex flex-col justify-between space-y-4"
              >
                <div className="space-y-2">
                  <div className="flex items-start justify-between">
                    <div>
                      <h3 className="text-base font-bold text-slate-900 hover:text-blue-600 transition">
                        {p.name}
                      </h3>
                      <p className="text-xs text-slate-500 mt-0.5">
                        {p.age} years &bull; {p.sex}
                      </p>
                    </div>
                    <span className="font-mono text-xs font-bold text-slate-500 bg-slate-100 px-2 py-0.5 rounded">
                      {p.patient_id}
                    </span>
                  </div>

                  <div className="pt-1 flex items-center gap-2 flex-wrap text-xs">
                    <span className="font-semibold text-slate-700 bg-slate-100 px-2.5 py-1 rounded-lg">
                      {p.baseline}
                    </span>
                    <span className="font-semibold text-emerald-700 bg-emerald-50 px-2.5 py-1 rounded-lg border border-emerald-200">
                      ✓ Previous visit available
                    </span>
                  </div>
                </div>

                <div className="pt-2 border-t border-slate-100 flex items-center justify-end">
                  <Link
                    href={`/patients/${p.patient_id}`}
                    className="inline-flex items-center space-x-2 rounded-xl bg-blue-600 hover:bg-blue-700 text-white font-bold text-xs px-4 py-2 shadow-button transition"
                  >
                    <span>Open Patient</span>
                    <ArrowRight className="h-3.5 w-3.5" />
                  </Link>
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}

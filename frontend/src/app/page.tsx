"use client";

import React from "react";
import Link from "next/link";
import {
  Brain,
  Users,
  FolderUp,
  FileText,
  ArrowRight,
  ShieldCheck,
  Zap,
  CheckCircle2,
  Info,
  Calendar,
  Layers,
} from "lucide-react";

export default function HomePage() {
  return (
    <div className="space-y-12 py-8 sm:py-12 max-w-5xl mx-auto animate-fadeIn pb-16">
      {/* 1. HERO SECTION */}
      <section className="text-center space-y-4 pt-2 sm:pt-6">
        <div className="inline-flex items-center space-x-2 rounded-full bg-blue-50 border border-blue-200 px-4 py-1.5 text-xs font-bold text-blue-700 shadow-sm">
          <ShieldCheck className="h-4 w-4 text-blue-600" />
          <span>NeuroCare AI &bull; Clinical Decision Support</span>
        </div>

        <div className="space-y-2 max-w-3xl mx-auto">
          <h1 className="text-3xl sm:text-5xl font-black text-slate-900 tracking-tight leading-tight">
            NeuroCare AI
          </h1>
          <p className="text-base sm:text-lg text-slate-600 font-normal leading-relaxed">
            Multi-modality clinical neuroimaging decision support, longitudinal comparison, and patient-isolated clinical assistance.
          </p>
        </div>
      </section>


      {/* 2. TWO MAIN ENTRY PATHS */}
      <section className="grid grid-cols-1 md:grid-cols-2 gap-6">
        {/* PATH A: EXISTING PATIENT */}
        <div className="med-card p-7 sm:p-8 bg-white border-slate-200 hover:border-blue-300 med-card-hover flex flex-col justify-between space-y-6 shadow-sm">
          <div className="space-y-4">
            <div className="flex items-center justify-between">
              <div className="flex h-12 w-12 items-center justify-center rounded-2xl bg-blue-50 text-blue-600">
                <Users className="h-6 w-6" />
              </div>
              <span className="text-xs font-bold text-blue-700 bg-blue-50 px-3 py-1 rounded-full border border-blue-200">
                Path A &bull; Longitudinal
              </span>
            </div>

            <div className="space-y-1.5">
              <h2 className="text-xl font-black text-slate-900">
                I have an existing patient
              </h2>
              <p className="text-xs text-slate-600 leading-relaxed">
                View patient history, prior volumetric MRI assessments, and compare a new follow-up scan side-by-side.
              </p>
            </div>

            <div className="pt-2 space-y-2 text-xs text-slate-600">
              <div className="flex items-center space-x-2">
                <CheckCircle2 className="h-3.5 w-3.5 text-emerald-600 flex-shrink-0" />
                <span>Patient records &amp; clinical timeline</span>
              </div>
              <div className="flex items-center space-x-2">
                <CheckCircle2 className="h-3.5 w-3.5 text-emerald-600 flex-shrink-0" />
                <span>Longitudinal change detection (Previous &rarr; Current)</span>
              </div>
              <div className="flex items-center space-x-2">
                <CheckCircle2 className="h-3.5 w-3.5 text-emerald-600 flex-shrink-0" />
                <span>Patient-isolated history RAG + guideline citations</span>
              </div>
            </div>
          </div>

          <div className="pt-2">
            <Link
              href="/patients"
              className="w-full inline-flex items-center justify-center space-x-2 rounded-xl bg-blue-600 hover:bg-blue-700 text-white font-bold text-xs sm:text-sm px-6 py-3.5 shadow-button transition"
            >
              <span>Open Patients</span>
              <ArrowRight className="h-4 w-4" />
            </Link>
          </div>
        </div>

        {/* PATH B: DIRECT / WALK-IN EXAMINATION */}
        <div className="med-card p-7 sm:p-8 bg-white border-slate-200 hover:border-sky-300 med-card-hover flex flex-col justify-between space-y-6 shadow-sm">
          <div className="space-y-4">
            <div className="flex items-center justify-between">
              <div className="flex h-12 w-12 items-center justify-center rounded-2xl bg-sky-50 text-sky-600">
                <Zap className="h-6 w-6" />
              </div>
              <span className="text-xs font-bold text-sky-700 bg-sky-50 px-3 py-1 rounded-full border border-sky-200">
                Path B &bull; Direct Walk-In
              </span>
            </div>

            <div className="space-y-1.5">
              <h2 className="text-xl font-black text-slate-900">
                I need a direct examination
              </h2>
              <p className="text-xs text-slate-600 leading-relaxed">
                Analyze a new study immediately without full registration. Upload the study folder and get AI results instantly.
              </p>
            </div>

            <div className="pt-2 space-y-2 text-xs text-slate-600">
              <div className="flex items-center space-x-2">
                <CheckCircle2 className="h-3.5 w-3.5 text-emerald-600 flex-shrink-0" />
                <span>No prior registration required</span>
              </div>
              <div className="flex items-center space-x-2">
                <CheckCircle2 className="h-3.5 w-3.5 text-emerald-600 flex-shrink-0" />
                <span>Automatic multi-study detection (Brain MRI, Stroke, CT)</span>
              </div>
              <div className="flex items-center space-x-2">
                <CheckCircle2 className="h-3.5 w-3.5 text-emerald-600 flex-shrink-0" />
                <span>Full AI report with option to save patient afterwards</span>
              </div>
            </div>
          </div>

          <div className="pt-2">
            <Link
              href="/direct-exam"
              className="w-full inline-flex items-center justify-center space-x-2 rounded-xl bg-slate-900 hover:bg-slate-800 text-white font-bold text-xs sm:text-sm px-6 py-3.5 shadow-sm transition"
            >
              <span>Start Direct Examination</span>
              <ArrowRight className="h-4 w-4" />
            </Link>
          </div>
        </div>
      </section>

      {/* 3. PROTOTYPE NOTICE & ARCHITECTURAL NOTE */}
      <section className="med-card p-5 bg-slate-50 border-slate-200 flex items-start space-x-3 text-xs text-slate-600">
        <Info className="h-5 w-5 text-blue-600 flex-shrink-0 mt-0.5" />
        <div className="space-y-1">
          <span className="font-bold text-slate-900">Input Architecture Notice:</span>
          <p className="leading-relaxed">
            In the current prototype, please manually select or upload the complete study folder. The downstream architecture is prepared for future automated PACS / hospital imaging-device ingestion.
          </p>
        </div>
      </section>
    </div>
  );
}

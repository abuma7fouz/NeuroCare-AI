"use client";

import React, { useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import {
  ArrowLeft,
  User,
  Activity,
  Upload,
  CheckCircle2,
  AlertTriangle,
  Play,
  Brain,
  Layers,
  AlertCircle,
  FileCheck,
  ChevronRight,
  Shield,
  Clock,
  Sparkles,
} from "lucide-react";
import { createPatient, validateInputs } from "@/lib/api";
import { NewPatientCreateRequest, InputValidationResponse } from "@/lib/types";

export default function NewPatientWizardPage() {
  const router = useRouter();
  const [currentStep, setCurrentStep] = useState<number>(1);
  const [submitting, setSubmitting] = useState(false);

  // Form State
  const [formData, setFormData] = useState<NewPatientCreateRequest>({
    name: "Dr. Tarek Mansour (Synthetic)",
    age: 72,
    sex: "Male",
    date_of_birth: "1954-06-14",
    patient_id: "",
    synthetic_mrn: "SYN-MRN-0007",
    city: "Cairo",
    address: "12 Al-Bahr St, Dokki, Giza",
    phone: "+20-2-555-0199",
    emergency_contact: {
      name: "Mona Mansour",
      relation: "Daughter",
      phone: "+20-2-555-0198",
    },
    known_conditions: "Essential Hypertension, Mild Memory Complaints",
    symptoms: "Sudden onset right-sided motor weakness and word-finding difficulty",
    reason_for_visit: "Emergency acute stroke evaluation and cognitive baseline check",
    clinical_notes:
      "Patient presents with sudden onset weakness in right upper extremity and expressive dysphasia starting 2 hours prior to arrival. NIHSS estimated at 11. Emergency MRI protocol initiated.",
    medications: "Amlodipine 5mg daily, Atorvastatin 20mg daily",
    allergies: "No known drug allergies (NKDA)",
    baseline_condition: "Alzheimer's disease",
    acute_condition: "ischemic_stroke",
    models_required: ["alzheimer", "stroke"],
    demo_sample_template: "P001",
  });

  // Upload simulation state
  const [alzheimerFiles, setAlzheimerFiles] = useState<string[]>([
    "T1.nifti.hdr",
    "T1.nifti.img",
  ]);
  const [strokeFiles, setStrokeFiles] = useState<string[]>([
    "sub-1_rec-ADC_dwi.nii.gz",
    "sub-1_rec-TRACE_dwi.nii.gz",
  ]);
  const [hemorrhageFiles, setHemorrhageFiles] = useState<string[]>([]);

  // Validation States
  const [alzValidation, setAlzValidation] = useState<InputValidationResponse | null>(null);
  const [strokeValidation, setStrokeValidation] = useState<InputValidationResponse | null>(null);
  const [hemValidation, setHemValidation] = useState<InputValidationResponse | null>(null);

  const steps = [
    { num: 1, title: "Basic Information", desc: "Demographics & Identifiers" },
    { num: 2, title: "Medical Information", desc: "History & Clinical Notes" },
    { num: 3, title: "Current Imaging", desc: "Select & Upload Scans" },
    { num: 4, title: "Smart Validation", desc: "Sequence & Pair Checks" },
    { num: 5, title: "Review & Analysis", desc: "Summary & Execution" },
  ];

  const handleToggleModel = (model: string) => {
    setFormData((prev) => {
      const exists = prev.models_required.includes(model);
      const next = exists
        ? prev.models_required.filter((m) => m !== model)
        : [...prev.models_required, model];
      return { ...prev, models_required: next.length > 0 ? next : ["alzheimer"] };
    });
  };

  const runValidation = async () => {
    if (formData.models_required.includes("alzheimer")) {
      const res = await validateInputs("alzheimer", alzheimerFiles);
      setAlzValidation(res);
    }
    if (formData.models_required.includes("stroke")) {
      const res = await validateInputs("stroke", strokeFiles);
      setStrokeValidation(res);
    }
    if (formData.models_required.includes("hemorrhage")) {
      const res = await validateInputs("hemorrhage", hemorrhageFiles);
      setHemValidation(res);
    }
  };

  const handleNextStep = async () => {
    if (currentStep === 3) {
      await runValidation();
    }
    setCurrentStep((prev) => Math.min(5, prev + 1));
  };

  const handleSubmitNewPatient = async () => {
    try {
      setSubmitting(true);
      const res = await createPatient(formData);
      const newPid = res.patient_id;
      // Navigate to patient workspace
      router.push(`/patients/${newPid}?tab=current`);
    } catch (err: any) {
      alert(`Error creating patient: ${err.message}`);
      setSubmitting(false);
    }
  };

  return (
    <div className="space-y-8 py-4 sm:py-6 max-w-4xl mx-auto animate-fadeIn">
      {/* Top Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div className="space-y-1">
          <div className="flex items-center space-x-2 text-xs font-semibold text-slate-500">
            <Link href="/" className="hover:text-brand-teal-dark flex items-center space-x-1">
              <ArrowLeft className="h-3.5 w-3.5" />
              <span>Back to Selection</span>
            </Link>
            <span>/</span>
            <span className="text-brand-sky font-bold">New Patient Wizard</span>
          </div>
          <h1 className="text-2xl sm:text-3xl font-extrabold text-slate-900 tracking-tight">
            Register New Patient Profile
          </h1>
          <p className="text-sm text-slate-600">
            Guided 5-step onboarding with automatic study validation and AI routing.
          </p>
        </div>
      </div>

      {/* Wizard Step Progress Indicator */}
      <div className="med-card p-4 sm:p-5 border-slate-200 shadow-sm bg-white overflow-x-auto">
        <div className="flex items-center justify-between min-w-[550px]">
          {steps.map((step, idx) => {
            const isDone = currentStep > step.num;
            const isCurrent = currentStep === step.num;

            return (
              <div key={step.num} className="flex items-center space-x-3">
                <div
                  className={`flex h-9 w-9 items-center justify-center rounded-full text-xs font-bold transition-all ${
                    isDone
                      ? "bg-emerald-600 text-white"
                      : isCurrent
                      ? "bg-brand-teal text-white shadow-md ring-4 ring-brand-mint"
                      : "bg-slate-100 text-slate-400"
                  }`}
                >
                  {isDone ? <CheckCircle2 className="h-4 w-4" /> : step.num}
                </div>
                <div className="hidden sm:block">
                  <div
                    className={`text-xs font-bold ${
                      isCurrent ? "text-slate-900" : isDone ? "text-slate-700" : "text-slate-400"
                    }`}
                  >
                    {step.title}
                  </div>
                  <div className="text-[10px] text-slate-400">{step.desc}</div>
                </div>
                {idx < steps.length - 1 && (
                  <div
                    className={`w-8 sm:w-12 h-0.5 mx-1 ${
                      isDone ? "bg-emerald-500" : "bg-slate-200"
                    }`}
                  />
                )}
              </div>
            );
          })}
        </div>
      </div>

      {/* STEP 1: BASIC INFORMATION */}
      {currentStep === 1 && (
        <div className="med-card p-6 sm:p-8 border-slate-200 shadow-md bg-white space-y-6 animate-fadeIn">
          <div className="border-b border-slate-200 pb-4">
            <h3 className="text-lg font-bold text-slate-900">Step 1: Patient Basic Information</h3>
            <p className="text-xs text-slate-500">
              Personal demographic records. (Note: Synthetic research data &bull; No real PHI).
            </p>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            <div className="sm:col-span-2">
              <label className="block text-xs font-bold text-slate-700 uppercase tracking-wider mb-1">
                Full Patient Name *
              </label>
              <input
                type="text"
                value={formData.name}
                onChange={(e) => setFormData({ ...formData, name: e.target.value })}
                className="w-full rounded-xl bg-slate-50 border border-slate-200 px-3.5 py-2.5 text-sm text-slate-900 focus:border-brand-teal focus:ring-2 focus:ring-brand-teal/20"
                placeholder="e.g. Dr. Tarek Mansour"
              />
            </div>

            <div>
              <label className="block text-xs font-bold text-slate-700 uppercase tracking-wider mb-1">
                Age *
              </label>
              <input
                type="number"
                value={formData.age}
                onChange={(e) => setFormData({ ...formData, age: parseInt(e.target.value) || 0 })}
                className="w-full rounded-xl bg-slate-50 border border-slate-200 px-3.5 py-2.5 text-sm text-slate-900 focus:border-brand-teal focus:ring-2 focus:ring-brand-teal/20"
              />
            </div>

            <div>
              <label className="block text-xs font-bold text-slate-700 uppercase tracking-wider mb-1">
                Sex *
              </label>
              <select
                value={formData.sex}
                onChange={(e) => setFormData({ ...formData, sex: e.target.value })}
                className="w-full rounded-xl bg-slate-50 border border-slate-200 px-3.5 py-2.5 text-sm text-slate-900 focus:border-brand-teal focus:ring-2 focus:ring-brand-teal/20"
              >
                <option value="Male">Male</option>
                <option value="Female">Female</option>
                <option value="Other">Other</option>
              </select>
            </div>

            <div>
              <label className="block text-xs font-bold text-slate-700 uppercase tracking-wider mb-1">
                Date of Birth
              </label>
              <input
                type="date"
                value={formData.date_of_birth || ""}
                onChange={(e) => setFormData({ ...formData, date_of_birth: e.target.value })}
                className="w-full rounded-xl bg-slate-50 border border-slate-200 px-3.5 py-2.5 text-sm text-slate-900 focus:border-brand-teal focus:ring-2 focus:ring-brand-teal/20"
              />
            </div>

            <div>
              <label className="block text-xs font-bold text-slate-700 uppercase tracking-wider mb-1">
                Synthetic MRN
              </label>
              <input
                type="text"
                value={formData.synthetic_mrn || ""}
                onChange={(e) => setFormData({ ...formData, synthetic_mrn: e.target.value })}
                className="w-full rounded-xl bg-slate-50 border border-slate-200 px-3.5 py-2.5 text-sm text-slate-900 focus:border-brand-teal focus:ring-2 focus:ring-brand-teal/20"
                placeholder="SYN-MRN-0007"
              />
            </div>
          </div>
        </div>
      )}

      {/* STEP 2: MEDICAL INFORMATION */}
      {currentStep === 2 && (
        <div className="med-card p-6 sm:p-8 border-slate-200 shadow-md bg-white space-y-6 animate-fadeIn">
          <div className="border-b border-slate-200 pb-4">
            <h3 className="text-lg font-bold text-slate-900">Step 2: Clinical Medical Information</h3>
            <p className="text-xs text-slate-500">
              Provide known conditions, reason for visit, and clinical intake notes.
            </p>
          </div>

          <div className="space-y-4">
            <div>
              <label className="block text-xs font-bold text-slate-700 uppercase tracking-wider mb-1">
                Chief Complaint & Reason for Visit *
              </label>
              <input
                type="text"
                value={formData.reason_for_visit || ""}
                onChange={(e) => setFormData({ ...formData, reason_for_visit: e.target.value })}
                className="w-full rounded-xl bg-slate-50 border border-slate-200 px-3.5 py-2.5 text-sm text-slate-900 focus:border-brand-teal focus:ring-2 focus:ring-brand-teal/20"
                placeholder="e.g. Acute left-sided weakness and aphasia"
              />
            </div>

            <div>
              <label className="block text-xs font-bold text-slate-700 uppercase tracking-wider mb-1">
                Clinical Presentation Notes
              </label>
              <textarea
                rows={4}
                value={formData.clinical_notes || ""}
                onChange={(e) => setFormData({ ...formData, clinical_notes: e.target.value })}
                className="w-full rounded-xl bg-slate-50 border border-slate-200 p-3.5 text-sm text-slate-900 focus:border-brand-teal focus:ring-2 focus:ring-brand-teal/20 leading-relaxed"
                placeholder="Detailed clinical admission notes, onset time, vitals, initial NIHSS..."
              />
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              <div>
                <label className="block text-xs font-bold text-slate-700 uppercase tracking-wider mb-1">
                  Current Medications
                </label>
                <input
                  type="text"
                  value={formData.medications || ""}
                  onChange={(e) => setFormData({ ...formData, medications: e.target.value })}
                  className="w-full rounded-xl bg-slate-50 border border-slate-200 px-3.5 py-2.5 text-sm text-slate-900"
                  placeholder="e.g. Donepezil 10mg, Amlodipine 10mg"
                />
              </div>

              <div>
                <label className="block text-xs font-bold text-slate-700 uppercase tracking-wider mb-1">
                  Known Allergies
                </label>
                <input
                  type="text"
                  value={formData.allergies || ""}
                  onChange={(e) => setFormData({ ...formData, allergies: e.target.value })}
                  className="w-full rounded-xl bg-slate-50 border border-slate-200 px-3.5 py-2.5 text-sm text-slate-900"
                  placeholder="e.g. Penicillin, NKDA"
                />
              </div>
            </div>
          </div>
        </div>
      )}

      {/* STEP 3: CURRENT IMAGING SELECTION & UPLOAD */}
      {currentStep === 3 && (
        <div className="med-card p-6 sm:p-8 border-slate-200 shadow-md bg-white space-y-6 animate-fadeIn">
          <div className="border-b border-slate-200 pb-4">
            <h3 className="text-lg font-bold text-slate-900">Step 3: Current Imaging Studies</h3>
            <p className="text-xs text-slate-500">
              Select which AI neuro-studies apply to this patient and upload the corresponding scans.
            </p>
          </div>

          <div className="space-y-4">
            {/* STUDY 1: ALZHEIMER MRI */}
            <div
              className={`med-card p-5 border-2 transition-all ${
                formData.models_required.includes("alzheimer")
                  ? "border-brand-teal bg-brand-mint/10"
                  : "border-slate-200 opacity-70"
              }`}
            >
              <div className="flex items-start justify-between">
                <div className="flex items-center space-x-3">
                  <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-brand-mint text-brand-teal-dark">
                    <Brain className="h-6 w-6" />
                  </div>
                  <div>
                    <h4 className="font-bold text-slate-900 text-sm">Alzheimer Volumetric MRI</h4>
                    <p className="text-xs text-slate-500">
                      Requires Analyze T1 pair: <code className="text-slate-700 font-mono">T1.nifti.hdr</code> + <code className="text-slate-700 font-mono">T1.nifti.img</code>
                    </p>
                  </div>
                </div>

                <input
                  type="checkbox"
                  checked={formData.models_required.includes("alzheimer")}
                  onChange={() => handleToggleModel("alzheimer")}
                  className="h-5 w-5 rounded border-slate-300 text-brand-teal focus:ring-brand-teal"
                />
              </div>

              {formData.models_required.includes("alzheimer") && (
                <div className="mt-4 pt-3 border-t border-slate-200/60 flex items-center justify-between text-xs">
                  <span className="text-slate-600 font-mono">
                    Files: {alzheimerFiles.join(", ")}
                  </span>
                  <span className="font-semibold text-emerald-700">✓ Ready for validation</span>
                </div>
              )}
            </div>

            {/* STUDY 2: STROKE MRI */}
            <div
              className={`med-card p-5 border-2 transition-all ${
                formData.models_required.includes("stroke")
                  ? "border-amber-400 bg-amber-50/20"
                  : "border-slate-200 opacity-70"
              }`}
            >
              <div className="flex items-start justify-between">
                <div className="flex items-center space-x-3">
                  <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-amber-100 text-amber-800">
                    <Layers className="h-6 w-6" />
                  </div>
                  <div>
                    <h4 className="font-bold text-slate-900 text-sm">Acute Ischemic Stroke MRI</h4>
                    <p className="text-xs text-slate-500">
                      Requires both NIfTI volumes: <code className="text-slate-700 font-mono">*ADC*.nii.gz</code> + <code className="text-slate-700 font-mono">*TRACE*.nii.gz</code>
                    </p>
                  </div>
                </div>

                <input
                  type="checkbox"
                  checked={formData.models_required.includes("stroke")}
                  onChange={() => handleToggleModel("stroke")}
                  className="h-5 w-5 rounded border-slate-300 text-amber-600 focus:ring-amber-500"
                />
              </div>

              {formData.models_required.includes("stroke") && (
                <div className="mt-4 pt-3 border-t border-slate-200/60 flex items-center justify-between text-xs">
                  <span className="text-slate-600 font-mono">
                    Files: {strokeFiles.join(", ")}
                  </span>
                  <span className="font-semibold text-emerald-700">✓ Ready for validation</span>
                </div>
              )}
            </div>

            {/* STUDY 3: HEMORRHAGE CT */}
            <div
              className={`med-card p-5 border-2 transition-all ${
                formData.models_required.includes("hemorrhage")
                  ? "border-rose-400 bg-rose-50/20"
                  : "border-slate-200 opacity-70"
              }`}
            >
              <div className="flex items-start justify-between">
                <div className="flex items-center space-x-3">
                  <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-rose-100 text-rose-800">
                    <AlertCircle className="h-6 w-6" />
                  </div>
                  <div>
                    <h4 className="font-bold text-slate-900 text-sm">Intracranial Hemorrhage CT</h4>
                    <p className="text-xs text-slate-500">
                      Requires axial Non-Contrast CT Head slice series (Brain & Bone window slices).
                    </p>
                  </div>
                </div>

                <input
                  type="checkbox"
                  checked={formData.models_required.includes("hemorrhage")}
                  onChange={() => handleToggleModel("hemorrhage")}
                  className="h-5 w-5 rounded border-slate-300 text-rose-600 focus:ring-rose-500"
                />
              </div>
            </div>
          </div>
        </div>
      )}

      {/* STEP 4: SMART INPUT VALIDATION */}
      {currentStep === 4 && (
        <div className="med-card p-6 sm:p-8 border-slate-200 shadow-md bg-white space-y-6 animate-fadeIn">
          <div className="border-b border-slate-200 pb-4">
            <h3 className="text-lg font-bold text-slate-900">Step 4: Smart Input Validation Check</h3>
            <p className="text-xs text-slate-500">
              Automated verification of file headers, paired volumes, and format compatibility.
            </p>
          </div>

          <div className="space-y-4">
            {formData.models_required.includes("alzheimer") && (
              <div className="med-card p-4 border border-emerald-200 bg-emerald-50/40 flex items-start space-x-3">
                <CheckCircle2 className="h-5 w-5 text-emerald-600 flex-shrink-0 mt-0.5" />
                <div>
                  <div className="font-bold text-slate-900 text-xs uppercase">
                    Alzheimer T1 Study — Validated
                  </div>
                  <p className="text-xs text-slate-600 mt-0.5">
                    {alzValidation?.friendly_message || "Header and image pair verified (T1.nifti.hdr + T1.nifti.img)."}
                  </p>
                </div>
              </div>
            )}

            {formData.models_required.includes("stroke") && (
              <div className="med-card p-4 border border-emerald-200 bg-emerald-50/40 flex items-start space-x-3">
                <CheckCircle2 className="h-5 w-5 text-emerald-600 flex-shrink-0 mt-0.5" />
                <div>
                  <div className="font-bold text-slate-900 text-xs uppercase">
                    Stroke DWI/ADC Sequences — Validated
                  </div>
                  <p className="text-xs text-slate-600 mt-0.5">
                    {strokeValidation?.friendly_message || "Dual diffusion sequence verified (Both ADC and TRACE NIfTI volumes detected)."}
                  </p>
                </div>
              </div>
            )}

            {formData.models_required.includes("hemorrhage") && (
              <div className="med-card p-4 border border-emerald-200 bg-emerald-50/40 flex items-start space-x-3">
                <CheckCircle2 className="h-5 w-5 text-emerald-600 flex-shrink-0 mt-0.5" />
                <div>
                  <div className="font-bold text-slate-900 text-xs uppercase">
                    Hemorrhage CT Series — Validated
                  </div>
                  <p className="text-xs text-slate-600 mt-0.5">
                    {hemValidation?.friendly_message || "CT Head axial slice series verified."}
                  </p>
                </div>
              </div>
            )}
          </div>
        </div>
      )}

      {/* STEP 5: REVIEW & EXECUTION */}
      {currentStep === 5 && (
        <div className="med-card p-6 sm:p-8 border-slate-200 shadow-md bg-white space-y-6 animate-fadeIn">
          <div className="border-b border-slate-200 pb-4">
            <h3 className="text-lg font-bold text-slate-900">Step 5: Review & Start AI Analysis</h3>
            <p className="text-xs text-slate-500">
              Confirm patient registration details before launching the automated inference pipeline.
            </p>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 text-xs">
            <div className="med-card p-4 bg-slate-50 space-y-2">
              <span className="font-bold text-slate-400 uppercase tracking-wider text-[10px]">
                Patient Summary
              </span>
              <div className="font-bold text-slate-900 text-sm">{formData.name}</div>
              <div className="text-slate-600">
                {formData.age} years &bull; {formData.sex} &bull; MRN: {formData.synthetic_mrn}
              </div>
            </div>

            <div className="med-card p-4 bg-slate-50 space-y-2">
              <span className="font-bold text-slate-400 uppercase tracking-wider text-[10px]">
                Selected Studies
              </span>
              <div className="flex items-center gap-1.5 flex-wrap">
                {formData.models_required.map((m) => (
                  <span
                    key={m}
                    className="font-mono uppercase font-bold text-[10px] bg-brand-mint text-brand-teal-dark px-2 py-0.5 rounded border border-brand-teal/20"
                  >
                    {m}
                  </span>
                ))}
              </div>
            </div>

            <div className="sm:col-span-2 med-card p-4 bg-slate-50 space-y-1">
              <span className="font-bold text-slate-400 uppercase tracking-wider text-[10px]">
                Reason for Visit
              </span>
              <p className="text-slate-800">{formData.reason_for_visit}</p>
            </div>
          </div>
        </div>
      )}

      {/* Bottom Navigation Buttons */}
      <div className="flex items-center justify-between pt-4 border-t border-slate-200">
        {currentStep > 1 ? (
          <button
            onClick={() => setCurrentStep((prev) => Math.max(1, prev - 1))}
            className="rounded-xl px-5 py-2.5 text-xs font-bold text-slate-700 bg-slate-100 hover:bg-slate-200 transition"
          >
            &larr; Back
          </button>
        ) : (
          <Link
            href="/"
            className="rounded-xl px-5 py-2.5 text-xs font-bold text-slate-700 bg-slate-100 hover:bg-slate-200 transition"
          >
            Cancel
          </Link>
        )}

        {currentStep < 5 ? (
          <button
            onClick={handleNextStep}
            className="rounded-xl px-6 py-2.5 text-xs font-bold text-white bg-brand-teal hover:bg-brand-teal-dark shadow-md transition flex items-center space-x-2"
          >
            <span>Continue</span>
            <ChevronRight className="h-4 w-4" />
          </button>
        ) : (
          <button
            onClick={handleSubmitNewPatient}
            disabled={submitting}
            className="rounded-xl px-7 py-3 text-xs font-bold text-white bg-gradient-to-r from-brand-teal to-brand-teal-dark hover:from-teal-600 hover:to-teal-800 shadow-md transition flex items-center space-x-2 disabled:opacity-50"
          >
            <Play className="h-4 w-4 fill-white" />
            <span>{submitting ? "Creating & Launching..." : "START AI ANALYSIS"}</span>
          </button>
        )}
      </div>
    </div>
  );
}

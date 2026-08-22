"use client";

import React, { useState, useEffect, useCallback } from "react";
import {
  ChevronLeft,
  ChevronRight,
  ZoomIn,
  ZoomOut,
  RotateCcw,
  Layers,
  Eye,
  Activity,
  Maximize2,
  AlertCircle,
  Sliders,
} from "lucide-react";
import {
  getAlzheimerSliceUrl,
  getStrokeSliceUrl,
  getHemorrhageSliceUrl,
  getImagingMetadata,
} from "@/lib/api";
import { ImagingMetadata } from "@/lib/types";

interface Props {
  patientId: string;
  modality: "alzheimer" | "stroke" | "hemorrhage";
  title?: string;
  defaultSlice?: number;
  highlightSlices?: number[];
  initialOverlay?: string;
}

export default function MedicalImageViewer({
  patientId,
  modality,
  title,
  defaultSlice,
  highlightSlices = [],
  initialOverlay,
}: Props) {
  const [metadata, setMetadata] = useState<ImagingMetadata | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  // Viewer State
  const [currentSlice, setCurrentSlice] = useState<number>(defaultSlice ?? 0);
  const [zoom, setZoom] = useState<number>(1);
  
  // Modality specific toggles
  const [strokeModality, setStrokeModality] = useState<"trace" | "adc">("trace");
  const [strokeOverlay, setStrokeOverlay] = useState<"prediction" | "ground_truth" | "all" | "none">(
    (initialOverlay as any) || "prediction"
  );
  const [ctWindow, setCtWindow] = useState<"brain" | "bone">("brain");
  const [ctOverlay, setCtOverlay] = useState<boolean>(true);

  // Load Metadata
  useEffect(() => {
    async function fetchMeta() {
      try {
        setLoading(true);
        const data = await getImagingMetadata(patientId, modality);
        setMetadata(data);
        if (defaultSlice !== undefined) {
          setCurrentSlice(defaultSlice);
        } else if (data.default_slice !== undefined) {
          setCurrentSlice(data.default_slice);
        } else {
          setCurrentSlice(Math.floor(data.total_slices / 2));
        }
        setError(null);
      } catch (err: any) {
        setError(err.message || "Failed to load imaging metadata");
      } finally {
        setLoading(false);
      }
    }
    fetchMeta();
  }, [patientId, modality, defaultSlice]);

  const totalSlices = metadata?.total_slices || 1;

  // Slice navigation handlers
  const handlePrev = useCallback(() => {
    setCurrentSlice((prev) => Math.max(0, prev - 1));
  }, []);

  const handleNext = useCallback(() => {
    setCurrentSlice((prev) => Math.min(totalSlices - 1, prev + 1));
  }, [totalSlices]);

  // Keyboard navigation
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === "ArrowLeft") handlePrev();
      if (e.key === "ArrowRight") handleNext();
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [handlePrev, handleNext]);

  // Compute Image URL
  const getImageUrl = () => {
    if (modality === "alzheimer") {
      return getAlzheimerSliceUrl(patientId, currentSlice);
    } else if (modality === "stroke") {
      return getStrokeSliceUrl(patientId, currentSlice, strokeModality, strokeOverlay);
    } else {
      return getHemorrhageSliceUrl(patientId, currentSlice, ctWindow, ctOverlay);
    }
  };

  if (loading) {
    return (
      <div className="med-card p-8 flex flex-col items-center justify-center min-h-[380px] bg-white">
        <div className="h-8 w-8 animate-spin rounded-full border-2 border-brand-teal border-t-transparent mb-3" />
        <p className="text-sm font-medium text-slate-500">Loading {modality.toUpperCase()} imaging volume...</p>
      </div>
    );
  }

  if (error || !metadata || !metadata.available) {
    return (
      <div className="med-card p-8 flex flex-col items-center justify-center min-h-[300px] bg-white text-center">
        <AlertCircle className="h-10 w-10 text-slate-400 mb-2" />
        <p className="text-sm font-bold text-slate-800">Imaging Not Indicated or Available</p>
        <p className="text-xs text-slate-500 mt-1 max-w-sm">
          {error || `No ${modality} scans were configured in this patient's execution plan.`}
        </p>
      </div>
    );
  }

  const isAffectedSlice =
    metadata.affected_slices?.includes(currentSlice) ||
    metadata.suspicious_slices?.includes(currentSlice);

  return (
    <div className="med-card overflow-hidden shadow-md border-slate-200 bg-white flex flex-col">
      {/* Header Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 bg-slate-50 px-4 py-3">
        <div className="flex items-center space-x-2.5">
          <div
            className={`h-2.5 w-2.5 rounded-full ${
              modality === "stroke"
                ? "bg-amber-500"
                : modality === "hemorrhage"
                ? "bg-rose-500"
                : "bg-brand-teal"
            }`}
          />
          <span className="font-bold text-sm text-slate-900">
            {title || `${modality.toUpperCase()} Multi-Slice Viewer`}
          </span>
          <span className="rounded bg-slate-200/80 px-2 py-0.5 text-[11px] font-mono font-bold text-slate-700">
            Slice {currentSlice + 1} / {totalSlices}
          </span>
          {isAffectedSlice && (
            <span className="flex items-center space-x-1 rounded bg-rose-100 px-2 py-0.5 text-[10px] font-bold text-rose-800 border border-rose-200 animate-pulse">
              <span>●</span>
              <span>LESION DETECTED</span>
            </span>
          )}
        </div>

        {/* Modality Specific Controls */}
        <div className="flex items-center space-x-2">
          {modality === "stroke" && (
            <>
              {/* ADC vs TRACE */}
              <div className="flex rounded-lg bg-white p-0.5 border border-slate-200 text-xs shadow-sm">
                <button
                  onClick={() => setStrokeModality("trace")}
                  className={`rounded-md px-2.5 py-1 font-bold transition ${
                    strokeModality === "trace" ? "bg-amber-100 text-amber-900" : "text-slate-500 hover:text-slate-800"
                  }`}
                >
                  TRACE (DWI)
                </button>
                <button
                  onClick={() => setStrokeModality("adc")}
                  className={`rounded-md px-2.5 py-1 font-bold transition ${
                    strokeModality === "adc" ? "bg-amber-100 text-amber-900" : "text-slate-500 hover:text-slate-800"
                  }`}
                >
                  ADC Map
                </button>
              </div>

              {/* Overlay Toggle */}
              <div className="flex rounded-lg bg-white p-0.5 border border-slate-200 text-xs shadow-sm">
                <button
                  onClick={() => setStrokeOverlay("prediction")}
                  className={`rounded-md px-2 py-1 font-bold transition ${
                    strokeOverlay === "prediction" ? "bg-rose-100 text-rose-800" : "text-slate-500"
                  }`}
                  title="Red Overlay"
                >
                  Pred [Red]
                </button>
                {metadata.has_ground_truth && (
                  <button
                    onClick={() => setStrokeOverlay("ground_truth")}
                    className={`rounded-md px-2 py-1 font-bold transition ${
                      strokeOverlay === "ground_truth" ? "bg-emerald-100 text-emerald-800" : "text-slate-500"
                    }`}
                    title="Green Overlay"
                  >
                    GT [Green]
                  </button>
                )}
                <button
                  onClick={() => setStrokeOverlay("none")}
                  className={`rounded-md px-2 py-1 font-medium transition ${
                    strokeOverlay === "none" ? "bg-slate-200 text-slate-800" : "text-slate-400"
                  }`}
                >
                  Raw
                </button>
              </div>
            </>
          )}

          {modality === "hemorrhage" && (
            <>
              {/* Brain vs Bone Window */}
              <div className="flex rounded-lg bg-white p-0.5 border border-slate-200 text-xs shadow-sm">
                <button
                  onClick={() => setCtWindow("brain")}
                  className={`rounded-md px-2.5 py-1 font-bold transition ${
                    ctWindow === "brain" ? "bg-rose-100 text-rose-800" : "text-slate-500 hover:text-slate-800"
                  }`}
                >
                  Brain Window
                </button>
                <button
                  onClick={() => setCtWindow("bone")}
                  className={`rounded-md px-2.5 py-1 font-bold transition ${
                    ctWindow === "bone" ? "bg-rose-100 text-rose-800" : "text-slate-500 hover:text-slate-800"
                  }`}
                >
                  Bone Window
                </button>
              </div>

              {/* Mask Overlay */}
              <button
                onClick={() => setCtOverlay(!ctOverlay)}
                className={`rounded-lg px-2.5 py-1 text-xs font-bold border transition ${
                  ctOverlay
                    ? "bg-rose-100 text-rose-800 border-rose-300"
                    : "bg-white text-slate-500 border-slate-200"
                }`}
              >
                {ctOverlay ? "Mask Active" : "Mask Hidden"}
              </button>
            </>
          )}

          {/* Zoom / Reset */}
          <div className="flex items-center space-x-1 border-l border-slate-200 pl-2">
            <button
              onClick={() => setZoom((z) => Math.min(2.5, z + 0.25))}
              className="rounded p-1.5 text-slate-500 hover:bg-slate-200 hover:text-slate-800"
              title="Zoom In"
            >
              <ZoomIn className="h-3.5 w-3.5" />
            </button>
            <button
              onClick={() => setZoom((z) => Math.max(0.75, z - 0.25))}
              className="rounded p-1.5 text-slate-500 hover:bg-slate-200 hover:text-slate-800"
              title="Zoom Out"
            >
              <ZoomOut className="h-3.5 w-3.5" />
            </button>
            <button
              onClick={() => setZoom(1)}
              className="rounded p-1.5 text-slate-500 hover:bg-slate-200 hover:text-slate-800"
              title="Reset Zoom"
            >
              <RotateCcw className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>
      </div>

      {/* Main Canvas / Image Area (Radiological Viewport) */}
      <div className="relative flex-1 min-h-[400px] max-h-[520px] bg-black flex items-center justify-center overflow-hidden p-2 select-none">
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img
          key={`${patientId}-${modality}-${currentSlice}-${strokeModality}-${strokeOverlay}-${ctWindow}-${ctOverlay}`}
          src={getImageUrl()}
          alt={`${modality} Slice ${currentSlice}`}
          style={{ transform: `scale(${zoom})` }}
          className="max-h-[480px] max-w-full object-contain transition-transform duration-150 rounded"
        />

        {/* Radiological Orientation Markers */}
        <div className="absolute top-3 left-4 text-[10px] font-mono text-slate-400 pointer-events-none font-bold">
          A (Anterior)
        </div>
        <div className="absolute bottom-3 left-4 text-[10px] font-mono text-slate-400 pointer-events-none font-bold">
          P (Posterior)
        </div>
        <div className="absolute top-1/2 left-3 -translate-y-1/2 text-[10px] font-mono text-slate-400 pointer-events-none font-bold">
          R
        </div>
        <div className="absolute top-1/2 right-3 -translate-y-1/2 text-[10px] font-mono text-slate-400 pointer-events-none font-bold">
          L
        </div>

        {/* Quick Nav Floating Buttons */}
        <button
          onClick={handlePrev}
          disabled={currentSlice === 0}
          className="absolute left-3 top-1/2 -translate-y-1/2 rounded-full bg-black/60 p-2 text-white backdrop-blur border border-slate-600 disabled:opacity-30 hover:bg-brand-teal transition"
        >
          <ChevronLeft className="h-5 w-5" />
        </button>
        <button
          onClick={handleNext}
          disabled={currentSlice === totalSlices - 1}
          className="absolute right-3 top-1/2 -translate-y-1/2 rounded-full bg-black/60 p-2 text-white backdrop-blur border border-slate-600 disabled:opacity-30 hover:bg-brand-teal transition"
        >
          <ChevronRight className="h-5 w-5" />
        </button>
      </div>

      {/* Bottom Slider & Affected Slices Bar */}
      <div className="border-t border-slate-200 bg-slate-50 px-4 py-3 space-y-2">
        <div className="flex items-center space-x-3">
          <span className="text-xs font-mono font-bold text-slate-500">1</span>
          <input
            type="range"
            min={0}
            max={totalSlices - 1}
            value={currentSlice}
            onChange={(e) => setCurrentSlice(parseInt(e.target.value))}
            className="w-full h-2 bg-slate-200 rounded-lg appearance-none cursor-pointer accent-brand-teal"
          />
          <span className="text-xs font-mono font-bold text-slate-500">{totalSlices}</span>
        </div>

        {/* Affected Slices Quick Jump Links */}
        {(metadata.affected_slices?.length || metadata.suspicious_slices?.length) ? (
          <div className="flex items-center space-x-2 pt-1 overflow-x-auto">
            <span className="text-[11px] font-bold text-slate-600 flex-shrink-0">
              Positive Slices:
            </span>
            <div className="flex items-center space-x-1.5 flex-wrap gap-y-1">
              {(metadata.affected_slices || metadata.suspicious_slices || []).map((sIdx) => (
                <button
                  key={sIdx}
                  onClick={() => setCurrentSlice(sIdx)}
                  className={`rounded px-2 py-0.5 text-[10px] font-mono font-bold transition ${
                    currentSlice === sIdx
                      ? "bg-rose-600 text-white"
                      : "bg-rose-50 text-rose-800 hover:bg-rose-100 border border-rose-200"
                  }`}
                >
                  #{sIdx + 1}
                </button>
              ))}
            </div>
          </div>
        ) : null}
      </div>
    </div>
  );
}

import type { Metadata } from "next";
import "./globals.css";
import Navbar from "@/components/Navbar";

export const metadata: Metadata = {
  title: "NeuroCare AI — AI Clinical Decision Support",
  description: "NeuroCare AI — Advanced Multi-Modality Clinical Neuroimaging Platform (Alzheimer Volumetric MRI, Stroke Diffusion MRI, Head CT Hemorrhage)",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en" className="dark">
      <body className="min-h-screen bg-background text-slate-100 flex flex-col antialiased bg-grid-pattern selection:bg-cyan-500/30 selection:text-cyan-200">
        <Navbar />
        <main className="flex-1 w-full max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-6">
          {children}
        </main>
        <footer className="border-t border-slate-800/80 bg-surface-300/40 py-6 text-center text-xs text-slate-500">
          <div className="max-w-7xl mx-auto px-4 flex flex-col sm:flex-row items-center justify-between gap-2">
            <span>NeuroCare AI &bull; Production Automation Pipeline v1.0</span>
            <span>Zero Model Modification Guarantee &bull; Subprocess Process Isolation Active</span>
          </div>
        </footer>
      </body>
    </html>
  );
}


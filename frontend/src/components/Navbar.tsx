"use client";

import React from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { Brain, Users, FileText, Home, CheckCircle2 } from "lucide-react";

export default function Navbar() {
  const pathname = usePathname();

  const navItems = [
    { label: "Home", href: "/", icon: Home, match: (p: string) => p === "/" },
    { label: "Patients", href: "/patients", icon: Users, match: (p: string) => p.startsWith("/patients") || p.startsWith("/existing") || p.startsWith("/new-patient") },
    { label: "Reports", href: "/reports", icon: FileText, match: (p: string) => p.startsWith("/reports") },
  ];

  return (
    <header className="sticky top-0 z-40 w-full border-b border-slate-200 bg-white/95 backdrop-blur-md">
      <div className="max-w-6xl mx-auto px-4 sm:px-6 h-16 flex items-center justify-between">
        {/* Brand Logo & Name */}
        <Link href="/" className="flex items-center space-x-3 group">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-blue-600 text-white shadow-button group-hover:bg-blue-700 transition">
            <Brain className="h-5 w-5" />
          </div>
          <div>
            <div className="font-extrabold text-slate-900 text-base tracking-tight leading-none">
              NeuroCare <span className="text-blue-600 font-semibold">AI</span>
            </div>
            <div className="text-[11px] text-slate-400 font-medium leading-tight">
              Clinical Neuroimaging Decision Support
            </div>
          </div>

        </Link>

        {/* Primary Minimal Navigation */}
        <nav className="flex items-center space-x-1 sm:space-x-2">
          {navItems.map((item) => {
            const Icon = item.icon;
            const active = item.match(pathname);
            return (
              <Link
                key={item.label}
                href={item.href}
                className={`flex items-center space-x-2 px-3.5 py-2 rounded-xl text-xs font-semibold transition ${
                  active
                    ? "bg-blue-50 text-blue-700 border border-blue-200 shadow-sm"
                    : "text-slate-600 hover:text-slate-900 hover:bg-slate-100"
                }`}
              >
                <Icon className={`h-4 w-4 ${active ? "text-blue-600" : "text-slate-400"}`} />
                <span>{item.label}</span>
              </Link>
            );
          })}
        </nav>

        {/* System Status Badge */}
        <div className="hidden sm:flex items-center space-x-2 text-xs font-semibold text-slate-600 bg-slate-50 border border-slate-200 px-3 py-1.5 rounded-full">
          <span className="h-2 w-2 rounded-full bg-emerald-500 animate-pulse" />
          <span>System Online</span>
        </div>
      </div>
    </header>
  );
}

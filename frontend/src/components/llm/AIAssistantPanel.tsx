"use client";

import React, { useState, useEffect, useRef } from "react";
import {
  Sparkles,
  Send,
  Bot,
  User,
  ShieldAlert,
  RefreshCw,
  MessageSquare,
  HelpCircle,
} from "lucide-react";
import { chatWithAssistant } from "@/lib/api";
import { ChatMessage } from "@/lib/types";

interface Props {
  patientId: string;
  patientName: string;
  initialSummary?: string;
}

export default function AIAssistantPanel({ patientId, patientName, initialSummary }: Props) {
  const [messages, setMessages] = useState<ChatMessage[]>([
    {
      role: "assistant",
      content: initialSummary
        ? `**Welcome to the Clinical AI Assistant for ${patientName} (${patientId}).**\n\n${initialSummary}`
        : `**Clinical AI Assistant initialized for ${patientName} (${patientId}).**\n\nI have loaded the validated multimodal inference results (Alzheimer, Stroke, Hemorrhage) and historical patient records. Ask me any question regarding lesion volumetrics, slice locations, or longitudinal changes.`,
      timestamp: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
    },
  ]);

  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const scrollRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (scrollRef.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
    }
  }, [messages, loading]);

  const handleSend = async (textToSend?: string) => {
    const query = textToSend || input.trim();
    if (!query || loading) return;

    const userMsg: ChatMessage = {
      role: "user",
      content: query,
      timestamp: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
    };

    const nextMessages = [...messages, userMsg];
    setMessages(nextMessages);
    setInput("");
    setLoading(true);

    try {
      const res = await chatWithAssistant(patientId, nextMessages);
      setMessages([
        ...nextMessages,
        {
          role: "assistant",
          content: res.reply,
          timestamp: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
        },
      ]);
    } catch (err: any) {
      setMessages([
        ...nextMessages,
        {
          role: "assistant",
          content: `⚠️ Error generating clinical response: ${err.message}`,
          timestamp: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
        },
      ]);
    } finally {
      setLoading(false);
    }
  };

  const suggestedPrompts = [
    "Summarize this patient's current analysis",
    "Explain the stroke findings",
    "Explain Alzheimer measurements",
    "Explain hemorrhage detection",
    "Compare with previous visits",
  ];

  return (
    <div className="med-card border-slate-200 shadow-md bg-white flex flex-col h-[650px] overflow-hidden">
      {/* Header */}
      <div className="border-b border-slate-200 bg-slate-50/80 px-6 py-4 flex items-center justify-between">
        <div className="flex items-center space-x-3">
          <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-brand-mint text-brand-teal-dark shadow-sm">
            <Sparkles className="h-5 w-5 text-brand-teal-dark" />
          </div>
          <div>
            <h3 className="font-bold text-slate-900 text-sm">
              Clinical AI Decision Support Assistant
            </h3>
            <p className="text-xs text-slate-500">
              Grounded exclusively in validated model results for {patientName} ({patientId})
            </p>
          </div>
        </div>

        {/* Safety Pill */}
        <div className="flex items-center space-x-1 rounded-full bg-amber-50 text-amber-800 border border-amber-200 px-3 py-1 text-[11px] font-semibold">
          <ShieldAlert className="h-3.5 w-3.5 text-amber-600" />
          <span>Decision Support Only</span>
        </div>
      </div>

      {/* Message Stream */}
      <div ref={scrollRef} className="flex-1 p-6 overflow-y-auto space-y-4 bg-slate-50/40">
        {messages.map((msg, idx) => {
          const isUser = msg.role === "user";
          return (
            <div
              key={idx}
              className={`flex items-start space-x-3 ${isUser ? "flex-row-reverse space-x-reverse" : ""}`}
            >
              <div
                className={`flex h-8 w-8 items-center justify-center rounded-full text-xs font-bold flex-shrink-0 ${
                  isUser
                    ? "bg-brand-sky text-white shadow-sm"
                    : "bg-brand-teal text-white shadow-sm"
                }`}
              >
                {isUser ? <User className="h-4 w-4" /> : <Bot className="h-4 w-4" />}
              </div>

              <div
                className={`max-w-2xl rounded-2xl p-4 text-xs leading-relaxed shadow-sm ${
                  isUser
                    ? "bg-brand-sky-soft text-slate-900 border border-sky-200 rounded-tr-none"
                    : "bg-white text-slate-800 border border-slate-200 rounded-tl-none"
                }`}
              >
                <div className="whitespace-pre-wrap">{msg.content}</div>
                {msg.timestamp && (
                  <div className="mt-2 text-[10px] text-slate-400 text-right">
                    {msg.timestamp}
                  </div>
                )}
              </div>
            </div>
          );
        })}

        {loading && (
          <div className="flex items-start space-x-3">
            <div className="flex h-8 w-8 items-center justify-center rounded-full bg-brand-teal text-white shadow-sm">
              <Bot className="h-4 w-4" />
            </div>
            <div className="bg-white border border-slate-200 rounded-2xl rounded-tl-none p-3 shadow-sm flex items-center space-x-2 text-xs text-slate-500">
              <RefreshCw className="h-3.5 w-3.5 animate-spin text-brand-teal" />
              <span>Analyzing multimodal findings...</span>
            </div>
          </div>
        )}
      </div>

      {/* Suggested Quick Prompts */}
      <div className="px-6 py-2.5 bg-slate-50 border-t border-slate-200 flex items-center gap-2 overflow-x-auto">
        <span className="text-[11px] font-bold text-slate-400 flex items-center space-x-1 flex-shrink-0">
          <HelpCircle className="h-3 w-3" />
          <span>Suggestions:</span>
        </span>
        {suggestedPrompts.map((p, i) => (
          <button
            key={i}
            onClick={() => handleSend(p)}
            className="rounded-full bg-white hover:bg-slate-100 text-slate-700 text-[11px] px-3 py-1 border border-slate-200 shadow-sm flex-shrink-0 transition hover:border-brand-teal"
          >
            {p}
          </button>
        ))}
      </div>

      {/* Input Bar */}
      <div className="p-4 bg-white border-t border-slate-200">
        <form
          onSubmit={(e) => {
            e.preventDefault();
            handleSend();
          }}
          className="flex items-center space-x-3"
        >
          <input
            type="text"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="Ask a clinical question about this patient's findings or history..."
            className="flex-1 rounded-xl bg-slate-50 border border-slate-200 px-4 py-2.5 text-xs text-slate-900 focus:outline-none focus:border-brand-teal focus:ring-2 focus:ring-brand-teal/20"
          />
          <button
            type="submit"
            disabled={!input.trim() || loading}
            className="rounded-xl bg-brand-teal hover:bg-brand-teal-dark text-white px-4 py-2.5 text-xs font-bold shadow-md transition disabled:opacity-40 flex items-center space-x-1.5"
          >
            <span>Send</span>
            <Send className="h-3.5 w-3.5" />
          </button>
        </form>
        <p className="text-[10px] text-slate-400 text-center mt-2">
          AI-generated assistance. Clinical decisions must be made by qualified healthcare professionals.
        </p>
      </div>
    </div>
  );
}

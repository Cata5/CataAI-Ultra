"use client";

import React, { useEffect, useMemo, useState } from "react";
import { BookOpenCheck, Info, Search, X } from "lucide-react";
import { api } from "@/services/api";
import { InlineAlert } from "@/components/ui/InlineAlert";
import { EmptyState } from "@/components/ui/EmptyState";
import { LoadingState } from "@/components/ui/LoadingState";
import type { LessonInsight, LessonInsightsResponse } from "@/types/api";
import { EVIDENCE_LABELS } from "./playbookUtils";

interface InsightsPanelProps {
  isOpen: boolean;
  onClose: () => void;
  onOpenLesson: (id: string) => void;
}

const EVIDENCE_ORDER = [
  "experimentally_validated",
  "repeated_pattern",
  "best_practice",
  "personal_observation",
] as const;

export const InsightsPanel: React.FC<InsightsPanelProps> = ({ isOpen, onClose, onOpenLesson }) => {
  const [evidence, setEvidence] = useState<string>("");
  const [query, setQuery] = useState("");
  const [debounced, setDebounced] = useState("");
  const [data, setData] = useState<LessonInsightsResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!isOpen) return;
    const timer = window.setTimeout(() => setDebounced(query.trim()), 250);
    return () => window.clearTimeout(timer);
  }, [query, isOpen]);

  useEffect(() => {
    if (!isOpen) return;
    let cancelled = false;
    setLoading(true);
    setError(null);
    api
      .getLessonInsights({
        evidence: evidence || undefined,
        q: debounced || undefined,
        include_examples: true,
        include_drafts: true,
        limit: 300,
      })
      .then((next) => {
        if (!cancelled) setData(next);
      })
      .catch((err) => {
        if (!cancelled) setError(err instanceof Error ? err.message : String(err));
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [isOpen, evidence, debounced]);

  useEffect(() => {
    if (!isOpen) return;
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") onClose();
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [isOpen, onClose]);

  const grouped = useMemo(() => {
    const groups: Record<string, LessonInsight[]> = {};
    (data?.insights || []).forEach((insight) => {
      if (!groups[insight.evidence_level]) groups[insight.evidence_level] = [];
      groups[insight.evidence_level].push(insight);
    });
    return groups;
  }, [data]);

  if (!isOpen) return null;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/65 p-3 backdrop-blur-sm" onMouseDown={(event) => {
      if (event.target === event.currentTarget) onClose();
    }}>
      <div role="dialog" aria-modal="true" aria-labelledby="insights-title" className="flex max-h-[92vh] w-full max-w-3xl flex-col overflow-hidden rounded-lg border border-[#333333] bg-[#1B1B1B] shadow-2xl">
        <div className="flex items-start justify-between gap-3 border-b border-[#333333] p-4">
          <div>
            <p className="font-mono text-[9px] uppercase tracking-[0.18em] text-[#737373]">Training Playbook</p>
            <h2 id="insights-title" className="mt-1 flex items-center gap-2 text-base font-semibold text-[#F2F2F2]">
              <BookOpenCheck className="h-4 w-4 text-[#A3A3A3]" /> Reusable insights
            </h2>
            <p className="mt-1 text-[11px] text-[#737373]">Recommendations from your lessons, with the evidence level kept visible.</p>
          </div>
          <button type="button" onClick={onClose} className="icon-btn h-7 w-7" aria-label="Close insights">
            <X className="h-3.5 w-3.5" />
          </button>
        </div>

        <div className="space-y-2 border-b border-[#333333] p-3">
          <div className="relative">
            <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[#737373]" />
            <input className="input pl-8" value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Search insights..." />
          </div>
          <div className="flex flex-wrap gap-1.5">
            <button type="button" onClick={() => setEvidence("")} className={"rounded border px-2 py-1 text-[10px] " + (!evidence ? "border-[#737373] bg-[#333333] text-[#F2F2F2]" : "border-[#333333] text-[#737373] hover:text-[#D4D4D4]")}>
              All evidence
            </button>
            {EVIDENCE_ORDER.map((level) => (
              <button key={level} type="button" onClick={() => setEvidence(level)} className={"rounded border px-2 py-1 text-[10px] " + (evidence === level ? "border-[#737373] bg-[#333333] text-[#F2F2F2]" : "border-[#333333] text-[#737373] hover:text-[#D4D4D4]")}>
                {EVIDENCE_LABELS[level]} <span className="font-mono text-[9px] text-[#737373]">{data?.evidence_counts?.[level] ?? 0}</span>
              </button>
            ))}
          </div>
        </div>

        <div className="min-h-0 flex-1 overflow-y-auto p-3">
          {error && <InlineAlert tone="error" title="Could not load insights" message={error} />}
          {loading ? (
            <LoadingState message="Loading reusable insights..." />
          ) : !data?.insights.length ? (
            <EmptyState
              compact
              icon={<BookOpenCheck className="h-5 w-5" />}
              title="No reusable insights yet"
              description={debounced || evidence ? "Nothing matches these filters." : "Add a reusable insight to a lesson and it will appear here."}
            />
          ) : (
            <div className="space-y-4">
              {EVIDENCE_ORDER.filter((level) => grouped[level]?.length).map((level) => (
                <div key={level}>
                  <div className="mb-1.5 flex items-center gap-2">
                    <h3 className="font-mono text-[9px] uppercase tracking-wider text-[#737373]">{EVIDENCE_LABELS[level]}</h3>
                    <span className="font-mono text-[9px] text-[#525252]">{grouped[level].length}</span>
                  </div>
                  <div className="space-y-1.5">
                    {grouped[level].map((insight, index) => (
                      <article key={(insight.id || "") + index} className="rounded border border-[#333333] bg-[#202020] p-3">
                        <p className="text-[12px] leading-relaxed text-[#D4D4D4]">{insight.text}</p>
                        <div className="mt-2 flex flex-wrap items-center gap-2">
                          <button type="button" onClick={() => { onOpenLesson(insight.lesson_id); onClose(); }} className="text-[10px] text-[#A3A3A3] underline decoration-dotted underline-offset-2 hover:text-[#F2F2F2]">
                            {insight.lesson_title}
                          </button>
                          <span className="text-[9px] text-[#525252]">{insight.category}</span>
                          {insight.is_example && <span className="rounded border border-[rgba(250,204,21,0.28)] px-1 py-0.5 font-mono text-[8px] uppercase text-[#facc15]">educational example</span>}
                        </div>
                      </article>
                    ))}
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="border-t border-[#333333] bg-[#202020] px-3 py-2">
          <p className="flex items-start gap-1.5 text-[9px] leading-relaxed text-[#737373]">
            <Info className="mt-0.5 h-3 w-3 shrink-0" />
            {data?.note || "Evidence levels describe how an insight was established, not automatic truth."}
          </p>
        </div>
      </div>
    </div>
  );
};

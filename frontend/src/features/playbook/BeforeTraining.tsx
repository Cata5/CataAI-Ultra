"use client";

import React, { useMemo } from "react";
import { AlertCircle, AlertTriangle, CheckCircle2, CircleHelp, RefreshCw } from "lucide-react";
import type { PlaybookAnalysis, PlaybookCatalog, PlaybookRecommendation } from "@/types/api";
import { EmptyState } from "@/components/ui/EmptyState";
import { InlineAlert } from "@/components/ui/InlineAlert";
import { LoadingState } from "@/components/ui/LoadingState";
import { RecommendationCard } from "./RecommendationCard";

const CHECK_META = {
  pass: { icon: CheckCircle2, tone: "text-[#4ade80]", label: "Pass" },
  attention: { icon: AlertTriangle, tone: "text-[#facc15]", label: "Attention" },
  unknown: { icon: CircleHelp, tone: "text-[#737373]", label: "Not measured" },
} as const;

function groupCards(cards: PlaybookRecommendation[]) {
  return {
    confirmed: cards.filter((card) => card.confirmation === "confirmed"),
    potential: cards.filter((card) => card.confirmation === "potential"),
  };
}

interface BeforeTrainingProps {
  analysis: PlaybookAnalysis | null;
  catalog: PlaybookCatalog | null;
  loading: boolean;
  error: string | null;
  onRefresh: () => void;
  onOpenArticle: (id: string) => void;
  onApply: (card: PlaybookRecommendation) => void;
  applyBlockedReason: string | null;
}

export function BeforeTraining({
  analysis,
  catalog,
  loading,
  error,
  onRefresh,
  onOpenArticle,
  onApply,
  applyBlockedReason,
}: BeforeTrainingProps) {
  const knowledge = useMemo(
    () => Object.fromEntries((catalog?.knowledge || []).map((article) => [article.id, article])),
    [catalog]
  );
  const grouped = useMemo(() => groupCards(analysis?.recommendations || []), [analysis]);
  const categories = useMemo(() => {
    const map = new Map<string, PlaybookAnalysis["checklist"]>();
    for (const item of analysis?.checklist || []) {
      const list = map.get(item.category) || [];
      list.push(item);
      map.set(item.category, list);
    }
    return Array.from(map.entries());
  }, [analysis]);

  if (!analysis && loading) return <LoadingState message="Running the pre-flight checklist…" hint="Reading the selected dataset, architecture, and current Training form." />;
  if (!analysis && error) {
    return (
      <InlineAlert
        tone="error"
        title="Could not run the pre-flight analysis"
        message={error}
        action={<button type="button" className="btn btn-secondary btn-sm" onClick={onRefresh}>Retry</button>}
      />
    );
  }
  if (!analysis) return null;

  const counts = analysis.checklist_counts;
  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div>
          <p className="font-mono text-[9px] uppercase tracking-[0.22em] text-[#737373]">Before training</p>
          <h2 className="mt-1 text-lg font-semibold tracking-tight text-[#F2F2F2]">Pre-flight</h2>
          <p className="mt-1 max-w-2xl text-[11px] leading-relaxed text-[#A3A3A3]">
            A deterministic checklist over the current Training draft. Unknown means the app does not have the
            evidence yet; it is not a failure.
          </p>
        </div>
        <button type="button" className="btn btn-secondary btn-sm" onClick={onRefresh} disabled={loading}>
          <RefreshCw className={"h-3.5 w-3.5 " + (loading ? "animate-spin" : "")} /> Re-run
        </button>
      </div>

      {error && <InlineAlert tone="error" title="Analysis refresh failed" message={error} />}

      <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
        <div className="panel p-3">
          <p className="font-mono text-[8px] uppercase tracking-wider text-[#737373]">Checks passed</p>
          <p className="mt-1 text-xl font-semibold text-[#4ade80]">{counts.pass}</p>
        </div>
        <div className="panel p-3">
          <p className="font-mono text-[8px] uppercase tracking-wider text-[#737373]">Need attention</p>
          <p className="mt-1 text-xl font-semibold text-[#facc15]">{counts.attention}</p>
        </div>
        <div className="panel p-3">
          <p className="font-mono text-[8px] uppercase tracking-wider text-[#737373]">Not measured</p>
          <p className="mt-1 text-xl font-semibold text-[#A3A3A3]">{counts.unknown}</p>
        </div>
        <div className="panel p-3">
          <p className="font-mono text-[8px] uppercase tracking-wider text-[#737373]">Findings</p>
          <p className="mt-1 text-xl font-semibold text-[#F2F2F2]">{analysis.recommendations.length}</p>
          <p className="mt-0.5 text-[8px] text-[#737373]">{analysis.counts.critical} critical · {analysis.counts.warning} warning</p>
        </div>
      </div>

      <div className="panel overflow-hidden">
        <div className="border-b border-[#333333] px-3 py-2">
          <h3 className="text-[11px] font-medium text-[#F2F2F2]">Checklist</h3>
          <p className="mt-0.5 text-[9px] text-[#737373]">{analysis.headline}</p>
        </div>
        <div className="divide-y divide-[#2a2a2a]">
          {categories.map(([category, items]) => (
            <div key={category}>
              <p className="bg-[#1b1b1b] px-3 py-1 font-mono text-[8px] uppercase tracking-[0.16em] text-[#737373]">{category}</p>
              {items.map((item) => {
                const meta = CHECK_META[item.status];
                const Icon = meta.icon;
                return (
                  <div key={item.id} className="flex items-start gap-2.5 px-3 py-2">
                    <Icon className={"mt-0.5 h-3.5 w-3.5 shrink-0 " + meta.tone} aria-hidden="true" />
                    <div className="min-w-0 flex-1">
                      <div className="flex flex-wrap items-baseline gap-x-2">
                        <p className="text-[11px] text-[#D4D4D4]">{item.label}</p>
                        <span className={"font-mono text-[8px] uppercase tracking-wider " + meta.tone}>{meta.label}</span>
                        <span className="font-mono text-[9px] text-[#8a8a8a]">{item.value}</span>
                      </div>
                      <p className="mt-0.5 text-[9px] leading-relaxed text-[#737373]">{item.detail}</p>
                      {item.status === "attention" && (
                        <details className="mt-1">
                          <summary className="cursor-pointer text-[9px] text-[#A3A3A3]">What to do</summary>
                          <p className="mt-1 text-[9px] leading-relaxed text-[#A3A3A3]">{item.beginner}</p>
                          <p className="mt-1 text-[9px] leading-relaxed text-[#737373]">{item.advanced}</p>
                        </details>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          ))}
        </div>
      </div>

      {analysis.recommendations.length === 0 ? (
        <EmptyState
          icon={<CheckCircle2 className="h-5 w-5" />}
          title="No deterministic findings"
          description="The available evidence did not trigger a rule. Unmeasured items remain listed above rather than being treated as passes."
        />
      ) : (
        <div className="grid gap-3 xl:grid-cols-2">
          <section className="space-y-2">
            <div className="flex items-center gap-2">
              <AlertCircle className="h-3.5 w-3.5 text-[#D4D4D4]" />
              <h3 className="text-[11px] font-medium text-[#F2F2F2]">Confirmed signals</h3>
              <span className="font-mono text-[9px] text-[#737373]">{grouped.confirmed.length}</span>
            </div>
            {grouped.confirmed.length === 0 ? (
              <p className="rounded border border-[#333333] bg-[#202020] px-3 py-4 text-[10px] text-[#737373]">No confirmed problem. Potential risks are separated below.</p>
            ) : (
              grouped.confirmed.map((card) => (
                <RecommendationCard key={card.id} card={card} knowledge={knowledge} onOpenArticle={onOpenArticle} onApply={onApply} applyBlockedReason={applyBlockedReason} />
              ))
            )}
          </section>
          <section className="space-y-2">
            <div className="flex items-center gap-2">
              <CircleHelp className="h-3.5 w-3.5 text-[#D4D4D4]" />
              <h3 className="text-[11px] font-medium text-[#F2F2F2]">Potential risks</h3>
              <span className="font-mono text-[9px] text-[#737373]">{grouped.potential.length}</span>
            </div>
            {grouped.potential.length === 0 ? (
              <p className="rounded border border-[#333333] bg-[#202020] px-3 py-4 text-[10px] text-[#737373]">No unconfirmed rule fired.</p>
            ) : (
              grouped.potential.map((card) => (
                <RecommendationCard key={card.id} card={card} knowledge={knowledge} onOpenArticle={onOpenArticle} onApply={onApply} applyBlockedReason={applyBlockedReason} />
              ))
            )}
          </section>
        </div>
      )}

      {analysis.limitations.length > 0 && (
        <details className="panel p-3">
          <summary className="cursor-pointer text-[10px] font-medium text-[#A3A3A3]">
            Evidence limitations ({analysis.limitations.length})
          </summary>
          <ul className="mt-2 space-y-1">
            {analysis.limitations.map((item) => (
              <li key={item} className="flex gap-2 text-[9px] leading-relaxed text-[#737373]">
                <span className="text-[#5f5f5f]">—</span>
                <span>{item}</span>
              </li>
            ))}
          </ul>
        </details>
      )}
    </div>
  );
}

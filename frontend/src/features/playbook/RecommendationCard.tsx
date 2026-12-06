"use client";

import React, { useId, useState } from "react";
import { AlertTriangle, CheckCircle2, ChevronDown, ChevronRight, Info, Lightbulb, ShieldCheck } from "lucide-react";
import type { PlaybookKnowledgeArticle, PlaybookRecommendation } from "@/types/api";
import { cn } from "@/lib/utils";

export const SEVERITY_META = {
  critical: { label: "Critical", glyph: AlertTriangle, text: "text-[#f87171]", border: "border-[rgba(248,113,113,0.35)]", bg: "bg-[rgba(248,113,113,0.07)]" },
  warning: { label: "Warning", glyph: AlertTriangle, text: "text-[#facc15]", border: "border-[rgba(250,204,21,0.3)]", bg: "bg-[rgba(250,204,21,0.06)]" },
  suggestion: { label: "Suggestion", glyph: Lightbulb, text: "text-[#93c5fd]", border: "border-[rgba(147,197,253,0.28)]", bg: "bg-[rgba(147,197,253,0.05)]" },
  info: { label: "Info", glyph: Info, text: "text-[#A3A3A3]", border: "border-[#3a3a3a]", bg: "bg-[#222222]" },
} as const;

const CONFIDENCE_LABEL = { low: "low confidence", medium: "medium confidence", high: "high confidence" } as const;

export function SeverityBadge({ severity }: { severity: PlaybookRecommendation["severity"] }) {
  const meta = SEVERITY_META[severity];
  const Icon = meta.glyph;
  return (
    <span className={cn("inline-flex items-center gap-1 rounded border px-1.5 py-0.5 font-mono text-[8px] uppercase tracking-wider", meta.border, meta.bg, meta.text)}>
      <Icon className="h-2.5 w-2.5" aria-hidden="true" />
      {meta.label}
    </span>
  );
}

export function ConfidenceBadge({ card }: { card: PlaybookRecommendation }) {
  return (
    <span
      className={cn(
        "inline-flex items-center rounded border px-1.5 py-0.5 font-mono text-[8px] uppercase tracking-wider",
        card.confirmation === "confirmed"
          ? "border-[#404040] bg-[#262626] text-[#D4D4D4]"
          : "border-[#333333] bg-[#1b1b1b] text-[#8a8a8a]"
      )}
      title={card.confirmation === "confirmed" ? "Backed by an observed value or metric." : "A plausible risk that needs another measurement."}
    >
      {card.confirmation === "confirmed" ? <CheckCircle2 className="mr-1 h-2.5 w-2.5" /> : <ShieldCheck className="mr-1 h-2.5 w-2.5" />}
      {card.confirmation} · {CONFIDENCE_LABEL[card.confidence]}
    </span>
  );
}

export interface RecommendationCardProps {
  card: PlaybookRecommendation;
  knowledge: Record<string, PlaybookKnowledgeArticle>;
  onOpenArticle: (id: string) => void;
  onApply: (card: PlaybookRecommendation) => void;
  applyBlockedReason?: string | null;
  defaultExpanded?: boolean;
}

export function RecommendationCard({
  card,
  knowledge,
  onOpenArticle,
  onApply,
  applyBlockedReason,
  defaultExpanded = false,
}: RecommendationCardProps) {
  const [expanded, setExpanded] = useState(defaultExpanded || card.severity === "critical");
  const bodyId = useId();
  const meta = SEVERITY_META[card.severity];
  const Icon = meta.glyph;

  return (
    <article className={cn("rounded-lg border bg-[#202020]", expanded ? "border-[#444444]" : "border-[#333333]")}>
      <div className="flex items-start gap-2.5 p-3">
        <span className={cn("mt-1 flex h-5 w-5 shrink-0 items-center justify-center rounded border", meta.border, meta.bg, meta.text)}>
          <Icon className="h-3 w-3" aria-hidden="true" />
        </span>
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-center gap-1.5">
            <SeverityBadge severity={card.severity} />
            <ConfidenceBadge card={card} />
            <span className="font-mono text-[8px] uppercase tracking-wider text-[#737373]">{card.category}</span>
          </div>
          <button
            type="button"
            className="mt-1.5 block w-full text-left"
            onClick={() => setExpanded((value) => !value)}
            aria-expanded={expanded}
            aria-controls={bodyId}
          >
            <span className="flex items-start justify-between gap-2">
              <h3 className="text-[12px] font-medium leading-snug text-[#F2F2F2]">{card.title}</h3>
              {expanded ? <ChevronDown className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#737373]" /> : <ChevronRight className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#737373]" />}
            </span>
            <span className="mt-1 block text-[10px] leading-relaxed text-[#A3A3A3]">{card.summary}</span>
          </button>

          {expanded && (
            <div id={bodyId} className="mt-3 space-y-3 border-t border-[#333333] pt-3">
              <div>
                <p className="font-mono text-[8px] uppercase tracking-[0.16em] text-[#737373]">Evidence</p>
                <dl className="mt-1 grid gap-1 sm:grid-cols-2">
                  {card.evidence.map((item, index) => (
                    <div key={item.label + index} className="rounded border border-[#333333] bg-[#1b1b1b] px-2 py-1.5">
                      <dt className="text-[8px] uppercase tracking-wider text-[#737373]">{item.label}</dt>
                      <dd className="mt-0.5 break-words font-mono text-[10px] text-[#D4D4D4]">{String(item.value)}</dd>
                      {item.source && <dd className="mt-0.5 text-[8px] text-[#5f5f5f]">source: {item.source}</dd>}
                    </div>
                  ))}
                </dl>
              </div>

              <div>
                <p className="font-mono text-[8px] uppercase tracking-[0.16em] text-[#737373]">Why this appears</p>
                <p className="mt-1 text-[10px] leading-relaxed text-[#A3A3A3]">{card.why}</p>
              </div>

              <div>
                <p className="font-mono text-[8px] uppercase tracking-[0.16em] text-[#737373]">Actions</p>
                <ol className="mt-1 space-y-1">
                  {card.actions.map((action, index) => (
                    <li key={action + index} className="flex gap-2 text-[10px] leading-relaxed text-[#D4D4D4]">
                      <span className="font-mono text-[9px] text-[#5f5f5f]">{String(index + 1).padStart(2, "0")}</span>
                      <span>{action}</span>
                    </li>
                  ))}
                </ol>
              </div>

              <div className="rounded border border-[#333333] bg-[#1b1b1b] px-2 py-1.5">
                <p className="font-mono text-[8px] uppercase tracking-[0.16em] text-[#737373]">Expected effect</p>
                <p className="mt-0.5 text-[10px] leading-relaxed text-[#D4D4D4]">{card.expected_effect}</p>
              </div>

              {card.references.length > 0 && (
                <div>
                  <p className="font-mono text-[8px] uppercase tracking-[0.16em] text-[#737373]">Knowledge base</p>
                  <div className="mt-1 flex flex-wrap gap-1">
                    {card.references.map((id) => (
                      <button
                        key={id}
                        type="button"
                        onClick={() => onOpenArticle(id)}
                        className="rounded border border-[#333333] bg-[#262626] px-1.5 py-0.5 text-[9px] text-[#D4D4D4] hover:border-[#525252] hover:text-[#F2F2F2]"
                      >
                        {knowledge[id]?.title || id}
                      </button>
                    ))}
                  </div>
                </div>
              )}

              <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[#333333] pt-2">
                <span className="font-mono text-[8px] text-[#5f5f5f]">rule: {card.rule_id}</span>
                {card.apply ? (
                  <button
                    type="button"
                    onClick={() => onApply(card)}
                    disabled={Boolean(applyBlockedReason)}
                    title={applyBlockedReason || "Preview a diff against the next Training draft"}
                    className="btn btn-secondary btn-sm disabled:cursor-not-allowed disabled:opacity-40"
                  >
                    Preview apply
                  </button>
                ) : (
                  <span className="font-mono text-[8px] uppercase tracking-wider text-[#5f5f5f]">manual change only</span>
                )}
              </div>
              {applyBlockedReason && card.apply && <p className="text-[9px] text-[#facc15]">{applyBlockedReason}</p>}
            </div>
          )}
        </div>
      </div>
    </article>
  );
}

"use client";

import React, { useEffect, useRef } from "react";
import { ArrowRight, FileDiff, ShieldCheck } from "lucide-react";
import type { PlaybookRecommendation } from "@/types/api";
import { Button } from "@/components/ui/Button";
import { formatPlaybookValue, type ApplyPlan } from "./playbookApply";

interface ApplyPlanDialogProps {
  open: boolean;
  card: PlaybookRecommendation | null;
  plan: ApplyPlan | null;
  onConfirm: () => void;
  onCancel: () => void;
}

export function ApplyPlanDialog({ open, card, plan, onConfirm, onCancel }: ApplyPlanDialogProps) {
  const cancelRef = useRef<HTMLButtonElement>(null);
  const dialogRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!open) return;
    const previous = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    const timer = window.setTimeout(() => cancelRef.current?.focus(), 0);
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        onCancel();
        return;
      }
      if (event.key !== "Tab") return;
      const focusable = dialogRef.current?.querySelectorAll<HTMLElement>(
        'button:not([disabled]), [href], input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])'
      );
      if (!focusable || focusable.length === 0) return;
      const first = focusable[0];
      const last = focusable[focusable.length - 1];
      if (event.shiftKey && document.activeElement === first) {
        event.preventDefault();
        last.focus();
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault();
        first.focus();
      }
    };
    document.addEventListener("keydown", onKeyDown);
    return () => {
      window.clearTimeout(timer);
      document.removeEventListener("keydown", onKeyDown);
      previous?.focus();
    };
  }, [open, onCancel]);

  if (!open || !card || !plan) return null;
  const blocked = plan.unsupported.length > 0 || plan.changes.length === 0;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/65 p-4 backdrop-blur-sm"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget) onCancel();
      }}
    >
      <div
        ref={dialogRef}
        role="dialog"
        aria-modal="true"
        aria-labelledby="apply-plan-title"
        aria-describedby="apply-plan-note"
        className="w-full max-w-xl space-y-3 rounded-lg border border-[#333333] bg-[#202020] p-4 shadow-xl"
      >
        <div className="flex items-start gap-2.5">
          <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded border border-[#404040] bg-[#262626] text-[#D4D4D4]">
            <FileDiff className="h-4 w-4" />
          </span>
          <div className="min-w-0">
            <h2 id="apply-plan-title" className="text-sm font-semibold text-[#F2F2F2]">{plan.label}</h2>
            <p className="mt-0.5 text-[10px] leading-relaxed text-[#A3A3A3]">{plan.rationale}</p>
          </div>
        </div>

        <div className="overflow-hidden rounded border border-[#333333]">
          <table className="w-full text-left">
            <thead className="bg-[#1b1b1b] font-mono text-[8px] uppercase tracking-wider text-[#737373]">
              <tr>
                <th className="px-2 py-1.5 font-normal">Field</th>
                <th className="px-2 py-1.5 font-normal">Current draft</th>
                <th className="px-2 py-1.5 font-normal">Proposed</th>
              </tr>
            </thead>
            <tbody>
              {plan.changes.map((change) => (
                <tr key={change.field} className="border-t border-[#333333]">
                  <td className="px-2 py-1.5 text-[10px] text-[#A3A3A3]">{change.label}</td>
                  <td className="px-2 py-1.5 font-mono text-[10px] text-[#8a8a8a]">{formatPlaybookValue(change.from)}</td>
                  <td className="px-2 py-1.5 font-mono text-[10px] text-[#F2F2F2]">
                    <span className="inline-flex items-center gap-1">
                      <ArrowRight className="h-2.5 w-2.5 text-[#737373]" />
                      {formatPlaybookValue(change.to)}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        {plan.unsupported.length > 0 && (
          <p className="rounded border border-[rgba(250,204,21,0.25)] bg-[rgba(250,204,21,0.06)] px-2 py-1.5 text-[10px] leading-relaxed text-[#facc15]">
            This suggestion also changes {plan.unsupported.join(", ")}, which the Training form does not expose.
            Apply is disabled so the interface cannot silently ignore part of the recommendation.
          </p>
        )}

        <div className="rounded border border-[#333333] bg-[#1b1b1b] px-2 py-1.5 text-[10px] leading-relaxed text-[#A3A3A3]">
          <p className="flex items-center gap-1 font-medium text-[#D4D4D4]">
            <ShieldCheck className="h-3 w-3" /> The next draft only
          </p>
          <p id="apply-plan-note" className="mt-0.5">
            Your current configuration is saved first. This writes the values above into the next Training form;
            it never edits a saved run, an active run, or training history. You can undo it from this page.
          </p>
        </div>

        <div className="flex justify-end gap-2">
          <Button ref={cancelRef} variant="secondary" size="sm" onClick={onCancel}>Cancel</Button>
          <Button variant="primary" size="sm" onClick={onConfirm} disabled={blocked}>Apply to next draft</Button>
        </div>
      </div>
    </div>
  );
}

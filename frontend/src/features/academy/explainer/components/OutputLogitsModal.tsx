"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import gsap from "gsap";
import katex from "katex";
import "katex/dist/katex.min.css";
import type { Candidate, SamplingOptions } from "../sampling";
import { displayToken, percent, shortNumber } from "../format";
import styles from "../explainer.module.css";

interface OutputLogitsModalProps {
  candidates: Candidate[];
  selectedCandidate: Candidate;
  sampling: SamplingOptions;
  reducedMotion: boolean;
  onClose: () => void;
}

export function OutputLogitsModal({
  candidates,
  selectedCandidate,
  sampling,
  reducedMotion,
  onClose,
}: OutputLogitsModalProps) {
  const rootRef = useRef<HTMLDivElement | null>(null);
  const [playCount, setPlayCount] = useState(0);
  const [focusId, setFocusId] = useState(selectedCandidate.id);

  const top = candidates.slice(0, 10);
  const T = Math.max(0.05, sampling.temperature);

  const equationLatex = String.raw`z_i = h_S^{(L)} \cdot W_E[i]^{\top}, \qquad P(i) = \frac{\exp(z_i / ${T.toFixed(2)})}{\sum_{j \in \mathcal{V}_{\text{kept}}} \exp(z_j / ${T.toFixed(2)})}`;

  const formulaHtml = useMemo(() => {
    try {
      return katex.renderToString(equationLatex, {
        displayMode: true,
        throwOnError: false,
        strict: false,
      });
    } catch {
      return null;
    }
  }, [equationLatex]);

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  useEffect(() => {
    const root = rootRef.current;
    if (!root || reducedMotion) return;
    const ctx = gsap.context(() => {
      const tl = gsap.timeline({ defaults: { ease: "power2.out" } });
      tl.fromTo("[data-anim='formula']", { opacity: 0, y: 8 }, { opacity: 1, y: 0, duration: 0.25 })
        .fromTo("[data-anim='logitrow']", { opacity: 0, x: -8 }, { opacity: 1, x: 0, duration: 0.22, stagger: 0.03 }, "-=0.1")
        .fromTo("[data-anim='probbar']", { scaleX: 0, opacity: 0, transformOrigin: "left center" }, { scaleX: 1, opacity: 1, duration: 0.3, stagger: 0.03 }, "-=0.2");
    }, root);
    return () => ctx.revert();
  }, [playCount, reducedMotion]);

  const focused = top.find((c) => c.id === focusId) ?? selectedCandidate;

  const modal = (
    <div
      className={styles.textbookBackdrop}
      role="presentation"
      onClick={(event) => {
        if (event.target === event.currentTarget) onClose();
      }}
    >
      <div
        ref={rootRef}
        className={styles.textbook}
        style={{ maxWidth: 880 }}
        role="dialog"
        aria-modal="true"
        aria-label={`Logits to probability animation for ${displayToken(selectedCandidate.token)}`}
      >
        <header className={styles.textbookHeader}>
          <div>
            <h3>From Raw Logits → Temperature → Softmax Probability</h3>
            <p className="text-[12px] text-[var(--text-secondary)] mt-0.5 m-0">
              Temperature T = {T.toFixed(2)} · Top-K = {sampling.topK ?? "off"} · Top-P = {sampling.topP ?? "off"}
            </p>
          </div>
          <div className="flex items-center gap-2">
            <button type="button" className="btn btn-secondary btn-sm" onClick={() => setPlayCount((c) => c + 1)}>
              Replay
            </button>
            <button type="button" className={styles.iconButton} onClick={onClose} aria-label="Close logits animation">
              ✕
            </button>
          </div>
        </header>

        <div data-anim="formula" className={styles.textbookFormula}>
          <span className={styles.textbookFormulaLabel}>LM Head + Temperature Scaling + Filtered Softmax</span>
          {formulaHtml ? (
            <div className={styles.textbookEquation} dangerouslySetInnerHTML={{ __html: formulaHtml }} />
          ) : (
            <code className={styles.textbookEquation}>{equationLatex}</code>
          )}
          <span className={styles.textbookSymbols}>
            Lower temperature (T &lt; 1) amplifies logit gaps and sharpens the top candidate; higher T flattens probabilities. Top-K / Top-P drop low-probability tail tokens and renormalize the survivors to 100%.
          </span>
        </div>

        {/* Table of Top 10 Candidates: Raw Logit -> z/T -> Final Softmax Bar */}
        <div className="rounded-xl border border-[var(--border-default)] bg-[var(--bg-secondary)] overflow-hidden font-mono text-[11.5px]">
          <div className="grid grid-cols-[110px_76px_76px_1fr_64px] gap-2 px-3 py-2 border-b border-[var(--border-subtle)] text-[10.5px] uppercase text-[var(--text-muted)]">
            <span>Token</span>
            <span className="text-right">Logit z</span>
            <span className="text-right">z / T</span>
            <span>Post-sampling Softmax P(t)</span>
            <span className="text-right">Rank</span>
          </div>
          <div className="divide-y divide-[var(--border-subtle)]">
            {top.map((item, rank) => {
              const isSel = item.id === focused.id;
              const scaled = item.logit / T;
              const pct = Math.max(item.probability > 0 ? 2 : 0, Math.round(item.probability * 100));
              return (
                <button
                  key={item.id}
                  type="button"
                  data-anim="logitrow"
                  onMouseEnter={() => setFocusId(item.id)}
                  onClick={() => setFocusId(item.id)}
                  className={`w-full grid grid-cols-[110px_76px_76px_1fr_64px] gap-2 px-3 py-1.5 items-center text-left transition-colors ${
                    isSel ? "bg-[var(--bg-card)]" : "hover:bg-[var(--bg-card)]/60"
                  }`}
                >
                  <span className="truncate font-semibold text-[var(--text-primary)]">
                    {displayToken(item.token)}
                  </span>
                  <span className="text-right text-[var(--text-secondary)]">{shortNumber(item.logit, 2)}</span>
                  <span className="text-right text-[var(--text-primary)]">{shortNumber(scaled, 2)}</span>
                  <div className="flex items-center gap-2">
                    <div className="flex-1 h-2.5 rounded bg-[var(--bg-card)] overflow-hidden">
                      <div
                        data-anim="probbar"
                        style={{
                          width: `${pct}%`,
                          height: "100%",
                          backgroundColor: isSel ? "var(--accent)" : "#2563EB",
                        }}
                      />
                    </div>
                    <span className="w-12 text-right font-semibold text-[var(--text-primary)]">
                      {percent(item.probability)}
                    </span>
                  </div>
                  <span className="text-right text-[10px]" style={{ color: rank === 0 ? "var(--accent)" : "var(--text-muted)" }}>
                    #{rank + 1}
                  </span>
                </button>
              );
            })}
          </div>
        </div>

        <div className="px-3.5 py-2.5 rounded-xl bg-[var(--bg-secondary)] border border-[var(--border-default)] flex flex-wrap items-center justify-between gap-2 font-mono text-[12px]">
          <span className="text-[var(--text-secondary)]">
            Candidate <strong className="text-[var(--text-primary)]">“{displayToken(focused.token)}”</strong> (ID #{focused.id}):
          </span>
          <span className="text-[var(--text-primary)]">
            z={shortNumber(focused.logit, 3)} ÷ {T.toFixed(2)} = {shortNumber(focused.logit / T, 3)} → P = {percent(focused.probability)}
          </span>
        </div>
      </div>
    </div>
  );

  if (typeof document === "undefined") return modal;
  return createPortal(modal, document.body);
}

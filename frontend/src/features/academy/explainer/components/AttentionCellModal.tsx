"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import gsap from "gsap";
import katex from "katex";
import "katex/dist/katex.min.css";
import type { AttentionDetail } from "../types";
import { displayToken, percent, shortNumber } from "../format";
import styles from "../explainer.module.css";

interface AttentionCellModalProps {
  attention: AttentionDetail;
  row: number;
  col: number;
  rowTokens: string[];
  colTokens: string[];
  reducedMotion: boolean;
  onClose: () => void;
}

export function AttentionCellModal({
  attention,
  row,
  col,
  rowTokens,
  colTokens,
  reducedMotion,
  onClose,
}: AttentionCellModalProps) {
  const rootRef = useRef<HTMLDivElement | null>(null);
  const [playCount, setPlayCount] = useState(0);
  const [selectedDim, setSelectedDim] = useState(0);

  const qToken = rowTokens[row] ?? `#${row}`;
  const kToken = colTokens[col] ?? `#${col}`;

  const qVec = attention.q.rows[row] ?? [];
  const kVec = attention.k.rows[col] ?? [];
  const vVec = attention.v.rows[col] ?? [];
  const dims = Math.min(qVec.length, kVec.length);

  const rawScore = attention.scores[row]?.[col] ?? null;
  const scaledScore = attention.scaled[row]?.[col] ?? null;
  const maskedScore = attention.masked[row]?.[col] ?? null;
  const prob = attention.probabilities[row]?.[col] ?? null;
  const isMasked = maskedScore === null;
  const rowProbs = attention.probabilities[row] ?? [];

  const products = useMemo(() => {
    const list: number[] = [];
    for (let i = 0; i < dims; i += 1) {
      list.push((qVec[i] ?? 0) * (kVec[i] ?? 0));
    }
    return list;
  }, [qVec, kVec, dims]);

  const maxProd = useMemo(
    () => Math.max(1e-6, ...products.map((v) => Math.abs(v))),
    [products],
  );

  const isCross = attention.stream_kind === "cross";
  const isEncBidir = attention.stream_kind === "encoder_self";
  const equationLatex = isCross
    ? String.raw`\text{Score}(${row},${col}) = q_{${row}} \cdot k_{${col}}^{\top}, \qquad \alpha_{${row},${col}} = \frac{\exp(\text{Score}_{${row},${col}})}{\sum_j \exp(\text{Score}_{${row},j})}`
    : isEncBidir
      ? String.raw`\tilde{S}_{${row},${col}} = q_{${row}} \cdot k_{${col}}^{\top} + B_{\text{rel}}, \qquad \alpha_{${row},${col}} = \operatorname{softmax}_j(\tilde{S}_{${row},j})`
      : String.raw`\tilde{S}_{${row},${col}} = \frac{q_{${row}} \cdot k_{${col}}^{\top}}{\sqrt{${attention.d_head}}} + M_{${row},${col}}, \qquad \alpha_{${row},${col}} = \operatorname{softmax}_{j \le ${row}}(\tilde{S}_{${row},j})`;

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
        .fromTo("[data-anim='stage1']", { opacity: 0, y: 10 }, { opacity: 1, y: 0, duration: 0.28 }, "-=0.1")
        .fromTo("[data-anim='prodrow']", { scaleX: 0, opacity: 0, transformOrigin: "left center" }, { scaleX: 1, opacity: 1, duration: 0.24, stagger: 0.012 }, "-=0.15")
        .fromTo("[data-anim='stage2']", { opacity: 0, y: 10 }, { opacity: 1, y: 0, duration: 0.28 }, "-=0.12")
        .fromTo("[data-anim='steppill']", { opacity: 0, y: 6 }, { opacity: 1, y: 0, duration: 0.22, stagger: 0.08 }, "-=0.15")
        .fromTo("[data-anim='stage3']", { opacity: 0, y: 10 }, { opacity: 1, y: 0, duration: 0.28 }, "-=0.12")
        .fromTo("[data-anim='probbar']", { scaleX: 0, opacity: 0, transformOrigin: "left center" }, { scaleX: 1, opacity: 1, duration: 0.25, stagger: 0.02 }, "-=0.15");
    }, root);
    return () => ctx.revert();
  }, [playCount, row, col, reducedMotion]);

  const safeDim = Math.min(Math.max(0, selectedDim), Math.max(0, dims - 1));
  const qVal = qVec[safeDim] ?? 0;
  const kVal = kVec[safeDim] ?? 0;
  const vVal = vVec[safeDim] ?? 0;
  const prodVal = products[safeDim] ?? 0;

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
        style={{ maxWidth: 900 }}
        role="dialog"
        aria-modal="true"
        aria-label={`Attention cell animation for ${displayToken(qToken)} attending to ${displayToken(kToken)}`}
      >
        <header className={styles.textbookHeader}>
          <div>
            <h3>
              Attention Cell: “{displayToken(qToken)}” (Q) → “{displayToken(kToken)}” (K)
            </h3>
            <p className="text-[12px] text-[var(--text-secondary)] mt-0.5 m-0">
              Head {attention.head_index} (KV {attention.kv_head_index}) · d_head = {attention.d_head} ·{" "}
              {isMasked ? "Masked (future position blocked)" : `Final weight α = ${prob !== null ? percent(prob) : "—"}`}
            </p>
          </div>
          <div className="flex items-center gap-2">
            <button type="button" className="btn btn-secondary btn-sm" onClick={() => setPlayCount((c) => c + 1)}>
              Replay
            </button>
            <button type="button" className={styles.iconButton} onClick={onClose} aria-label="Close attention animation">
              ✕
            </button>
          </div>
        </header>

        <div data-anim="formula" className={styles.textbookFormula}>
          <span className={styles.textbookFormulaLabel}>Exact Attention Cell Pipeline</span>
          {formulaHtml ? (
            <div className={styles.textbookEquation} dangerouslySetInnerHTML={{ __html: formulaHtml }} />
          ) : (
            <code className={styles.textbookEquation}>{equationLatex}</code>
          )}
        </div>

        <div className="grid grid-cols-1 md:grid-cols-[1.35fr_0.95fr_1.15fr] gap-3 items-stretch">
          {/* Step 1: Elementwise q_i * k_j -> sum */}
          <div
            data-anim="stage1"
            className="p-3.5 rounded-xl bg-[var(--bg-secondary)] border border-[var(--border-default)] flex flex-col justify-between gap-2"
          >
            <span className="text-[11px] font-semibold uppercase tracking-wide text-[var(--text-muted)]">
              1. Dot Product q[{row}] · k[{col}] ({dims} dims)
            </span>
            <div className="max-h-[195px] overflow-y-auto pr-1 space-y-1">
              {products.map((p, idx) => {
                const isSel = idx === safeDim;
                const widthPct = Math.max(4, Math.round((Math.abs(p) / maxProd) * 100));
                return (
                  <button
                    key={idx}
                    type="button"
                    data-anim="prodrow"
                    onMouseEnter={() => setSelectedDim(idx)}
                    onClick={() => setSelectedDim(idx)}
                    className={`w-full px-2 py-0.5 rounded flex items-center gap-1.5 font-mono text-[10.5px] text-left ${
                      isSel ? "bg-[var(--bg-card)] ring-1 ring-[var(--border-strong)]" : "hover:bg-[var(--bg-card)]/60"
                    }`}
                  >
                    <span className="w-7 shrink-0 text-[var(--text-muted)]">d{idx}</span>
                    <div className="flex-1 h-2 rounded bg-[var(--bg-card)] overflow-hidden">
                      <div
                        style={{
                          width: `${widthPct}%`,
                          height: "100%",
                          backgroundColor: p >= 0 ? "#2563EB" : "#DC2626",
                        }}
                      />
                    </div>
                    <span className="w-16 text-right shrink-0 font-semibold" style={{ color: p >= 0 ? "#2563EB" : "#DC2626" }}>
                      {p >= 0 ? "+" : ""}
                      {p.toFixed(3)}
                    </span>
                  </button>
                );
              })}
            </div>
            <p className="text-[11.5px] text-[var(--text-secondary)] m-0 leading-relaxed">
              Sum of all {dims} products = raw score{" "}
              <strong className="font-mono text-[var(--text-primary)]">{rawScore !== null ? shortNumber(rawScore, 3) : "—"}</strong>.
            </p>
          </div>

          {/* Step 2: Scale + Mask */}
          <div
            data-anim="stage2"
            className="p-3.5 rounded-xl bg-[var(--bg-secondary)] border border-[var(--border-default)] flex flex-col justify-between gap-2"
          >
            <span className="text-[11px] font-semibold uppercase tracking-wide text-[var(--text-muted)]">
              2. Scale &amp; Mask
            </span>
            <div className="space-y-2 font-mono text-[11.5px]">
              <div data-anim="steppill" className="p-2.5 rounded-lg bg-[var(--bg-card)] border border-[var(--border-subtle)] flex justify-between">
                <span className="text-[var(--text-secondary)]">Raw q·kᵀ</span>
                <strong className="text-[var(--text-primary)]">{rawScore !== null ? shortNumber(rawScore, 3) : "—"}</strong>
              </div>
              <div data-anim="steppill" className="p-2.5 rounded-lg bg-[var(--bg-card)] border border-[var(--border-subtle)] flex justify-between">
                <span className="text-[var(--text-secondary)]">
                  {attention.scale !== 1 ? `÷ √${attention.d_head}` : "+ rel bias"}
                </span>
                <strong className="text-[var(--text-primary)]">{scaledScore !== null ? shortNumber(scaledScore, 3) : "—"}</strong>
              </div>
              <div data-anim="steppill" className="p-2.5 rounded-lg bg-[var(--bg-card)] border border-[var(--border-strong)] flex justify-between">
                <span className="text-[var(--text-secondary)]">
                  {attention.causal ? "Causal mask" : "No mask"}
                </span>
                <strong style={{ color: isMasked ? "#DC2626" : "var(--accent)" }}>
                  {isMasked ? "−∞ (blocked)" : maskedScore !== null ? shortNumber(maskedScore, 3) : "—"}
                </strong>
              </div>
            </div>
            <p className="text-[11.5px] text-[var(--text-secondary)] m-0 leading-relaxed">
              {isMasked
                ? `Column ${col} > Row ${row}, so causal masking sets this cell to −∞ (0% after softmax).`
                : `Passes into softmax over row ${row} to compute the final attention share.`}
            </p>
          </div>

          {/* Step 3: Row Softmax & Value Blend */}
          <div
            data-anim="stage3"
            className="p-3.5 rounded-xl bg-[var(--bg-secondary)] border border-[var(--border-default)] flex flex-col justify-between gap-2"
          >
            <span className="text-[11px] font-semibold uppercase tracking-wide text-[var(--text-muted)]">
              3. Row {row} Softmax → Value Blend
            </span>
            <div className="max-h-[195px] overflow-y-auto pr-1 space-y-1">
              {rowProbs.map((w, j) => {
                const isTarget = j === col;
                const pct = w !== null ? Math.round(w * 100) : 0;
                return (
                  <div
                    key={j}
                    data-anim="probbar"
                    className={`px-2 py-1 rounded flex items-center gap-2 font-mono text-[10.5px] ${
                      isTarget
                        ? "bg-[var(--accent-soft)] ring-1 ring-[var(--accent)] font-semibold"
                        : "bg-[var(--bg-card)]/70"
                    }`}
                  >
                    <span className="w-12 truncate text-[var(--text-primary)]">{displayToken(colTokens[j] ?? `#${j}`)}</span>
                    <div className="flex-1 h-2 rounded bg-[var(--bg-secondary)] overflow-hidden">
                      <div
                        style={{
                          width: `${Math.max(w && w > 0 ? 3 : 0, pct)}%`,
                          height: "100%",
                          backgroundColor: isTarget ? "var(--accent)" : "#7C3AED",
                        }}
                      />
                    </div>
                    <span className="w-11 text-right text-[var(--text-primary)]">
                      {w !== null ? percent(w) : "mask"}
                    </span>
                  </div>
                );
              })}
            </div>
            <p className="text-[11.5px] text-[var(--text-secondary)] m-0 leading-relaxed">
              Output[{row}] adds{" "}
              <strong className="font-mono text-[var(--text-primary)]">
                {prob !== null ? percent(prob) : "0%"} × v[{col}]
              </strong>{" "}
              into token “{displayToken(qToken)}”.
            </p>
          </div>
        </div>

        {/* Live Dimension Detail Bar */}
        <div className="px-3.5 py-2.5 rounded-xl bg-[var(--bg-secondary)] border border-[var(--border-default)] flex flex-wrap items-center justify-between gap-2 font-mono text-[12px]">
          <span className="text-[var(--text-secondary)]">
            Dimension <strong className="text-[var(--text-primary)]">d{safeDim}</strong>:
          </span>
          <span className="text-[var(--text-primary)]">
            q={shortNumber(qVal, 3)} × k={shortNumber(kVal, 3)} = {shortNumber(prodVal, 3)} · Value contrib:{" "}
            {prob !== null ? `${shortNumber(prob * vVal, 4)}` : "0 (masked)"}
          </span>
        </div>
      </div>
    </div>
  );

  if (typeof document === "undefined") return modal;
  return createPortal(modal, document.body);
}

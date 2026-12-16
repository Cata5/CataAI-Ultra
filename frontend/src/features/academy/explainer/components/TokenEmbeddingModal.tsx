"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import gsap from "gsap";
import katex from "katex";
import "katex/dist/katex.min.css";
import type { ExplainerPayload } from "../types";
import { displayToken, shortNumber } from "../format";
import styles from "../explainer.module.css";

interface TokenEmbeddingModalProps {
  payload: ExplainerPayload;
  tokenIndex: number;
  reducedMotion: boolean;
  onClose: () => void;
}

function stripeColor(value: number, maxAbs: number): string {
  const norm = maxAbs > 0 ? Math.min(1, Math.abs(value) / maxAbs) : 0;
  const alpha = 0.2 + Math.pow(norm, 0.7) * 0.8;
  return value >= 0
    ? `rgba(37, 99, 235, ${alpha.toFixed(3)})`
    : `rgba(220, 38, 38, ${alpha.toFixed(3)})`;
}

export function TokenEmbeddingModal({
  payload,
  tokenIndex,
  reducedMotion,
  onClose,
}: TokenEmbeddingModalProps) {
  const rootRef = useRef<HTMLDivElement | null>(null);
  const [playCount, setPlayCount] = useState(0);
  const [selectedDim, setSelectedDim] = useState<number>(0);

  const tokenText = payload.tokenizer.token_text[tokenIndex] ?? `#${tokenIndex}`;
  const tokenId = payload.tokens.ids[tokenIndex] ?? tokenIndex;
  const vocabSize = payload.tokenizer.vocab_size;
  const dims = payload.embeddings.token.dims;
  const isAdditive = payload.embeddings.position_is_additive;
  const posKind = payload.embeddings.position_kind;
  const isEncDec = Boolean(payload.layer?.attention_streams);

  const tokVec = payload.embeddings.token.rows[tokenIndex] ?? [];
  const posVec = isAdditive ? (payload.embeddings.position?.rows[tokenIndex] ?? []) : [];
  const outVec = payload.embeddings.input.rows[tokenIndex] ?? tokVec;

  const sampledCount = tokVec.length;
  const stride = sampledCount > 0 ? Math.max(1, Math.ceil(dims / sampledCount)) : 1;

  // Normalize each vector independently so large raw W_E scales never wash out normalized outputs!
  const tokMax = useMemo(
    () => Math.max(1e-6, ...tokVec.map((v) => Math.abs(v))),
    [tokVec],
  );
  const posMax = useMemo(
    () => Math.max(1e-6, ...posVec.map((v) => Math.abs(v))),
    [posVec],
  );
  const outMax = useMemo(
    () => Math.max(1e-6, ...outVec.map((v) => Math.abs(v))),
    [outVec],
  );

  const equationLatex = isAdditive
    ? String.raw`h_{${tokenIndex}}^{(0)} = W_E[${tokenId}] + W_P[${tokenIndex}] \in \mathbb{R}^{${dims}}, \qquad \text{opacity}(k) = \frac{|h_k|}{\max_j |h_j|}`
    : isEncDec
      ? String.raw`e = W_E[${tokenId}] \in \mathbb{R}^{${dims}} \;\xrightarrow{\text{6 Enc blocks + RMSNorm}}\; H_{\text{enc}}[${tokenIndex}], \qquad \text{opacity}(k) = \frac{|v_k|}{\max_j |v_j|}`
      : String.raw`h_{${tokenIndex}}^{(0)} = W_E[${tokenId}] \in \mathbb{R}^{${dims}} \;\;(\text{no } W_P\text{; RoPE rotates } Q, K), \qquad \text{opacity}(k) = \frac{|h_k|}{\max_j |h_j|}`;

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
      tl.fromTo("[data-anim='formula']", { opacity: 0, y: 8 }, { opacity: 1, y: 0, duration: 0.28 })
        .fromTo("[data-anim='stage1']", { opacity: 0, y: 10 }, { opacity: 1, y: 0, duration: 0.3 }, "-=0.1")
        .fromTo("[data-anim='matrixrow']", { opacity: 0, x: -8 }, { opacity: 1, x: 0, duration: 0.25, stagger: 0.06 }, "-=0.15")
        .fromTo("[data-anim='stage2']", { opacity: 0, y: 10 }, { opacity: 1, y: 0, duration: 0.3 }, "-=0.1")
        .fromTo(
          "[data-anim='dimbar']",
          { scaleX: 0, opacity: 0, transformOrigin: "left center" },
          { scaleX: 1, opacity: 1, duration: 0.28, stagger: 0.012 },
          "-=0.15",
        )
        .fromTo("[data-anim='stage3']", { opacity: 0, y: 10 }, { opacity: 1, y: 0, duration: 0.3 }, "-=0.15")
        .fromTo(
          "[data-anim='finalline']",
          { scaleX: 0, opacity: 0, transformOrigin: "left center" },
          { scaleX: 1, opacity: 1, duration: 0.3, stagger: 0.008 },
          "-=0.18",
        );
    }, root);

    return () => ctx.revert();
  }, [playCount, tokenIndex, reducedMotion]);

  const safeDim = Math.min(Math.max(0, selectedDim), Math.max(0, sampledCount - 1));
  const realDimIndex = safeDim * stride;
  const activeTokVal = tokVec[safeDim] ?? 0;
  const activePosVal = posVec[safeDim] ?? 0;
  const activeOutVal = outVec[safeDim] ?? 0;
  const activePct = Math.round((Math.abs(activeOutVal) / outMax) * 100);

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
        aria-label={`Token to embedding animation for ${displayToken(tokenText)}`}
      >
        <header className={styles.textbookHeader}>
          <div>
            <h3>How “{displayToken(tokenText)}” becomes those embedding lines</h3>
            <p className="text-[12px] text-[var(--text-secondary)] mt-0.5 m-0">
              Position {tokenIndex} · Token ID #{tokenId} · Full vector: {dims} dimensions (showing {sampledCount} sampled stripes, stride {stride})
            </p>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={() => setPlayCount((c) => c + 1)}
            >
              Replay
            </button>
            <button
              type="button"
              className={styles.iconButton}
              onClick={onClose}
              aria-label="Close embedding animation"
            >
              ✕
            </button>
          </div>
        </header>

        {/* Exact KaTeX Formula Box */}
        <div data-anim="formula" className={styles.textbookFormula}>
          <span className={styles.textbookFormulaLabel}>Exact Transformation Formula</span>
          {formulaHtml ? (
            <div className={styles.textbookEquation} dangerouslySetInnerHTML={{ __html: formulaHtml }} />
          ) : (
            <code className={styles.textbookEquation}>{equationLatex}</code>
          )}
          <span className={styles.textbookSymbols}>
            Each horizontal stripe in the Embedding band is 1 dimension (sampled every {stride} dims from {dims} total).{" "}
            <strong style={{ color: "#2563EB" }}>Blue = positive (+)</strong>,{" "}
            <strong style={{ color: "#DC2626" }}>Red = negative (−)</strong>,{" "}
            <strong>Opacity = |value| / max|value|</strong>.
          </span>
        </div>

        {/* 3-Column Detailed Pipeline */}
        <div className="grid grid-cols-1 md:grid-cols-[1.05fr_1.45fr_0.95fr] gap-3 items-stretch">
          {/* Step 1: Matrix Row Lookup */}
          <div
            data-anim="stage1"
            className="p-3.5 rounded-xl bg-[var(--bg-secondary)] border border-[var(--border-default)] flex flex-col justify-between gap-2.5"
          >
            <span className="text-[11px] font-semibold uppercase tracking-wide text-[var(--text-muted)]">
              1. Matrix Row Lookup (W_E)
            </span>

            <div className="space-y-1.5 font-mono text-[11px]">
              <div className="text-[11px] text-[var(--text-secondary)]">
                Token <strong className="text-[var(--text-primary)]">“{displayToken(tokenText)}”</strong> → ID{" "}
                <strong className="text-[var(--accent)]">#{tokenId}</strong>
              </div>
              <div className="rounded-lg border border-[var(--border-default)] bg-[var(--bg-card)] overflow-hidden">
                <div data-anim="matrixrow" className="px-2.5 py-1.5 text-[var(--text-muted)] opacity-55 border-b border-[var(--border-subtle)] flex justify-between">
                  <span>row #{Math.max(0, tokenId - 1)}</span>
                  <span>[ …, …, … ]</span>
                </div>
                <div data-anim="matrixrow" className="px-2.5 py-2 bg-[var(--accent-soft)] text-[var(--text-primary)] font-semibold border-b border-[var(--border-subtle)] flex justify-between">
                  <span>row #{tokenId} ◀</span>
                  <span>[{tokVec.slice(0, 2).map((v) => v.toFixed(1)).join(", ")}, …]</span>
                </div>
                <div data-anim="matrixrow" className="px-2.5 py-1.5 text-[var(--text-muted)] opacity-55 flex justify-between">
                  <span>row #{Math.min(vocabSize - 1, tokenId + 1)}</span>
                  <span>[ …, …, … ]</span>
                </div>
              </div>
            </div>

            <p className="text-[11.5px] text-[var(--text-secondary)] m-0 leading-relaxed">
              <strong>W_E</strong> is a {vocabSize.toLocaleString()} × {dims} lookup table. Row #{tokenId} pulls out {dims} learned floats (no matrix multiply — just indexing).
            </p>
          </div>

          {/* Step 2: All Sampled Dimensions Bar Chart */}
          <div
            data-anim="stage2"
            className="p-3.5 rounded-xl bg-[var(--bg-secondary)] border border-[var(--border-default)] flex flex-col justify-between gap-2"
          >
            <div className="flex items-center justify-between gap-2">
              <span className="text-[11px] font-semibold uppercase tracking-wide text-[var(--text-muted)]">
                2. Real Floats → Bars ({sampledCount} of {dims} dims)
              </span>
              <span className="text-[10.5px] font-mono text-[var(--text-muted)]">hover / click</span>
            </div>

            <div className="max-h-[190px] overflow-y-auto pr-1 space-y-1">
              {tokVec.map((val, idx) => {
                const isSel = idx === safeDim;
                const widthPct = Math.max(4, Math.round((Math.abs(val) / tokMax) * 100));
                return (
                  <button
                    key={idx}
                    type="button"
                    data-anim="dimbar"
                    onMouseEnter={() => setSelectedDim(idx)}
                    onClick={() => setSelectedDim(idx)}
                    className={`w-full px-2 py-0.5 rounded flex items-center gap-2 font-mono text-[10.5px] text-left transition-colors ${
                      isSel
                        ? "bg-[var(--bg-card)] ring-1 ring-[var(--border-strong)]"
                        : "hover:bg-[var(--bg-card)]/60"
                    }`}
                  >
                    <span className="w-9 shrink-0 text-[var(--text-muted)]">d{idx * stride}</span>
                    <div className="flex-1 h-2 rounded bg-[var(--bg-card)] overflow-hidden">
                      <div
                        style={{
                          width: `${widthPct}%`,
                          height: "100%",
                          backgroundColor: stripeColor(val, tokMax),
                        }}
                      />
                    </div>
                    <span
                      className="w-16 text-right shrink-0 font-semibold"
                      style={{ color: val >= 0 ? "#2563EB" : "#DC2626" }}
                    >
                      {val >= 0 ? "+" : ""}
                      {val.toFixed(3)}
                    </span>
                  </button>
                );
              })}
            </div>

            <p className="text-[11.5px] text-[var(--text-secondary)] m-0 leading-relaxed">
              Each row is one real dimension of row #{tokenId}. Scroll to inspect all {sampledCount} sampled dimensions.
            </p>
          </div>

          {/* Step 3: Side-by-Side Stripes -> Final Band */}
          <div
            data-anim="stage3"
            className="p-3.5 rounded-xl bg-[var(--bg-secondary)] border border-[var(--border-default)] flex flex-col justify-between gap-2"
          >
            <span className="text-[11px] font-semibold uppercase tracking-wide text-[var(--text-muted)]">
              3. Stripes in Band
            </span>

            <div className="flex items-center justify-center gap-2.5 py-1">
              {/* Raw W_E stripes */}
              <div className="flex flex-col items-center gap-1">
                <span className="text-[10px] font-mono text-[var(--text-muted)]">W_E</span>
                <div className="w-9 p-1 rounded-md bg-[var(--bg-card)] border border-[var(--border-default)] flex flex-col gap-[1px]">
                  {tokVec.slice(0, 48).map((val, idx) => (
                    <div
                      key={idx}
                      onMouseEnter={() => setSelectedDim(idx)}
                      style={{
                        height: 3,
                        width: "100%",
                        backgroundColor: stripeColor(val, tokMax),
                        outline: idx === safeDim ? "1px solid var(--text-primary)" : undefined,
                      }}
                    />
                  ))}
                </div>
              </div>

              {isAdditive && posVec.length > 0 ? (
                <>
                  <span className="font-mono text-xs text-[var(--text-muted)]">+</span>
                  <div className="flex flex-col items-center gap-1">
                    <span className="text-[10px] font-mono text-[var(--text-muted)]">W_P[{tokenIndex}]</span>
                    <div className="w-9 p-1 rounded-md bg-[var(--bg-card)] border border-[var(--border-default)] flex flex-col gap-[1px]">
                      {posVec.slice(0, 48).map((val, idx) => (
                        <div
                          key={idx}
                          onMouseEnter={() => setSelectedDim(idx)}
                          style={{
                            height: 3,
                            width: "100%",
                            backgroundColor: stripeColor(val, posMax),
                            outline: idx === safeDim ? "1px solid var(--text-primary)" : undefined,
                          }}
                        />
                      ))}
                    </div>
                  </div>
                  <span className="font-mono text-xs text-[var(--text-muted)]">=</span>
                </>
              ) : (
                <span className="font-mono text-xs text-[var(--text-muted)]">→</span>
              )}

              {/* Final Output Band (normalized by its own outMax so it's NEVER blank!) */}
              <div className="flex flex-col items-center gap-1">
                <span className="text-[10px] font-mono font-semibold text-[var(--text-primary)]">
                  {isEncDec ? "H_enc" : "Band"}
                </span>
                <div className="w-10 p-1 rounded-md bg-[var(--bg-card)] border border-[var(--border-strong)] flex flex-col gap-[1px]">
                  {outVec.slice(0, 48).map((val, idx) => (
                    <div
                      key={idx}
                      data-anim="finalline"
                      onMouseEnter={() => setSelectedDim(idx)}
                      style={{
                        height: 3,
                        width: "100%",
                        backgroundColor: stripeColor(val, outMax),
                        outline: idx === safeDim ? "1px solid var(--text-primary)" : undefined,
                      }}
                    />
                  ))}
                </div>
              </div>
            </div>

            <p className="text-[11.5px] text-[var(--text-secondary)] m-0 leading-relaxed">
              {isAdditive
                ? `W_E[#${tokenId}] + W_P[${tokenIndex}] forms the exact band drawn in the Embedding column.`
                : isEncDec
                  ? `Raw W_E (max ${shortNumber(tokMax, 1)}) passes through 6 Encoder blocks + RMSNorm to form H_enc (max ${shortNumber(outMax, 2)}).`
                  : `No W_P added (${posKind}) — W_E[#${tokenId}] becomes the band directly.`}
            </p>
          </div>
        </div>

        {/* Live Concrete Calculation Bar for Selected Dimension */}
        <div className="px-3.5 py-2.5 rounded-xl bg-[var(--bg-secondary)] border border-[var(--border-default)] flex flex-wrap items-center justify-between gap-2 font-mono text-[12px]">
          <span className="text-[var(--text-secondary)]">
            Dimension <strong className="text-[var(--text-primary)]">d{realDimIndex}</strong> calculation:
          </span>
          <span className="text-[var(--text-primary)]">
            {isAdditive
              ? `${shortNumber(activeTokVal, 3)} + ${shortNumber(activePosVal, 3)} = ${shortNumber(activeOutVal, 3)}  →  ${activePct}% intensity (${activeOutVal >= 0 ? "blue +" : "red −"})`
              : isEncDec
                ? `W_E=${shortNumber(activeTokVal, 3)} → H_enc=${shortNumber(activeOutVal, 3)}  →  ${activePct}% intensity (${activeOutVal >= 0 ? "blue +" : "red −"})`
                : `W_E[${tokenId}][${realDimIndex}] = ${shortNumber(activeOutVal, 3)}  →  ${activePct}% intensity (${activeOutVal >= 0 ? "blue +" : "red −"})`}
          </span>
        </div>
      </div>
    </div>
  );

  if (typeof document === "undefined") return modal;
  return createPortal(modal, document.body);
}

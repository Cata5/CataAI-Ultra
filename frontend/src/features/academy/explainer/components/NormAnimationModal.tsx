"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import gsap from "gsap";
import katex from "katex";
import "katex/dist/katex.min.css";
import type { LayerDetail, ModelDescription } from "../types";
import { displayToken, shortNumber } from "../format";
import styles from "../explainer.module.css";

interface NormAnimationModalProps {
  layer: LayerDetail;
  model: ModelDescription | null;
  tokenIndex: number;
  tokenText: string;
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

function vectorStats(vec: number[]) {
  if (!vec.length) return { mean: 0, std: 0, rms: 0, maxAbs: 1e-6, l2: 0 };
  const n = vec.length;
  let sum = 0;
  let sumSq = 0;
  let maxAbs = 1e-6;
  for (const v of vec) {
    sum += v;
    sumSq += v * v;
    if (Math.abs(v) > maxAbs) maxAbs = Math.abs(v);
  }
  const mean = sum / n;
  let varSum = 0;
  for (const v of vec) {
    const d = v - mean;
    varSum += d * d;
  }
  const std = Math.sqrt(varSum / n);
  const rms = Math.sqrt(sumSq / n);
  const l2 = Math.sqrt(sumSq);
  return { mean, std, rms, maxAbs, l2 };
}

export function NormAnimationModal({
  layer,
  model,
  tokenIndex,
  tokenText,
  reducedMotion,
  onClose,
}: NormAnimationModalProps) {
  const rootRef = useRef<HTMLDivElement | null>(null);
  const [playCount, setPlayCount] = useState(0);
  const [selectedDim, setSelectedDim] = useState<number>(0);

  const isRms = Boolean(model?.norm_type?.toLowerCase().includes("rms"));
  const dims = layer.norm1?.dims ?? model?.d_model ?? 0;
  const inVec = layer.input?.rows[tokenIndex] ?? [];
  const outVec = layer.norm1?.rows[tokenIndex] ?? [];
  const sampledCount = outVec.length;
  const stride = sampledCount > 0 && dims > 0 ? Math.max(1, Math.ceil(dims / sampledCount)) : 1;

  const inStats = useMemo(() => vectorStats(inVec), [inVec]);
  const outStats = useMemo(() => vectorStats(outVec), [outVec]);

  const equationLatex = isRms
    ? String.raw`\operatorname{RMSNorm}(x) = \gamma \odot \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2 + \varepsilon}}, \qquad \operatorname{RMS}(x) \approx ${inStats.rms.toFixed(3)}`
    : String.raw`\operatorname{LayerNorm}(x) = \gamma \odot \frac{x - \mu}{\sqrt{\sigma^2 + \varepsilon}} + \beta, \qquad \mu \approx ${inStats.mean.toFixed(3)},\;\; \sigma \approx ${inStats.std.toFixed(3)}`;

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
        .fromTo("[data-anim='statrow']", { opacity: 0, x: -8 }, { opacity: 1, x: 0, duration: 0.24, stagger: 0.05 }, "-=0.15")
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
  const xVal = inVec[safeDim] ?? 0;
  const yVal = outVec[safeDim] ?? 0;
  const standardized = isRms
    ? xVal / Math.max(1e-6, inStats.rms)
    : (xVal - inStats.mean) / Math.max(1e-6, inStats.std);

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
        aria-label={`Normalization animation for ${displayToken(tokenText)}`}
      >
        <header className={styles.textbookHeader}>
          <div>
            <h3>
              {isRms ? "RMSNorm" : "LayerNorm"} on “{displayToken(tokenText)}” (Layer {layer.index ?? 0})
            </h3>
            <p className="text-[12px] text-[var(--text-secondary)] mt-0.5 m-0">
              Position {tokenIndex} · {model?.norm_type ?? "Norm"} · {layer.pre_norm ? "Pre-Norm" : "Post-Norm"} · {dims}-d vector ({sampledCount} sampled stripes)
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
              aria-label="Close normalization animation"
            >
              ✕
            </button>
          </div>
        </header>

        {/* Exact KaTeX Formula Box */}
        <div data-anim="formula" className={styles.textbookFormula}>
          <span className={styles.textbookFormulaLabel}>
            {isRms ? "RMSNorm Formula (no mean-centering, no bias β)" : "LayerNorm Formula (zero mean, unit variance + γ, β)"}
          </span>
          {formulaHtml ? (
            <div className={styles.textbookEquation} dangerouslySetInnerHTML={{ __html: formulaHtml }} />
          ) : (
            <code className={styles.textbookEquation}>{equationLatex}</code>
          )}
          <span className={styles.textbookSymbols}>
            {isRms
              ? "Divides every dimension by the vector's root-mean-square RMS(x), then scales by learned gain γ — keeping activations stable without computing or subtracting the mean."
              : "Subtracts the mean μ, divides by standard deviation σ, then applies learned scale γ and shift β so Attention always receives well-scaled inputs."}
          </span>
        </div>

        {/* 3-Column Detailed Pipeline */}
        <div className="grid grid-cols-1 md:grid-cols-[1.05fr_1.45fr_0.95fr] gap-3 items-stretch">
          {/* Step 1: Before vs After Vector Statistics */}
          <div
            data-anim="stage1"
            className="p-3.5 rounded-xl bg-[var(--bg-secondary)] border border-[var(--border-default)] flex flex-col justify-between gap-2.5"
          >
            <span className="text-[11px] font-semibold uppercase tracking-wide text-[var(--text-muted)]">
              1. Scale Stabilization
            </span>

            <div className="rounded-lg border border-[var(--border-default)] bg-[var(--bg-card)] overflow-hidden font-mono text-[11px]">
              <div className="grid grid-cols-3 px-2.5 py-1.5 border-b border-[var(--border-subtle)] text-[10px] text-[var(--text-muted)] uppercase">
                <span>Stat</span>
                <span className="text-right">Input x</span>
                <span className="text-right text-[var(--text-primary)]">Norm y</span>
              </div>
              <div data-anim="statrow" className="grid grid-cols-3 px-2.5 py-1.5 border-b border-[var(--border-subtle)]">
                <span className="text-[var(--text-secondary)]">Mean μ</span>
                <span className="text-right">{shortNumber(inStats.mean, 3)}</span>
                <span className="text-right font-semibold text-[var(--text-primary)]">{shortNumber(outStats.mean, 3)}</span>
              </div>
              <div data-anim="statrow" className="grid grid-cols-3 px-2.5 py-1.5 border-b border-[var(--border-subtle)]">
                <span className="text-[var(--text-secondary)]">Std σ</span>
                <span className="text-right">{shortNumber(inStats.std, 3)}</span>
                <span className="text-right font-semibold text-[var(--text-primary)]">{shortNumber(outStats.std, 3)}</span>
              </div>
              <div data-anim="statrow" className="grid grid-cols-3 px-2.5 py-1.5 border-b border-[var(--border-subtle)]">
                <span className="text-[var(--text-secondary)]">RMS</span>
                <span className="text-right">{shortNumber(inStats.rms, 3)}</span>
                <span className="text-right font-semibold text-[var(--accent)]">{shortNumber(outStats.rms, 3)}</span>
              </div>
              <div data-anim="statrow" className="grid grid-cols-3 px-2.5 py-1.5">
                <span className="text-[var(--text-secondary)]">Max |v|</span>
                <span className="text-right">{shortNumber(inStats.maxAbs, 3)}</span>
                <span className="text-right font-semibold text-[var(--text-primary)]">{shortNumber(outStats.maxAbs, 3)}</span>
              </div>
            </div>

            <p className="text-[11.5px] text-[var(--text-secondary)] m-0 leading-relaxed">
              {isRms
                ? "RMSNorm rescales the entire vector by 1 / RMS(x) and multiplies by learned γ (no β)."
                : "LayerNorm centers the vector at μ = 0 and scales spread to σ = 1 before applying γ and β."}
            </p>
          </div>

          {/* Step 2: Before vs After Per-Dimension Bars */}
          <div
            data-anim="stage2"
            className="p-3.5 rounded-xl bg-[var(--bg-secondary)] border border-[var(--border-default)] flex flex-col justify-between gap-2"
          >
            <div className="flex items-center justify-between gap-2">
              <span className="text-[11px] font-semibold uppercase tracking-wide text-[var(--text-muted)]">
                2. Input x → Norm y ({sampledCount} dims)
              </span>
              <span className="text-[10.5px] font-mono text-[var(--text-muted)]">hover / click</span>
            </div>

            <div className="max-h-[195px] overflow-y-auto pr-1 space-y-1">
              {outVec.map((val, idx) => {
                const rawVal = inVec[idx] ?? 0;
                const isSel = idx === safeDim;
                const widthPct = Math.max(4, Math.round((Math.abs(val) / outStats.maxAbs) * 100));
                return (
                  <button
                    key={idx}
                    type="button"
                    data-anim="dimbar"
                    onMouseEnter={() => setSelectedDim(idx)}
                    onClick={() => setSelectedDim(idx)}
                    className={`w-full px-2 py-0.5 rounded flex items-center gap-1.5 font-mono text-[10.5px] text-left transition-colors ${
                      isSel
                        ? "bg-[var(--bg-card)] ring-1 ring-[var(--border-strong)]"
                        : "hover:bg-[var(--bg-card)]/60"
                    }`}
                  >
                    <span className="w-8 shrink-0 text-[var(--text-muted)]">d{idx * stride}</span>
                    <span className="w-14 text-right shrink-0 text-[var(--text-muted)]">
                      {rawVal >= 0 ? "+" : ""}
                      {rawVal.toFixed(2)}
                    </span>
                    <span className="text-[var(--text-muted)]">→</span>
                    <div className="flex-1 h-2 rounded bg-[var(--bg-card)] overflow-hidden">
                      <div
                        style={{
                          width: `${widthPct}%`,
                          height: "100%",
                          backgroundColor: stripeColor(val, outStats.maxAbs),
                        }}
                      />
                    </div>
                    <span
                      className="w-14 text-right shrink-0 font-semibold"
                      style={{ color: val >= 0 ? "#2563EB" : "#DC2626" }}
                    >
                      {val >= 0 ? "+" : ""}
                      {val.toFixed(2)}
                    </span>
                  </button>
                );
              })}
            </div>

            <p className="text-[11.5px] text-[var(--text-secondary)] m-0 leading-relaxed">
              Every dimension is rescaled together so no single outlier dominates the Q·K dot products.
            </p>
          </div>

          {/* Step 3: Side-by-Side Stripes (Input x -> Norm y) */}
          <div
            data-anim="stage3"
            className="p-3.5 rounded-xl bg-[var(--bg-secondary)] border border-[var(--border-default)] flex flex-col justify-between gap-2"
          >
            <span className="text-[11px] font-semibold uppercase tracking-wide text-[var(--text-muted)]">
              3. Before → After Band
            </span>

            <div className="flex items-center justify-center gap-3 py-1">
              <div className="flex flex-col items-center gap-1">
                <span className="text-[10px] font-mono text-[var(--text-muted)]">Input x</span>
                <div className="w-9 p-1 rounded-md bg-[var(--bg-card)] border border-[var(--border-default)] flex flex-col gap-[1px]">
                  {inVec.slice(0, 48).map((val, idx) => (
                    <div
                      key={idx}
                      onMouseEnter={() => setSelectedDim(idx)}
                      style={{
                        height: 3,
                        width: "100%",
                        backgroundColor: stripeColor(val, inStats.maxAbs),
                        outline: idx === safeDim ? "1px solid var(--text-primary)" : undefined,
                      }}
                    />
                  ))}
                </div>
              </div>

              <span className="font-mono text-xs text-[var(--text-muted)]">→</span>

              <div className="flex flex-col items-center gap-1">
                <span className="text-[10px] font-mono font-semibold text-[var(--text-primary)]">Norm y</span>
                <div className="w-10 p-1 rounded-md bg-[var(--bg-card)] border border-[var(--border-strong)] flex flex-col gap-[1px]">
                  {outVec.slice(0, 48).map((val, idx) => (
                    <div
                      key={idx}
                      data-anim="finalline"
                      onMouseEnter={() => setSelectedDim(idx)}
                      style={{
                        height: 3,
                        width: "100%",
                        backgroundColor: stripeColor(val, outStats.maxAbs),
                        outline: idx === safeDim ? "1px solid var(--text-primary)" : undefined,
                      }}
                    />
                  ))}
                </div>
              </div>
            </div>

            <p className="text-[11.5px] text-[var(--text-secondary)] m-0 leading-relaxed">
              Same {dims} dimensions, stabilized magnitude — ready to enter Q · K · V projections.
            </p>
          </div>
        </div>

        {/* Live Concrete Calculation Bar */}
        <div className="px-3.5 py-2.5 rounded-xl bg-[var(--bg-secondary)] border border-[var(--border-default)] flex flex-wrap items-center justify-between gap-2 font-mono text-[12px]">
          <span className="text-[var(--text-secondary)]">
            Dimension <strong className="text-[var(--text-primary)]">d{realDimIndex}</strong> calculation:
          </span>
          <span className="text-[var(--text-primary)]">
            {isRms
              ? `${shortNumber(xVal, 3)} / ${shortNumber(inStats.rms, 3)} = ${shortNumber(standardized, 3)}  →  × γ = ${shortNumber(yVal, 3)}`
              : `(${shortNumber(xVal, 3)} − ${shortNumber(inStats.mean, 3)}) / ${shortNumber(inStats.std, 3)} = ${shortNumber(standardized, 3)}  →  × γ + β = ${shortNumber(yVal, 3)}`}
          </span>
        </div>
      </div>
    </div>
  );

  if (typeof document === "undefined") return modal;
  return createPortal(modal, document.body);
}

"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import gsap from "gsap";
import katex from "katex";
import "katex/dist/katex.min.css";
import type { MlpDetail } from "../types";
import { displayToken, shortNumber } from "../format";
import styles from "../explainer.module.css";

interface MlpAnimationModalProps {
  mlp: MlpDetail;
  tokenIndex: number;
  tokenText: string;
  reducedMotion: boolean;
  onClose: () => void;
}

function stripeColor(value: number, maxAbs: number): string {
  const norm = maxAbs > 0 ? Math.min(1, Math.abs(value) / maxAbs) : 0;
  const alpha = 0.22 + Math.pow(norm, 0.7) * 0.78;
  return value >= 0
    ? `rgba(37, 99, 235, ${alpha.toFixed(3)})`
    : `rgba(220, 38, 38, ${alpha.toFixed(3)})`;
}

function gelu(x: number): number {
  return 0.5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x * x * x)));
}

function silu(x: number): number {
  return x / (1 + Math.exp(-x));
}

export function MlpAnimationModal({
  mlp,
  tokenIndex,
  tokenText,
  reducedMotion,
  onClose,
}: MlpAnimationModalProps) {
  const rootRef = useRef<HTMLDivElement | null>(null);
  const [playCount, setPlayCount] = useState(0);
  const [selectedDim, setSelectedDim] = useState(0);

  const isSwiglu = mlp.kind === "swiglu";
  const isGeglu = mlp.kind === "geglu";
  const isGated = isSwiglu || isGeglu;

  const inVec = mlp.input?.rows[tokenIndex] ?? [];
  const gateVec = mlp.gate?.rows[tokenIndex] ?? [];
  const upVec = mlp.up?.rows[tokenIndex] ?? [];
  const expVec = mlp.expanded?.rows[tokenIndex] ?? [];
  const outVec = mlp.output?.rows[tokenIndex] ?? [];

  const hiddenDims = mlp.expanded?.dims ?? expVec.length;
  const inDims = mlp.input?.dims ?? inVec.length;
  const sampledCount = expVec.length;
  const stride = sampledCount > 0 ? Math.max(1, Math.ceil(hiddenDims / sampledCount)) : 1;

  const expMax = useMemo(() => Math.max(1e-6, ...expVec.map((v) => Math.abs(v))), [expVec]);
  const gateMax = useMemo(() => Math.max(1e-6, ...gateVec.map((v) => Math.abs(v))), [gateVec]);
  const upMax = useMemo(() => Math.max(1e-6, ...upVec.map((v) => Math.abs(v))), [upVec]);
  const outMax = useMemo(() => Math.max(1e-6, ...outVec.map((v) => Math.abs(v))), [outVec]);

  const equationLatex = isSwiglu
    ? String.raw`\operatorname{SwiGLU}(x) = \bigl(\operatorname{SiLU}(x W_{\text{gate}}) \odot (x W_{\text{up}})\bigr) W_{\text{down}}, \qquad \mathbb{R}^{${inDims}} \to \mathbb{R}^{${hiddenDims}} \to \mathbb{R}^{${inDims}}`
    : isGeglu
      ? String.raw`\operatorname{GeGLU}(x) = \bigl(\operatorname{GELU}(x W_{i0}) \odot (x W_{i1})\bigr) W_o, \qquad \mathbb{R}^{${inDims}} \to \mathbb{R}^{${hiddenDims}} \to \mathbb{R}^{${inDims}}`
      : String.raw`\operatorname{MLP}(x) = \operatorname{GELU}(x W_{\text{fc}} + b_1) W_{\text{proj}} + b_2, \qquad \mathbb{R}^{${inDims}} \to \mathbb{R}^{${hiddenDims}} \to \mathbb{R}^{${inDims}}`;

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

  // Build SVG path for activation curve over [-4, 4]
  const curvePath = useMemo(() => {
    const fn = isSwiglu ? silu : gelu;
    const pts: string[] = [];
    for (let i = 0; i <= 40; i += 1) {
      const x = -4 + (i / 40) * 8;
      const y = fn(x);
      const px = 12 + ((x + 4) / 8) * 156;
      const py = 104 - (y / 4.2) * 84;
      pts.push(`${i === 0 ? "M" : "L"}${px.toFixed(1)},${py.toFixed(1)}`);
    }
    return pts.join(" ");
  }, [isSwiglu]);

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
        .fromTo("[data-anim='stage2']", { opacity: 0, y: 10 }, { opacity: 1, y: 0, duration: 0.28 }, "-=0.12")
        .fromTo("[data-anim='dimbar']", { scaleX: 0, opacity: 0, transformOrigin: "left center" }, { scaleX: 1, opacity: 1, duration: 0.25, stagger: 0.012 }, "-=0.15")
        .fromTo("[data-anim='stage3']", { opacity: 0, y: 10 }, { opacity: 1, y: 0, duration: 0.28 }, "-=0.12")
        .fromTo("[data-anim='finalline']", { scaleX: 0, opacity: 0, transformOrigin: "left center" }, { scaleX: 1, opacity: 1, duration: 0.28, stagger: 0.008 }, "-=0.15");
    }, root);
    return () => ctx.revert();
  }, [playCount, tokenIndex, reducedMotion]);

  const safeDim = Math.min(Math.max(0, selectedDim), Math.max(0, sampledCount - 1));
  const gVal = gateVec[safeDim] ?? 0;
  const uVal = upVec[safeDim] ?? 0;
  const eVal = expVec[safeDim] ?? 0;
  const oVal = outVec[Math.min(safeDim, Math.max(0, outVec.length - 1))] ?? 0;

  // Plot the active dimension's value on the activation curve
  const plotXRaw = Math.max(-4, Math.min(4, isGated ? gVal : eVal));
  const plotYRaw = (isSwiglu ? silu : gelu)(plotXRaw);
  const dotX = 12 + ((plotXRaw + 4) / 8) * 156;
  const dotY = 104 - (plotYRaw / 4.2) * 84;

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
        aria-label={`MLP feed-forward animation for ${displayToken(tokenText)}`}
      >
        <header className={styles.textbookHeader}>
          <div>
            <h3>
              {isSwiglu ? "SwiGLU" : isGeglu ? "GeGLU" : "GELU"} Feed-Forward on “{displayToken(tokenText)}”
            </h3>
            <p className="text-[12px] text-[var(--text-secondary)] mt-0.5 m-0">
              Position {tokenIndex} · {inDims}-d → {hiddenDims}-d ({isGated ? "2-branch Gate ⊙ Up" : "1-branch expansion"}) → {inDims}-d
            </p>
          </div>
          <div className="flex items-center gap-2">
            <button type="button" className="btn btn-secondary btn-sm" onClick={() => setPlayCount((c) => c + 1)}>
              Replay
            </button>
            <button type="button" className={styles.iconButton} onClick={onClose} aria-label="Close MLP animation">
              ✕
            </button>
          </div>
        </header>

        <div data-anim="formula" className={styles.textbookFormula}>
          <span className={styles.textbookFormulaLabel}>Exact MLP Formula</span>
          {formulaHtml ? (
            <div className={styles.textbookEquation} dangerouslySetInnerHTML={{ __html: formulaHtml }} />
          ) : (
            <code className={styles.textbookEquation}>{equationLatex}</code>
          )}
        </div>

        <div className="grid grid-cols-1 md:grid-cols-[1fr_1.45fr_0.95fr] gap-3 items-stretch">
          {/* Step 1: Activation Function Curve */}
          <div
            data-anim="stage1"
            className="p-3.5 rounded-xl bg-[var(--bg-secondary)] border border-[var(--border-default)] flex flex-col justify-between gap-2"
          >
            <span className="text-[11px] font-semibold uppercase tracking-wide text-[var(--text-muted)]">
              1. {isSwiglu ? "SiLU(z)" : "GELU(z)"} Non-Linearity
            </span>
            <div className="flex flex-col items-center">
              <svg width="180" height="128" viewBox="0 0 180 128" aria-label="Activation function curve">
                <line x1="12" y1="104" x2="168" y2="104" stroke="var(--border-strong)" />
                <line x1="90" y1="14" x2="90" y2="116" stroke="var(--border-strong)" />
                <path d={curvePath} fill="none" stroke="#F59E0B" strokeWidth="2.5" />
                <circle cx={dotX} cy={dotY} r="4.5" fill="#2563EB" stroke="var(--bg-card)" strokeWidth="1.5" />
              </svg>
              <span className="font-mono text-[10.5px] text-[var(--text-secondary)]">
                Negative z → suppressed · Positive z → passes
              </span>
            </div>
            <p className="text-[11.5px] text-[var(--text-secondary)] m-0 leading-relaxed">
              {isGated
                ? `In ${isSwiglu ? "SwiGLU" : "GeGLU"}, the activated Gate branch acts like a valve that multiplies the Up branch elementwise.`
                : "GELU smoothly gates each expanded neuron before projecting back down to model width."}
            </p>
          </div>

          {/* Step 2: Interactive Gating / Hidden Dimensions */}
          <div
            data-anim="stage2"
            className="p-3.5 rounded-xl bg-[var(--bg-secondary)] border border-[var(--border-default)] flex flex-col justify-between gap-2"
          >
            <span className="text-[11px] font-semibold uppercase tracking-wide text-[var(--text-muted)]">
              2. {isGated ? "Gate ⊙ Up → Hidden" : "Hidden Activations"} ({sampledCount} of {hiddenDims} dims)
            </span>
            <div className="max-h-[195px] overflow-y-auto pr-1 space-y-1 font-mono text-[10.5px]">
              {expVec.map((val, idx) => {
                const isSel = idx === safeDim;
                const widthPct = Math.max(4, Math.round((Math.abs(val) / expMax) * 100));
                return (
                  <button
                    key={idx}
                    type="button"
                    data-anim="dimbar"
                    onMouseEnter={() => setSelectedDim(idx)}
                    onClick={() => setSelectedDim(idx)}
                    className={`w-full px-2 py-0.5 rounded flex items-center gap-1.5 text-left ${
                      isSel ? "bg-[var(--bg-card)] ring-1 ring-[var(--border-strong)]" : "hover:bg-[var(--bg-card)]/60"
                    }`}
                  >
                    <span className="w-9 shrink-0 text-[var(--text-muted)]">d{idx * stride}</span>
                    {isGated ? (
                      <span className="w-24 shrink-0 text-[10px] text-[var(--text-muted)] truncate">
                        {(gateVec[idx] ?? 0).toFixed(2)}×{(upVec[idx] ?? 0).toFixed(2)}
                      </span>
                    ) : null}
                    <div className="flex-1 h-2 rounded bg-[var(--bg-card)] overflow-hidden">
                      <div style={{ width: `${widthPct}%`, height: "100%", backgroundColor: stripeColor(val, expMax) }} />
                    </div>
                    <span className="w-14 text-right shrink-0 font-semibold" style={{ color: val >= 0 ? "#2563EB" : "#DC2626" }}>
                      {val >= 0 ? "+" : ""}
                      {val.toFixed(2)}
                    </span>
                  </button>
                );
              })}
            </div>
            <p className="text-[11.5px] text-[var(--text-secondary)] m-0 leading-relaxed">
              Hover any hidden neuron to see how it is gated and projected into the MLP output.
            </p>
          </div>

          {/* Step 3: Branch Bands */}
          <div
            data-anim="stage3"
            className="p-3.5 rounded-xl bg-[var(--bg-secondary)] border border-[var(--border-default)] flex flex-col justify-between gap-2"
          >
            <span className="text-[11px] font-semibold uppercase tracking-wide text-[var(--text-muted)]">
              3. Branch Stripes → Output
            </span>
            <div className="flex items-center justify-center gap-2 py-1">
              {isGated && gateVec.length > 0 && upVec.length > 0 ? (
                <>
                  <div className="flex flex-col items-center gap-1">
                    <span className="text-[10px] font-mono text-[var(--text-muted)]">Gate</span>
                    <div className="w-7 p-1 rounded-md bg-[var(--bg-card)] border border-[var(--border-default)] flex flex-col gap-[1px]">
                      {gateVec.slice(0, 42).map((val, idx) => (
                        <div key={idx} onMouseEnter={() => setSelectedDim(idx)} style={{ height: 3, width: "100%", backgroundColor: stripeColor(val, gateMax), outline: idx === safeDim ? "1px solid var(--text-primary)" : undefined }} />
                      ))}
                    </div>
                  </div>
                  <span className="font-mono text-xs text-[var(--text-muted)]">⊙</span>
                  <div className="flex flex-col items-center gap-1">
                    <span className="text-[10px] font-mono text-[var(--text-muted)]">Up</span>
                    <div className="w-7 p-1 rounded-md bg-[var(--bg-card)] border border-[var(--border-default)] flex flex-col gap-[1px]">
                      {upVec.slice(0, 42).map((val, idx) => (
                        <div key={idx} onMouseEnter={() => setSelectedDim(idx)} style={{ height: 3, width: "100%", backgroundColor: stripeColor(val, upMax), outline: idx === safeDim ? "1px solid var(--text-primary)" : undefined }} />
                      ))}
                    </div>
                  </div>
                  <span className="font-mono text-xs text-[var(--text-muted)]">→</span>
                </>
              ) : (
                <>
                  <div className="flex flex-col items-center gap-1">
                    <span className="text-[10px] font-mono text-[var(--text-muted)]">GELU</span>
                    <div className="w-8 p-1 rounded-md bg-[var(--bg-card)] border border-[var(--border-default)] flex flex-col gap-[1px]">
                      {expVec.slice(0, 42).map((val, idx) => (
                        <div key={idx} onMouseEnter={() => setSelectedDim(idx)} style={{ height: 3, width: "100%", backgroundColor: stripeColor(val, expMax), outline: idx === safeDim ? "1px solid var(--text-primary)" : undefined }} />
                      ))}
                    </div>
                  </div>
                  <span className="font-mono text-xs text-[var(--text-muted)]">→</span>
                </>
              )}
              <div className="flex flex-col items-center gap-1">
                <span className="text-[10px] font-mono font-semibold text-[var(--text-primary)]">Out</span>
                <div className="w-9 p-1 rounded-md bg-[var(--bg-card)] border border-[var(--border-strong)] flex flex-col gap-[1px]">
                  {outVec.slice(0, 42).map((val, idx) => (
                    <div key={idx} data-anim="finalline" onMouseEnter={() => setSelectedDim(idx)} style={{ height: 3, width: "100%", backgroundColor: stripeColor(val, outMax), outline: idx === safeDim ? "1px solid var(--text-primary)" : undefined }} />
                  ))}
                </div>
              </div>
            </div>
            <p className="text-[11.5px] text-[var(--text-secondary)] m-0 leading-relaxed">
              Down projection compresses {hiddenDims}-d back to {inDims}-d and adds to the residual stream.
            </p>
          </div>
        </div>

        <div className="px-3.5 py-2.5 rounded-xl bg-[var(--bg-secondary)] border border-[var(--border-default)] flex flex-wrap items-center justify-between gap-2 font-mono text-[12px]">
          <span className="text-[var(--text-secondary)]">
            Hidden neuron <strong className="text-[var(--text-primary)]">d{safeDim * stride}</strong>:
          </span>
          <span className="text-[var(--text-primary)]">
            {isGated
              ? `Gate=${shortNumber(gVal, 3)} ⊙ Up=${shortNumber(uVal, 3)} = ${shortNumber(eVal, 3)} · Out=${shortNumber(oVal, 3)}`
              : `GELU(hidden)=${shortNumber(eVal, 3)} · Out=${shortNumber(oVal, 3)}`}
          </span>
        </div>
      </div>
    </div>
  );

  if (typeof document === "undefined") return modal;
  return createPortal(modal, document.body);
}

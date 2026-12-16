"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import gsap from "gsap";
import katex from "katex";
import "katex/dist/katex.min.css";
import type { AttentionDetail } from "../types";
import { displayToken, shortNumber } from "../format";
import styles from "../explainer.module.css";

interface QkvAnimationModalProps {
  attention: AttentionDetail;
  tokenIndex: number;
  tokenText: string;
  reducedMotion: boolean;
  onClose: () => void;
}

function stripeColor(value: number, maxAbs: number, hue: "q" | "k" | "v"): string {
  const norm = maxAbs > 0 ? Math.min(1, Math.abs(value) / maxAbs) : 0;
  const alpha = 0.22 + Math.pow(norm, 0.7) * 0.78;
  if (hue === "q") return `rgba(37, 99, 235, ${alpha.toFixed(3)})`;
  if (hue === "k") return `rgba(220, 38, 38, ${alpha.toFixed(3)})`;
  return `rgba(5, 150, 105, ${alpha.toFixed(3)})`;
}

export function QkvAnimationModal({
  attention,
  tokenIndex,
  tokenText,
  reducedMotion,
  onClose,
}: QkvAnimationModalProps) {
  const rootRef = useRef<HTMLDivElement | null>(null);
  const [playCount, setPlayCount] = useState(0);
  const [selectedDim, setSelectedDim] = useState(0);

  const qVec = attention.q.rows[tokenIndex] ?? [];
  const kVec = attention.k.rows[tokenIndex] ?? [];
  const vVec = attention.v.rows[tokenIndex] ?? [];
  const qPre = attention.q_pre_rope?.rows[tokenIndex] ?? null;
  const hasRope = Boolean(attention.rope && qPre && qPre.length >= 2 && qVec.length >= 2);
  const dims = qVec.length;

  const qMax = useMemo(() => Math.max(1e-6, ...qVec.map((v) => Math.abs(v))), [qVec]);
  const kMax = useMemo(() => Math.max(1e-6, ...kVec.map((v) => Math.abs(v))), [kVec]);
  const vMax = useMemo(() => Math.max(1e-6, ...vVec.map((v) => Math.abs(v))), [vVec]);

  const equationLatex = hasRope
    ? String.raw`Q = x W_Q \;\xrightarrow{\text{RoPE}(m=${tokenIndex})}\; R_{\Theta, ${tokenIndex}} Q, \qquad K = x W_K \;\xrightarrow{\text{RoPE}}\; R_{\Theta, ${tokenIndex}} K, \qquad V = x W_V`
    : String.raw`Q = x W_Q \in \mathbb{R}^{${attention.projections.q_out_features}}, \qquad K = x W_K \in \mathbb{R}^{${attention.projections.k_out_features}}, \qquad V = x W_V \in \mathbb{R}^{${attention.projections.v_out_features}}`;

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
        .fromTo("[data-anim='projbox']", { opacity: 0, scale: 0.94 }, { opacity: 1, scale: 1, duration: 0.22, stagger: 0.08 }, "-=0.15")
        .fromTo("[data-anim='stage2']", { opacity: 0, y: 10 }, { opacity: 1, y: 0, duration: 0.28 }, "-=0.1")
        .fromTo("[data-anim='stage3']", { opacity: 0, y: 10 }, { opacity: 1, y: 0, duration: 0.3 }, "-=0.1");
      if (hasRope) {
        tl.fromTo(
          "[data-anim='rope-post']",
          { opacity: 0, scale: 0.6, transformOrigin: "80px 80px" },
          { opacity: 1, scale: 1, duration: 0.45, ease: "back.out(1.4)" },
          "-=0.15",
        );
      }
    }, root);
    return () => ctx.revert();
  }, [playCount, tokenIndex, hasRope, reducedMotion]);

  const safeDim = Math.min(Math.max(0, selectedDim), Math.max(0, dims - 1));
  const pairIdx = Math.min(Math.floor(safeDim / 2) * 2, Math.max(0, dims - 2));
  const preX = qPre?.[pairIdx] ?? 0;
  const preY = qPre?.[pairIdx + 1] ?? 0;
  const postX = qVec[pairIdx] ?? 0;
  const postY = qVec[pairIdx + 1] ?? 0;
  const pairScale = Math.max(1e-6, Math.hypot(preX, preY), Math.hypot(postX, postY));
  const prePxX = 80 + (preX / pairScale) * 58;
  const prePxY = 80 - (preY / pairScale) * 58;
  const postPxX = 80 + (postX / pairScale) * 58;
  const postPxY = 80 - (postY / pairScale) * 58;
  const angleDeg =
    hasRope
      ? Math.round(
          ((Math.atan2(postY, postX) - Math.atan2(preY, preX)) * 180) / Math.PI,
        )
      : 0;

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
        aria-label={`QKV projection animation for ${displayToken(tokenText)}`}
      >
        <header className={styles.textbookHeader}>
          <div>
            <h3>
              Q · K · V Projection{hasRope ? " + 2D RoPE Rotation" : ""} for “{displayToken(tokenText)}”
            </h3>
            <p className="text-[12px] text-[var(--text-secondary)] mt-0.5 m-0">
              Position m = {tokenIndex} · Head {attention.head_index} (KV {attention.kv_head_index}) ·{" "}
              {attention.kind.toUpperCase()} {attention.n_heads}Q / {attention.n_kv_heads}KV
            </p>
          </div>
          <div className="flex items-center gap-2">
            <button type="button" className="btn btn-secondary btn-sm" onClick={() => setPlayCount((c) => c + 1)}>
              Replay
            </button>
            <button type="button" className={styles.iconButton} onClick={onClose} aria-label="Close QKV animation">
              ✕
            </button>
          </div>
        </header>

        <div data-anim="formula" className={styles.textbookFormula}>
          <span className={styles.textbookFormulaLabel}>
            {hasRope ? "Linear Projections + Rotary Position Embedding (RoPE)" : "Linear Q · K · V Projections"}
          </span>
          {formulaHtml ? (
            <div className={styles.textbookEquation} dangerouslySetInnerHTML={{ __html: formulaHtml }} />
          ) : (
            <code className={styles.textbookEquation}>{equationLatex}</code>
          )}
        </div>

        <div className="grid grid-cols-1 md:grid-cols-[1.05fr_1.35fr_1fr] gap-3 items-stretch">
          {/* Step 1: 3-Way Projection Dimensions & GQA Compression */}
          <div
            data-anim="stage1"
            className="p-3.5 rounded-xl bg-[var(--bg-secondary)] border border-[var(--border-default)] flex flex-col justify-between gap-2"
          >
            <span className="text-[11px] font-semibold uppercase tracking-wide text-[var(--text-muted)]">
              1. 3-Way Linear Split
            </span>
            <div className="space-y-2 font-mono text-[11.5px]">
              <div data-anim="projbox" className="p-2.5 rounded-lg bg-[var(--bg-card)] border border-[var(--border-subtle)] flex justify-between">
                <span style={{ color: "#2563EB" }} className="font-semibold">Query (W_Q)</span>
                <span>{attention.n_heads}×{attention.d_head} = {attention.projections.q_out_features}-d</span>
              </div>
              <div data-anim="projbox" className="p-2.5 rounded-lg bg-[var(--bg-card)] border border-[var(--border-subtle)] flex justify-between">
                <span style={{ color: "#DC2626" }} className="font-semibold">Key (W_K)</span>
                <span>{attention.n_kv_heads}×{attention.d_head} = {attention.projections.k_out_features}-d</span>
              </div>
              <div data-anim="projbox" className="p-2.5 rounded-lg bg-[var(--bg-card)] border border-[var(--border-subtle)] flex justify-between">
                <span style={{ color: "#059669" }} className="font-semibold">Value (W_V)</span>
                <span>{attention.n_kv_heads}×{attention.d_head} = {attention.projections.v_out_features}-d</span>
              </div>
            </div>
            <p className="text-[11.5px] text-[var(--text-secondary)] m-0 leading-relaxed">
              {attention.kind !== "mha"
                ? `GQA shares ${attention.n_kv_heads} KV heads across ${attention.n_heads} Q heads — cutting KV-cache memory by ${attention.group_size}×.`
                : `MHA gives each of the ${attention.n_heads} heads its own dedicated Q, K, and V subspace (${attention.d_head}-d each).`}
            </p>
          </div>

          {/* Step 2: Synchronized Q, K, V dimension inspector */}
          <div
            data-anim="stage2"
            className="p-3.5 rounded-xl bg-[var(--bg-secondary)] border border-[var(--border-default)] flex flex-col justify-between gap-2"
          >
            <span className="text-[11px] font-semibold uppercase tracking-wide text-[var(--text-muted)]">
              2. Head {attention.head_index} Values ({dims} dims)
            </span>
            <div className="max-h-[195px] overflow-y-auto pr-1 space-y-1 font-mono text-[10.5px]">
              {qVec.map((qv, idx) => {
                const kv = kVec[idx] ?? 0;
                const vv = vVec[idx] ?? 0;
                const isSel = idx === safeDim;
                return (
                  <button
                    key={idx}
                    type="button"
                    onMouseEnter={() => setSelectedDim(idx)}
                    onClick={() => setSelectedDim(idx)}
                    className={`w-full px-2 py-0.5 rounded grid grid-cols-[28px_1fr_1fr_1fr] gap-1 text-right ${
                      isSel ? "bg-[var(--bg-card)] ring-1 ring-[var(--border-strong)]" : "hover:bg-[var(--bg-card)]/60"
                    }`}
                  >
                    <span className="text-left text-[var(--text-muted)]">d{idx}</span>
                    <span style={{ color: "#2563EB" }}>{qv >= 0 ? "+" : ""}{qv.toFixed(2)}</span>
                    <span style={{ color: "#DC2626" }}>{kv >= 0 ? "+" : ""}{kv.toFixed(2)}</span>
                    <span style={{ color: "#059669" }}>{vv >= 0 ? "+" : ""}{vv.toFixed(2)}</span>
                  </button>
                );
              })}
            </div>
            <p className="text-[11.5px] text-[var(--text-secondary)] m-0 leading-relaxed">
              Blue = Query, Red = Key, Green = Value. Hover any dimension to inspect its pair.
            </p>
          </div>

          {/* Step 3: 2D RoPE Rotation Circle (SmolLM2) OR Q/K/V Stripe Bands */}
          <div
            data-anim="stage3"
            className="p-3.5 rounded-xl bg-[var(--bg-secondary)] border border-[var(--border-default)] flex flex-col justify-between gap-2"
          >
            <span className="text-[11px] font-semibold uppercase tracking-wide text-[var(--text-muted)]">
              {hasRope ? `3. 2D RoPE Rotation (d${pairIdx}, d${pairIdx + 1})` : "3. Q · K · V Stripes"}
            </span>
            {hasRope ? (
              <div className="flex flex-col items-center justify-center py-1">
                <svg width="160" height="160" viewBox="0 0 160 160" aria-label="2D RoPE rotation plane">
                  <circle cx="80" cy="80" r="60" fill="none" stroke="var(--border-strong)" strokeDasharray="3 3" />
                  <line x1="16" y1="80" x2="144" y2="80" stroke="var(--border-subtle)" />
                  <line x1="80" y1="16" x2="80" y2="144" stroke="var(--border-subtle)" />
                  {/* Pre-RoPE vector */}
                  <line x1="80" y1="80" x2={prePxX} y2={prePxY} stroke="#94A3B8" strokeWidth="2.2" strokeDasharray="4 2" />
                  <circle cx={prePxX} cy={prePxY} r="4" fill="#94A3B8" />
                  {/* Post-RoPE vector */}
                  <g data-anim="rope-post">
                    <line x1="80" y1="80" x2={postPxX} y2={postPxY} stroke="#2563EB" strokeWidth="2.8" />
                    <circle cx={postPxX} cy={postPxY} r="5" fill="#2563EB" />
                  </g>
                </svg>
                <span className="font-mono text-[11px] text-[var(--text-secondary)]">
                  Gray = Pre-RoPE → <strong style={{ color: "#2563EB" }}>Blue = Post-RoPE ({angleDeg}°)</strong>
                </span>
              </div>
            ) : (
              <div className="flex items-center justify-center gap-3 py-1">
                {(
                  [
                    { label: "Q", vec: qVec, max: qMax, hue: "q" as const },
                    { label: "K", vec: kVec, max: kMax, hue: "k" as const },
                    { label: "V", vec: vVec, max: vMax, hue: "v" as const },
                  ]
                ).map((item) => (
                  <div key={item.label} className="flex flex-col items-center gap-1">
                    <span className="text-[10px] font-mono font-semibold text-[var(--text-primary)]">{item.label}</span>
                    <div className="w-8 p-1 rounded-md bg-[var(--bg-card)] border border-[var(--border-default)] flex flex-col gap-[1px]">
                      {item.vec.slice(0, 40).map((val, idx) => (
                        <div
                          key={idx}
                          onMouseEnter={() => setSelectedDim(idx)}
                          style={{
                            height: 3,
                            width: "100%",
                            backgroundColor: stripeColor(val, item.max, item.hue),
                            outline: idx === safeDim ? "1px solid var(--text-primary)" : undefined,
                          }}
                        />
                      ))}
                    </div>
                  </div>
                ))}
              </div>
            )}
            <p className="text-[11.5px] text-[var(--text-secondary)] m-0 leading-relaxed">
              {hasRope
                ? `RoPE rotates each (d2k, d2k+1) pair by m·θ_k without changing vector length.`
                : `Each stripe is one head dimension feeding into the Q·Kᵀ dot product.`}
            </p>
          </div>
        </div>

        <div className="px-3.5 py-2.5 rounded-xl bg-[var(--bg-secondary)] border border-[var(--border-default)] flex flex-wrap items-center justify-between gap-2 font-mono text-[12px]">
          <span className="text-[var(--text-secondary)]">
            Dimension <strong className="text-[var(--text-primary)]">d{safeDim}</strong>:
          </span>
          <span className="text-[var(--text-primary)]">
            Q={shortNumber(qVec[safeDim] ?? 0, 3)} · K={shortNumber(kVec[safeDim] ?? 0, 3)} · V={shortNumber(vVec[safeDim] ?? 0, 3)}
            {hasRope ? ` · Pre-RoPE Q=${shortNumber(qPre?.[safeDim] ?? 0, 3)}` : ""}
          </span>
        </div>
      </div>
    </div>
  );

  if (typeof document === "undefined") return modal;
  return createPortal(modal, document.body);
}

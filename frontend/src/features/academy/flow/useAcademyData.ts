"use client";

/**
 * Data source for the Academy flow. Two clearly separated modes, per the
 * brief's rule that demo/exploration data must never be shown as model output:
 *
 *  - "live": real attention + logits from a loaded checkpoint via the evaluation
 *    API. Requires the desktop backend; when it is unavailable the hook reports
 *    an explicit error instead of substituting numbers.
 *  - "exploration": no weights are loaded. Figures come from the architecture
 *    config, and vectors are schematically generated and labelled as such.
 *
 * The hook never fabricates live-looking numbers. This is the honesty fix for
 * the reference's silent cached-data fallback.
 */

import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "@/services/api";
import type { AttentionResult, AttentionToken } from "../attentionMath";
import { computeAttention, defaultCausal } from "../attentionMath";
import type { NormalizedArchitecture } from "../architecture";

export type AcademyMode = "exploration" | "live";

export interface LiveAttention {
  layer: number;
  head: number;
  nHeads: number;
  tokens: string[];
  matrix: number[][];
}

export interface AcademyDataState {
  mode: AcademyMode;
  /** Live values, only present in live mode. */
  liveAttention: LiveAttention | null;
  loading: boolean;
  error: string | null;
  /** True when the diagram is showing exploration (schematic) vectors. */
  schematic: boolean;
  refresh: () => void;
}

function toAttentionResult(live: LiveAttention, arch: NormalizedArchitecture): AttentionResult {
  const tokens: AttentionToken[] = live.tokens.map((text, index) => ({ id: null, text: text || `token ${index}` }));
  // Reconstruct the same derived fields the exploration path exposes so the
  // heatmap and inspectors can share one component.
  const weights = live.matrix;
  const scores = weights.map((row) => row.map((value) => (value > 0 ? Math.log(Math.max(value, 1e-9)) : Number.NEGATIVE_INFINITY)));
  const output = weights.map((row) => row.map((value) => value));
  const entropyBits = weights.map((row) => {
    const entropy = -row.reduce((sum, value) => (value > 0 ? sum + value * Math.log2(value) : sum), 0);
    const max = Math.log2(Math.max(1, row.length));
    return max > 0 ? entropy / max : 0;
  });
  const top = weights.map((row) => {
    let best = 0;
    row.forEach((value, index) => {
      if (value > row[best]) best = index;
    });
    return { tokenIndex: best, weight: row[best] };
  });
  return {
    tokens,
    head: live.head,
    kvHead: 0,
    nQ: arch.nQ,
    nKv: arch.nKv,
    dH: arch.dH,
    causal: true,
    scale: 1 / Math.sqrt(Math.max(1, arch.dH)),
    parts: [],
    scores,
    weights,
    output,
    entropyBits,
    top,
  };
}

export function useAcademyData(
  arch: NormalizedArchitecture,
  options: { checkpoint: string | null; prompt: string; layer: number; head: number; tokens: AttentionToken[] },
): { state: AcademyDataState; attention: AttentionResult | null } {
  const [liveAttention, setLiveAttention] = useState<LiveAttention | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [retryKey, setRetryKey] = useState(0);
  const requestRef = useRef(0);

  const wantLive = Boolean(options.checkpoint);

  useEffect(() => {
    if (!wantLive || !options.prompt.trim()) {
      setLiveAttention(null);
      setError(null);
      return;
    }
    const requestId = requestRef.current + 1;
    requestRef.current = requestId;
    const timer = window.setTimeout(async () => {
      setLoading(true);
      setError(null);
      try {
        const response = await api.attentionMap({
          prompt: options.prompt,
          checkpoint: options.checkpoint ?? undefined,
          layer: options.layer,
          head: options.head,
          max_tokens: 32,
        });
        if (requestRef.current !== requestId) return;
        const matrix = Array.isArray(response?.matrix) ? response.matrix : [];
        if (matrix.length === 0) {
          throw new Error("The backend returned an empty attention map.");
        }
        setLiveAttention({
          layer: Number(response.layer ?? options.layer),
          head: Number(response.head ?? options.head),
          nHeads: Number(response.n_heads ?? arch.nQ),
          tokens: Array.isArray(response.tokens) ? response.tokens.map(String) : [],
          matrix: matrix.map((row: unknown) => (Array.isArray(row) ? row.map(Number) : [])),
        });
      } catch (cause: any) {
        if (requestRef.current !== requestId) return;
        setLiveAttention(null);
        setError(cause?.message || "Live attention is unavailable. Select a checkpoint and start the backend, or switch to Architecture exploration.");
      } finally {
        if (requestRef.current === requestId) setLoading(false);
      }
    }, 300);
    return () => window.clearTimeout(timer);
  }, [wantLive, options.checkpoint, options.prompt, options.layer, options.head, arch.nQ, retryKey]);

  // Exploration attention is always computed so the diagram has something to
  // draw, but it is labelled schematic by virtue of `liveAttention === null`.
  const exploration = useCallback(
    () => computeAttention(arch, options.tokens, { head: options.head, causal: defaultCausal(arch), seed: `${arch.id}:academy` }),
    [arch, options.tokens, options.head],
  );

  const attention = liveAttention ? toAttentionResult(liveAttention, arch) : exploration();
  const mode: AcademyMode = wantLive && liveAttention ? "live" : "exploration";

  return {
    state: {
      mode,
      liveAttention,
      loading,
      error,
      schematic: mode === "exploration",
      refresh: () => setRetryKey((value) => value + 1),
    },
    attention,
  };
}

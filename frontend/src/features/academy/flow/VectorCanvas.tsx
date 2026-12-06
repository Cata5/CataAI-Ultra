"use client";

/**
 * A compact vector rendered as a stack of coloured bars, one per displayed
 * dimension. Port of Transformer Explainer's common/VectorCanvas.svelte (MIT),
 * which draws on a <canvas> so a 768+ dimensional vector costs one draw call
 * instead of 768 DOM nodes.
 *
 * When no real tensor is available (architecture-exploration mode) the values
 * are a deterministic function of the node id + dimension, and the caller marks
 * the vector as schematic. It never pretends to be model output.
 */

import { useEffect, useRef } from "react";

export type VectorTone = "residual" | "query" | "key" | "value" | "attention" | "mlp" | "probability";

const TONE_RGB: Record<VectorTone, [number, number, number]> = {
  residual: [138, 180, 248],
  query: [109, 158, 235],
  key: [224, 108, 108],
  value: [95, 179, 130],
  attention: [154, 114, 210],
  mlp: [124, 134, 223],
  probability: [181, 149, 224],
};

/** Cheap deterministic pseudo-vector in [-1, 1] from (seed, dim). */
export function schematicVector(seed: string, dims: number): number[] {
  let hash = 2166136261;
  for (let i = 0; i < seed.length; i += 1) {
    hash ^= seed.charCodeAt(i);
    hash = Math.imul(hash, 16777619);
  }
  const out = new Array<number>(dims);
  let state = hash >>> 0;
  for (let i = 0; i < dims; i += 1) {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    out[i] = (state / 0xffffffff) * 2 - 1;
  }
  return out;
}

interface VectorCanvasProps {
  values?: number[];
  tone: VectorTone;
  /** Number of bars to draw; the visual height is fixed by CSS. */
  dims?: number;
  seed?: string;
  /** Marks this vector as illustrative rather than real model data. */
  schematic?: boolean;
  height?: number;
  className?: string;
  highlight?: boolean;
}

export function VectorCanvas({
  values,
  tone,
  dims = 64,
  seed = "vector",
  schematic = false,
  height = 72,
  className,
  highlight = false,
}: VectorCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const data = values && values.length > 0 ? values : schematicVector(seed, dims);
    const ratio = window.devicePixelRatio || 1;
    const width = canvas.clientWidth || 1;
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);

    ctx.clearRect(0, 0, canvas.width, canvas.height);
    const rows = Math.min(data.length, Math.max(8, Math.round(height / 2)));
    const rowHeight = canvas.height / rows;
    const [r, g, b] = TONE_RGB[tone];

    // Scale colours by |value| so the bar's both magnitude and sign are visible.
    const peak = Math.max(...data.map((value) => Math.abs(value)), 1e-6);
    for (let i = 0; i < rows; i += 1) {
      const value = data[Math.floor((i / rows) * data.length)] ?? 0;
      const intensity = Math.min(1, Math.abs(value) / peak);
      const alpha = 0.18 + 0.82 * intensity;
      ctx.fillStyle = `rgba(${r}, ${g}, ${b}, ${alpha.toFixed(3)})`;
      ctx.fillRect(0, Math.floor(i * rowHeight), canvas.width, Math.ceil(rowHeight) + 1);
    }

    if (highlight) {
      ctx.strokeStyle = `rgba(${r}, ${g}, ${b}, 0.95)`;
      ctx.lineWidth = Math.max(1, ratio);
      ctx.strokeRect(0.5, 0.5, canvas.width - 1, canvas.height - 1);
    }
  }, [values, tone, dims, seed, height, highlight]);

  return (
    <canvas
      ref={canvasRef}
      data-schematic={schematic ? "true" : undefined}
      className={className}
      style={{ width: "100%", height, display: "block", borderRadius: 2 }}
      aria-hidden="true"
    />
  );
}

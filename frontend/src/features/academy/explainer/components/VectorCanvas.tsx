"use client";

import { useEffect, useRef, useState } from "react";
import type { VectorGrid } from "../types";
import { rowMax, vectorColor, type VectorColorKey } from "../theme";
import styles from "../explainer.module.css";

interface VectorCanvasProps {
  grid: VectorGrid | null;
  colorKey: VectorColorKey;
  label: string;
  height?: number;
  bandWidth?: number;
  gap?: number;
  highlight?: number | null;
  onHoverToken?: (index: number | null) => void;
  onSelectToken?: (index: number) => void;
  compact?: boolean;
}

/**
 * One thin line per vector dimension, one band per token. Values come straight
 * from the forward pass; nothing is randomised, unlike the reference canvas
 * which draws placeholder vectors when no data is supplied.
 */
export function VectorCanvas({
  grid,
  colorKey,
  label,
  height = 72,
  bandWidth = 10,
  gap = 3,
  highlight = null,
  onHoverToken,
  onSelectToken,
  compact = false,
}: VectorCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const [available, setAvailable] = useState(0);

  const tokens = grid?.rows.length ?? 0;

  // Bands stretch to the card they sit in, so a phone-width column and a wide column both read well.
  useEffect(() => {
    const element = wrapRef.current;
    if (!element || typeof ResizeObserver === "undefined") return;
    const measure = () => setAvailable(element.clientWidth);
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(element);
    return () => observer.disconnect();
  }, []);

  const band = available > 4 && tokens > 0
    ? Math.max(4, Math.min(28, Math.floor((available - gap * (tokens - 1)) / tokens)))
    : bandWidth;
  const width = Math.max(tokens * (band + gap) - gap, band);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ratio = typeof window !== "undefined" ? window.devicePixelRatio || 1 : 1;
    canvas.width = Math.max(1, Math.round(width * ratio));
    canvas.height = Math.max(1, Math.round(height * ratio));
    canvas.style.width = width + "px";
    canvas.style.height = height + "px";
    const context = canvas.getContext("2d");
    if (!context || !grid) return;
    context.setTransform(ratio, 0, 0, ratio, 0, 0);
    context.clearRect(0, 0, width, height);
    const maxAbs = rowMax(grid.rows);
    grid.rows.forEach((row, tokenIndex) => {
      const x = tokenIndex * (band + gap);
      const step = height / Math.max(row.length, 1);
      const emphasis = highlight === null || highlight === tokenIndex;
      for (let dim = 0; dim < row.length; dim += 1) {
        const value = row[dim];
        const magnitude = Math.min(1, Math.abs(value) / maxAbs);
        if (magnitude < 0.02) continue;
        const lineHeight = Math.max(1, step * 0.8);
        context.fillStyle = vectorColor(value / maxAbs, colorKey, emphasis ? 1 : 0.18);
        context.fillRect(x, dim * step, band, lineHeight);
      }
    });
  }, [grid, colorKey, height, band, gap, highlight, width]);

  return (
    <div className={styles.vectorWrap} ref={wrapRef}>
    <canvas
      ref={canvasRef}
      className={compact ? styles.vectorCanvasCompact : styles.vectorCanvas}
      style={onSelectToken ? { cursor: "pointer" } : undefined}
      role="img"
      aria-label={label}
      onMouseMove={(event) => {
        if (!onHoverToken || !grid) return;
        const bounds = event.currentTarget.getBoundingClientRect();
        const index = Math.floor((event.clientX - bounds.left) / (band + gap));
        onHoverToken(index >= 0 && index < grid.rows.length ? index : null);
      }}
      onClick={(event) => {
        if (!onSelectToken || !grid || grid.rows.length === 0) return;
        const bounds = event.currentTarget.getBoundingClientRect();
        const raw = Math.floor((event.clientX - bounds.left) / (band + gap));
        const index = Math.min(grid.rows.length - 1, Math.max(0, raw));
        onSelectToken(index);
      }}
      onMouseLeave={() => onHoverToken?.(null)}
    />
    </div>
  );
}
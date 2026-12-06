"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import type { MatrixKey } from "../stages";
import { displayToken, percent, shortNumber } from "../format";
import styles from "../explainer.module.css";

interface AttentionMatrixProps {
  matrix: Array<Array<number | null>>;
  matrixKey: MatrixKey;
  tokens: string[];
  headLabel: string;
  animate?: boolean;
  onHoverCell?: (cell: { row: number; col: number } | null) => void;
}

type Scale = "diverging" | "sequential";

function scaleFor(key: MatrixKey): Scale {
  return key === "probabilities" ? "sequential" : "diverging";
}

function cellColor(value: number, scale: Scale, max: number): string {
  const normalized = max > 0 ? Math.min(1, Math.abs(value) / max) : 0;
  if (scale === "sequential") {
    const lift = 0.16 + normalized * 0.84;
    return "rgba(167, 139, 250, " + lift.toFixed(3) + ")";
  }
  if (value >= 0) return "rgba(240, 106, 106, " + (0.1 + normalized * 0.85).toFixed(3) + ")";
  return "rgba(90, 169, 247, " + (0.1 + normalized * 0.85).toFixed(3) + ")";
}

/** Canvas heatmap: real matrices can be 24x24 or larger, so DOM cells would crawl. */
export function AttentionMatrix({ matrix, matrixKey, tokens, headLabel, onHoverCell }: AttentionMatrixProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const gridRef = useRef<HTMLDivElement | null>(null);
  const [hover, setHover] = useState<{ row: number; col: number } | null>(null);
  const [available, setAvailable] = useState(0);
  const size = matrix.length;
  // The heatmap must fit the column: a 24-token prompt would otherwise be clipped to its top-left corner.
  useEffect(() => {
    const element = gridRef.current;
    if (!element || typeof ResizeObserver === "undefined") return;
    const measure = () => setAvailable(element.clientWidth);
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(element);
    return () => observer.disconnect();
  }, []);
  const pitch = Math.max(6, Math.min(34, available > 0 ? Math.floor((available - 20) / Math.max(1, size)) : size > 10 ? 26 : 34));
  const side = size * pitch;

  const draw = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ratio = typeof window !== "undefined" ? window.devicePixelRatio || 1 : 1;
    canvas.width = side * ratio;
    canvas.height = side * ratio;
    canvas.style.width = side + "px";
    canvas.style.height = side + "px";
    const context = canvas.getContext("2d");
    if (!context) return;
    context.setTransform(ratio, 0, 0, ratio, 0, 0);
    context.clearRect(0, 0, side, side);
    const scale = scaleFor(matrixKey);
    let max = 1e-6;
    for (const row of matrix) {
      for (const value of row) {
        if (value !== null && Math.abs(value) > max) max = Math.abs(value);
      }
    }
    for (let row = 0; row < size; row += 1) {
      for (let col = 0; col < size; col += 1) {
        const value = matrix[row][col];
        if (value === null) {
          // Masked: drawn as an outline, never as a zero probability.
          context.strokeStyle = "rgba(115, 115, 115, 0.35)";
          context.setLineDash([2, 2]);
          context.strokeRect(col * pitch + 1, row * pitch + 1, pitch - 2, pitch - 2);
          context.setLineDash([]);
          continue;
        }
        context.fillStyle = cellColor(value, scale, max);
        context.fillRect(col * pitch + 1, row * pitch + 1, pitch - 2, pitch - 2);
      }
    }
    if (hover) {
      context.strokeStyle = "rgba(242, 242, 242, 0.85)";
      context.lineWidth = 1.5;
      context.strokeRect(hover.col * pitch + 0.5, hover.row * pitch + 0.5, pitch - 1, pitch - 1);
      context.strokeStyle = "rgba(242, 242, 242, 0.35)";
      context.strokeRect(0, hover.row * pitch + 0.5, side, pitch - 1);
      context.strokeRect(hover.col * pitch + 0.5, 0, pitch - 1, side);
    }
  }, [matrix, matrixKey, size, pitch, side, hover]);

  useEffect(() => {
    draw();
  }, [draw]);

  const hovered = hover ? matrix[hover.row]?.[hover.col] ?? null : null;

  return (
    <div className={styles.matrixBlock}>
      <div className={styles.matrixHeader}>
        <span className={styles.matrixTitle}>{headLabel}</span>
        <span className={styles.matrixHint}>rows = query · cols = key</span>
      </div>
      <div className={styles.matrixGrid} ref={gridRef}>
        <div className={styles.colLabels} aria-hidden="true">
          {tokens.map((token, index) => (
            <span
              key={"col-" + index}
              style={{ width: pitch }}
              className={hover?.col === index ? styles.labelActive : undefined}
            >
              {displayToken(token).slice(0, 2)}
            </span>
          ))}
        </div>
        <div className={styles.matrixRow}>
          <div className={styles.rowLabels} aria-hidden="true">
            {tokens.map((token, index) => (
              <span
                key={"row-" + index}
                style={{ height: pitch }}
                className={hover?.row === index ? styles.labelActive : undefined}
              >
                {displayToken(token).slice(0, 2)}
              </span>
            ))}
          </div>
          <canvas
            ref={canvasRef}
            className={styles.matrixCanvas}
            role="img"
            aria-label={
              "Attention " + matrixKey + " matrix for " + headLabel + ", " + size + " by " + size +
              (hover && hovered !== null ? "; row " + hover.row + " column " + hover.col + " = " + shortNumber(hovered) : "")
            }
            onMouseMove={(event) => {
              const bounds = event.currentTarget.getBoundingClientRect();
              const col = Math.floor((event.clientX - bounds.left) / pitch);
              const row = Math.floor((event.clientY - bounds.top) / pitch);
              const next = row >= 0 && row < size && col >= 0 && col < size ? { row, col } : null;
              setHover(next);
              onHoverCell?.(next);
            }}
            onMouseLeave={() => {
              setHover(null);
              onHoverCell?.(null);
            }}
          />
        </div>
      </div>
      <div className={styles.matrixReadout} aria-live="polite">
        {hover && hovered !== null ? (
          <>
            <span className={styles.readoutPrimary}>
              {displayToken(tokens[hover.row] ?? "")} → {displayToken(tokens[hover.col] ?? "")}
            </span>
            <span className={styles.readoutMono}>{shortNumber(hovered, 4)}</span>
            {matrixKey === "probabilities" ? <span className={styles.readoutMono}>{percent(hovered)}</span> : null}
          </>
        ) : (
          <span className={styles.readoutMuted}>Hover a cell to read its value; hover a label to trace a whole row.</span>
        )}
      </div>
    </div>
  );
}
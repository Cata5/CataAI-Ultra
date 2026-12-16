"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import type { MatrixKey } from "../stages";
import { displayToken, percent, shortNumber } from "../format";
import styles from "../explainer.module.css";

interface AttentionMatrixProps {
  matrix: Array<Array<number | null>>;
  matrixKey: MatrixKey;
  tokens: string[];
  rowTokens?: string[];
  colTokens?: string[];
  headLabel: string;
  animate?: boolean;
  onHoverCell?: (cell: { row: number; col: number } | null) => void;
  onSelectCell?: (cell: { row: number; col: number }) => void;
}

type Scale = "diverging" | "sequential";

function scaleFor(key: MatrixKey): Scale {
  return key === "probabilities" ? "sequential" : "diverging";
}

function cellColor(value: number, scale: Scale, max: number, isLight: boolean): string {
  const normalized = max > 0 ? Math.min(1, Math.abs(value) / max) : 0;
  // Gamma lift makes mid-range weights clearly visible instead of washing out.
  const boosted = Math.pow(normalized, 0.72);
  if (scale === "sequential") {
    const alpha = isLight ? 0.14 + boosted * 0.84 : 0.18 + boosted * 0.82;
    return isLight
      ? "rgba(109, 40, 217, " + alpha.toFixed(3) + ")"
      : "rgba(167, 139, 250, " + alpha.toFixed(3) + ")";
  }
  const alpha = isLight ? 0.14 + boosted * 0.82 : 0.14 + boosted * 0.84;
  if (value >= 0) {
    return isLight
      ? "rgba(220, 38, 38, " + alpha.toFixed(3) + ")"
      : "rgba(240, 106, 106, " + alpha.toFixed(3) + ")";
  }
  return isLight
    ? "rgba(37, 99, 235, " + alpha.toFixed(3) + ")"
    : "rgba(90, 169, 247, " + alpha.toFixed(3) + ")";
}

/** Canvas heatmap: real matrices can be 24x24 or larger, so DOM cells would crawl. */
export function AttentionMatrix({ matrix, matrixKey, tokens, rowTokens, colTokens, headLabel, onHoverCell, onSelectCell }: AttentionMatrixProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const gridRef = useRef<HTMLDivElement | null>(null);
  const [hover, setHover] = useState<{ row: number; col: number } | null>(null);
  const [available, setAvailable] = useState(0);
  const rowCount = matrix.length;
  const colCount = matrix[0]?.length ?? rowCount;
  const rTokens = rowTokens && rowTokens.length ? rowTokens : tokens;
  const cTokens = colTokens && colTokens.length ? colTokens : tokens;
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
  const pitch = Math.max(6, Math.min(34, available > 0 ? Math.floor((available - 20) / Math.max(1, colCount)) : colCount > 10 ? 26 : 34));
  const widthPx = Math.max(1, colCount) * pitch;
  const heightPx = Math.max(1, rowCount) * pitch;

  const draw = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ratio = typeof window !== "undefined" ? window.devicePixelRatio || 1 : 1;
    canvas.width = widthPx * ratio;
    canvas.height = heightPx * ratio;
    canvas.style.width = widthPx + "px";
    canvas.style.height = heightPx + "px";
    const context = canvas.getContext("2d");
    if (!context) return;
    context.setTransform(ratio, 0, 0, ratio, 0, 0);
    context.clearRect(0, 0, widthPx, heightPx);
    const scale = scaleFor(matrixKey);
    let max = 1e-6;
    for (const row of matrix) {
      for (const value of row) {
        if (value !== null && Math.abs(value) > max) max = Math.abs(value);
      }
    }
    const isLight =
      typeof document !== "undefined" &&
      document.documentElement.getAttribute("data-theme") === "light";
    for (let row = 0; row < rowCount; row += 1) {
      for (let col = 0; col < colCount; col += 1) {
        const value = matrix[row]?.[col] ?? null;
        if (value === null) {
          // Masked: drawn as an outline, never as a zero probability.
          context.strokeStyle = isLight ? "rgba(100, 116, 139, 0.45)" : "rgba(115, 115, 115, 0.35)";
          context.setLineDash([2, 2]);
          context.strokeRect(col * pitch + 1, row * pitch + 1, pitch - 2, pitch - 2);
          context.setLineDash([]);
          continue;
        }
        context.fillStyle = cellColor(value, scale, max, isLight);
        context.fillRect(col * pitch + 1, row * pitch + 1, pitch - 2, pitch - 2);
        context.strokeStyle = isLight ? "rgba(20, 21, 24, 0.10)" : "rgba(255, 255, 255, 0.08)";
        context.lineWidth = 0.75;
        context.strokeRect(col * pitch + 1, row * pitch + 1, pitch - 2, pitch - 2);
      }
    }
    if (hover) {
      context.strokeStyle = isLight ? "rgba(20, 21, 24, 0.9)" : "rgba(242, 242, 242, 0.85)";
      context.lineWidth = 1.5;
      context.strokeRect(hover.col * pitch + 0.5, hover.row * pitch + 0.5, pitch - 1, pitch - 1);
      context.strokeStyle = isLight ? "rgba(20, 21, 24, 0.3)" : "rgba(242, 242, 242, 0.35)";
      context.strokeRect(0, hover.row * pitch + 0.5, widthPx, pitch - 1);
      context.strokeRect(hover.col * pitch + 0.5, 0, pitch - 1, heightPx);
    }
  }, [matrix, matrixKey, rowCount, colCount, pitch, widthPx, heightPx, hover]);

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
          {cTokens.map((token, index) => (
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
            {rTokens.map((token, index) => (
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
            style={onSelectCell ? { cursor: "pointer" } : undefined}
            role="img"
            aria-label={
              "Attention " + matrixKey + " matrix for " + headLabel + ", " + rowCount + " by " + colCount +
              (hover && hovered !== null ? "; row " + hover.row + " column " + hover.col + " = " + shortNumber(hovered) : "")
            }
            onClick={(event) => {
              if (!onSelectCell) return;
              const bounds = event.currentTarget.getBoundingClientRect();
              const col = Math.floor((event.clientX - bounds.left) / pitch);
              const row = Math.floor((event.clientY - bounds.top) / pitch);
              if (row >= 0 && row < rowCount && col >= 0 && col < colCount) {
                onSelectCell({ row, col });
              }
            }}
            onMouseMove={(event) => {
              const bounds = event.currentTarget.getBoundingClientRect();
              const col = Math.floor((event.clientX - bounds.left) / pitch);
              const row = Math.floor((event.clientY - bounds.top) / pitch);
              const next = row >= 0 && row < rowCount && col >= 0 && col < colCount ? { row, col } : null;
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
              {displayToken(rTokens[hover.row] ?? "")} → {displayToken(cTokens[hover.col] ?? "")}
            </span>
            <span className={styles.readoutMono}>{shortNumber(hovered, 4)}</span>
            {matrixKey === "probabilities" ? <span className={styles.readoutMono}>{percent(hovered)}</span> : null}
          </>
        ) : (
          <span className={styles.readoutMuted}>Hover a cell to read its value; click any cell to animate Q·Kᵀ → softmax.</span>
        )}
      </div>
    </div>
  );
}
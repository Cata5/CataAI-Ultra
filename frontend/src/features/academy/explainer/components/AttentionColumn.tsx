"use client";

import { useEffect, useMemo, useState } from "react";
import type { MatrixKey } from "../stages";
import type { AttentionDetail } from "../types";
import { percent, shortNumber } from "../format";
import { Column } from "./Column";
import { AttentionMatrix } from "./AttentionMatrix";
import styles from "../explainer.module.css";

interface AttentionColumnProps {
  attention: AttentionDetail | null;
  active: boolean;
  stageMatrix: MatrixKey | null;
  tokens: string[];
  onSelectHead: (index: number) => void;
  onInfo: () => void;
}

const MATRIX_LABELS: Record<MatrixKey, string> = {
  scores: "Q·Kᵀ",
  scaled: "÷√d",
  masked: "masked",
  probabilities: "softmax",
};

export function AttentionColumn({ attention, active, stageMatrix, tokens, onSelectHead, onInfo }: AttentionColumnProps) {
  const [view, setView] = useState<MatrixKey | null>(null);
  const [hoverCell, setHoverCell] = useState<{ row: number; col: number } | null>(null);

  useEffect(() => {
    setView(null);
  }, [attention?.head_index, attention?.kind]);

  const matrixKey: MatrixKey = view ?? stageMatrix ?? "probabilities";
  const matrix = attention ? attention[matrixKey] : [];

  const groups = useMemo(() => {
    if (!attention) return [];
    const buckets = new Map<number, number[]>();
    for (let head = 0; head < attention.n_heads; head += 1) {
      const kv = Math.floor(head / attention.group_size);
      const list = buckets.get(kv) ?? [];
      list.push(head);
      buckets.set(kv, list);
    }
    return Array.from(buckets.entries()).sort((a, b) => a[0] - b[0]);
  }, [attention]);

  const activeRow = hoverCell?.row ?? null;
  const rowWeights = attention && activeRow !== null ? attention.probabilities[activeRow] : null;

  return (
    <Column
      id="attention"
      flowAnchor="attention"
      title="Attention"
      caption={attention ? attention.n_heads + " heads · d_head " + attention.d_head + " · " + describe(attention) : "Head grid and attention matrix"}
      active={active}
      dimmed={false}
      onInfo={onInfo}
    >
      {attention ? (
        <div className={styles.attentionBody}>
          <div className={styles.headGroups} role="group" aria-label="Attention heads grouped by key/value head">
            {groups.map(([kvHead, heads]) => (
              <div key={kvHead} className={styles.headGroup}>
                <span className={styles.headGroupLabel} title={"KV head " + kvHead}>
                  KV {kvHead}
                </span>
                <div className={styles.headButtons}>
                  {heads.map((head) => (
                    <button
                      key={head}
                      type="button"
                      aria-pressed={attention.head_index === head}
                      className={[styles.headButton, attention.head_index === head ? styles.headButtonActive : ""].join(" ")}
                      onClick={() => onSelectHead(head)}
                      title={"Show head " + head + " (reuses KV head " + kvHead + ")"}
                    >
                      {head}
                    </button>
                  ))}
                </div>
              </div>
            ))}
          </div>

          <div className={styles.viewSwitch} role="group" aria-label="Attention stage">
            {(Object.keys(MATRIX_LABELS) as MatrixKey[]).map((key) => (
              <button
                key={key}
                type="button"
                aria-pressed={matrixKey === key}
                className={[styles.viewButton, matrixKey === key ? styles.viewButtonActive : ""].join(" ")}
                onClick={() => setView(key)}
              >
                {MATRIX_LABELS[key]}
              </button>
            ))}
          </div>

          <AttentionMatrix
            matrix={matrix}
            matrixKey={matrixKey}
            tokens={tokens}
            headLabel={"Layer " + (attention ? "" : "–") + "head " + attention.head_index + " · " + MATRIX_LABELS[matrixKey]}
            onHoverCell={setHoverCell}
          />

          <div className={styles.rowBar} aria-live="polite">
            {rowWeights ? (
              <>
                <span className={styles.rowBarLabel}>Row {activeRow} weights</span>
                <ol className={styles.rowBarList}>
                  {rowWeights.map((weight, index) => (
                    <li key={index} className={styles.rowBarItem}>
                      <span className={styles.rowBarToken}>{index}</span>
                      <span
                        className={styles.rowBarFill}
                        style={{ width: Math.max(0, (weight ?? 0) * 100) + "%" }}
                        title={percent(weight)}
                      />
                      <span className={styles.rowBarValue}>{weight === null ? "masked" : shortNumber(weight, 3)}</span>
                    </li>
                  ))}
                </ol>
              </>
            ) : (
              <p className={styles.vectorExplain}>
                {describe(attention)}. Hover a matrix row to expand its weights here.
              </p>
            )}
          </div>
        </div>
      ) : (
        <p className={styles.columnEmpty}>The attention matrix appears once a forward pass has produced it.</p>
      )}
    </Column>
  );
}

function describe(attention: AttentionDetail): string {
  if (attention.mask_kind === "sliding_window") return "sliding window " + attention.window_size;
  if (attention.mask_kind === "causal") return "causal";
  return "no mask";
}

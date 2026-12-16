"use client";

import { useEffect, useMemo, useState } from "react";
import type { MatrixKey } from "../stages";
import type { AttentionDetail } from "../types";
import { percent, shortNumber } from "../format";
import { Column } from "./Column";
import { AttentionMatrix } from "./AttentionMatrix";
import { AttentionCellModal } from "./AttentionCellModal";
import styles from "../explainer.module.css";

export type AttentionStreamKey = "cross" | "encoder_self" | "decoder_self";

interface AttentionColumnProps {
  attention: AttentionDetail | null;
  attentionStreams?: {
    cross: AttentionDetail | null;
    encoder_self: AttentionDetail | null;
    decoder_self: AttentionDetail | null;
  } | null;
  activeStream?: AttentionStreamKey;
  onSelectStream?: (stream: AttentionStreamKey) => void;
  active: boolean;
  stageMatrix: MatrixKey | null;
  tokens: string[];
  reducedMotion?: boolean;
  onSelectHead: (index: number) => void;
  onInfo: () => void;
}

const MATRIX_LABELS: Record<MatrixKey, string> = {
  scores: "Q·Kᵀ",
  scaled: "÷√d",
  masked: "masked",
  probabilities: "softmax",
};

export function AttentionColumn({
  attention,
  attentionStreams,
  activeStream = "cross",
  onSelectStream,
  active,
  stageMatrix,
  tokens,
  reducedMotion = false,
  onSelectHead,
  onInfo,
}: AttentionColumnProps) {
  const [view, setView] = useState<MatrixKey | null>(null);
  const [hoverCell, setHoverCell] = useState<{ row: number; col: number } | null>(null);
  const [selectedCell, setSelectedCell] = useState<{ row: number; col: number } | null>(null);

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
          {attentionStreams && onSelectStream ? (
            <>
              <div className={styles.viewSwitch} role="group" aria-label="Encoder-Decoder attention stream">
                {(
                  [
                    { id: "cross", label: "Cross-Attn (Dec→Enc)" },
                    { id: "encoder_self", label: "Encoder (Bidir)" },
                    { id: "decoder_self", label: "Decoder (Causal)" },
                  ] as Array<{ id: AttentionStreamKey; label: string }>
                ).map((item) => (
                  <button
                    key={item.id}
                    type="button"
                    aria-pressed={activeStream === item.id}
                    className={[styles.viewButton, activeStream === item.id ? styles.viewButtonActive : ""].join(" ")}
                    onClick={() => onSelectStream(item.id)}
                  >
                    {item.label}
                  </button>
                ))}
              </div>
              <p className={styles.vectorExplain}>
                {activeStream === "cross"
                  ? "Decoder Queries attend to Encoder Keys/Values — rectangular [target × source] matrix, no causal mask."
                  : activeStream === "encoder_self"
                    ? "Bidirectional Encoder self-attention — every source token reads all other source tokens (no causal mask)."
                    : "Causal Decoder self-attention — target tokens only attend to earlier target tokens (lower triangle)."}
              </p>
            </>
          ) : null}
          {attention.kind !== "mha" || attention.rope || attention.stream_kind ? (
            <div className={styles.archPillRow}>
              {attention.stream_kind === "cross" ? (
                <span className={[styles.archBadge, styles.archBadgeAccent].join(" ")}>
                  Cross-Attention · Dec Q × Enc K/V (rectangular)
                </span>
              ) : attention.stream_kind === "encoder_self" ? (
                <span className={styles.archBadge}>Bidirectional Encoder · No causal mask</span>
              ) : attention.stream_kind === "decoder_self" ? (
                <span className={styles.archBadge}>Causal Decoder Self-Attention</span>
              ) : null}
              {attention.kind !== "mha" ? (
                <span className={[styles.archBadge, styles.archBadgeAccent].join(" ")}>
                  GQA {attention.group_size}:1 · {attention.group_size}× smaller KV cache
                </span>
              ) : null}
              {attention.rope ? <span className={styles.archBadge}>RoPE relative rotation</span> : null}
            </div>
          ) : null}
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
            rowTokens={attention.row_tokens}
            colTokens={attention.col_tokens}
            headLabel={"Layer " + (attention ? "" : "–") + "head " + attention.head_index + " · " + MATRIX_LABELS[matrixKey]}
            onHoverCell={setHoverCell}
            onSelectCell={setSelectedCell}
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
      {attention && selectedCell !== null ? (
        <AttentionCellModal
          attention={attention}
          row={selectedCell.row}
          col={selectedCell.col}
          rowTokens={attention.row_tokens && attention.row_tokens.length ? attention.row_tokens : tokens}
          colTokens={attention.col_tokens && attention.col_tokens.length ? attention.col_tokens : tokens}
          reducedMotion={reducedMotion}
          onClose={() => setSelectedCell(null)}
        />
      ) : null}
    </Column>
  );
}

function describe(attention: AttentionDetail): string {
  if (attention.mask_kind === "sliding_window") return "sliding window " + attention.window_size;
  if (attention.mask_kind === "causal") return "causal";
  return "no mask";
}

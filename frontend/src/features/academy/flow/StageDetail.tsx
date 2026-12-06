"use client";

/**
 * The expanded detail view for a flow stage. This is the Academy counterpart of
 * the reference's per-block Flip expansion: instead of morphing the column in
 * place, Academy opens a focused panel beneath the diagram that shows the real
 * numbers for the selected stage.
 */

import { useMemo } from "react";
import type { NormalizedArchitecture } from "../architecture";
import { formatExact } from "../architecture";
import type { AttentionResult } from "../attentionMath";
import type { FlowModel, FlowStage } from "./model";
import { stageTitle } from "./model";
import { AttentionHeatmap } from "../components/AttentionHeatmap";
import { Formula } from "../components/shared";
import styles from "./flow.module.css";

interface StageDetailProps {
  stage: FlowStage;
  arch: NormalizedArchitecture;
  flow: FlowModel;
  attention: AttentionResult | null;
  mode: "exploration" | "live";
  layer: number;
  head: number;
  onHeadChange: (head: number) => void;
  selectedCell: { row: number; col: number };
  onSelectCell: (cell: { row: number; col: number }) => void;
  onClose: () => void;
}

export function StageDetail({
  stage,
  arch,
  flow,
  attention,
  mode,
  layer,
  head,
  onHeadChange,
  selectedCell,
  onSelectCell,
  onClose,
}: StageDetailProps) {
  const cell = attention?.weights[selectedCell.row]?.[selectedCell.col];
  const topKey = attention?.top[selectedCell.row];

  const body = useMemo(() => {
    switch (stage) {
      case "embedding":
        return (
          <div className={styles.detailGrid}>
            <Metric label="Vocabulary" value={formatExact(arch.vocabSize)} />
            <Metric label="Hidden size" value={String(arch.dModel)} />
            <Metric label="Embedding params" value={formatExact(arch.breakdown.embedding)} />
            <Metric label="Tied with LM head" value={arch.tieEmbeddings ? "yes" : "no"} />
            <p className={styles.detailNote}>
              Each token id indexes one row of a {formatExact(arch.vocabSize)} × {arch.dModel} matrix.
              {mode === "exploration" ? " Vectors shown on the canvas are schematic — no weights are loaded." : ""}
            </p>
          </div>
        );
      case "position":
        return (
          <div className={styles.detailGrid}>
            <Metric label="Encoding" value={flow.posEncoding.kind} />
            <Metric label="Learned params" value={flow.posEncoding.learned ? formatExact(arch.breakdown.position) : "0"} />
            <p className={styles.detailNote}>{flow.posEncoding.label}</p>
          </div>
        );
      case "qkv":
        return (
          <div className={styles.detailGrid}>
            <Metric label="Query heads" value={String(flow.nQ)} />
            <Metric label="KV heads" value={String(flow.nKv)} />
            <Metric label="Head dim" value={String(flow.dH)} />
            <Metric label="Mode" value={flow.attentionMode.toUpperCase()} />
            <div className={styles.kvTable}>
              <span className={styles.kvHeadLabel}>Query head → shared KV head</span>
              <div className={styles.kvMap}>
                {flow.kvHeadForQueryHead.map((kv, index) => (
                  <span key={index} className={styles.kvChip}>Q{index}→K{kv}</span>
                ))}
              </div>
            </div>
            <p className={styles.detailNote}>
              {flow.attentionMode === "mha"
                ? "Every query head owns an independent key/value head."
                : `Each KV head is shared by ${Math.round(flow.nQ / flow.nKv)} query heads — the drawing reflects the actual grouping.`}
            </p>
          </div>
        );
      case "attention":
        if (!attention) {
          return <p className={styles.detailNote}>This architecture has no attention block.</p>;
        }
        return (
          <div className={styles.attentionDetail}>
            <div className={styles.headPicker} role="tablist" aria-label="Attention head">
              {Array.from({ length: flow.nQ }, (_, index) => (
                <button
                  key={index}
                  type="button"
                  role="tab"
                  aria-selected={index === head}
                  className={index === head ? styles.headActive : undefined}
                  onClick={() => onHeadChange(index)}
                  title={`Query head ${index} uses KV head ${flow.kvHeadForQueryHead[index]}`}
                >
                  H{index}
                  <small>K{flow.kvHeadForQueryHead[index]}</small>
                </button>
              ))}
            </div>
            <p className={styles.detailNote}>
              {mode === "live" ? "Live" : "Architecture-exploration"} attention · layer {layer + 1} / {flow.nLayers} · head {head}.
              Rows are query tokens, columns are key tokens; the upper triangle is masked because this is causal.
            </p>
            <AttentionHeatmap result={attention} selected={selectedCell} onSelect={onSelectCell} />
            {cell !== undefined && attention.tokens[selectedCell.row] && attention.tokens[selectedCell.col] && (
              <div className={styles.cellReadout}>
                <Formula>
                  {attention.tokens[selectedCell.row].text} → {attention.tokens[selectedCell.col].text}
                </Formula>
                <span>
                  {Number.isFinite(cell)
                    ? `attends with weight ${cell.toFixed(3)}`
                    : "masked (future token)"}
                  {topKey ? ` · strongest: ${attention.tokens[topKey.tokenIndex]?.text} (${topKey.weight.toFixed(3)})` : ""}
                </span>
              </div>
            )}
          </div>
        );
      case "mlp":
        return (
          <div className={styles.detailGrid}>
            <Metric label="Variant" value={flow.mlp.kind.toUpperCase()} />
            <Metric label="Linear matrices" value={String(flow.mlp.linearMatrices)} />
            <Metric label="Intermediate d_ff" value={formatExact(flow.mlp.dFf)} />
            <Metric label="Gated" value={flow.mlp.gated ? "yes" : "no"} />
            <p className={styles.detailNote}>
              {flow.mlp.gated
                ? `${flow.mlp.kind.toUpperCase()} computes two projections and gates one by the other before the down projection — three matrices, not the GPT-2 two.`
                : "An up projection, a pointwise activation and a down projection."}
            </p>
          </div>
        );
      case "probabilities":
        return (
          <div className={styles.detailGrid}>
            <Metric label="Logit width" value={formatExact(arch.vocabSize)} />
            <Metric label="Head" value={arch.tieEmbeddings ? "tied to embedding" : "separate projection"} />
            <p className={styles.detailNote}>
              {mode === "live"
                ? "Probabilities come from the loaded checkpoint's real logits."
                : "No checkpoint is loaded, so next-token probabilities are not shown. Select a trained checkpoint to see real sampling."}
            </p>
          </div>
        );
      default:
        return null;
    }
  }, [stage, arch, flow, attention, mode, layer, head, selectedCell, onSelectCell, onHeadChange]);

  return (
    <aside className={styles.detail} aria-label={`${stageTitle(stage)} detail`}>
      <header className={styles.detailHead}>
        <h3>{stageTitle(stage)}</h3>
        <button type="button" onClick={onClose} aria-label="Collapse detail">Close</button>
      </header>
      {body}
    </aside>
  );
}

function Metric({ label, value }: { label: string; value: string }) {
  return (
    <div className={styles.metric}>
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

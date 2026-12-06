"use client";

/**
 * The main Academy flow: a fixed left-to-right pipeline of operation columns
 * with an SVG ribbon layer behind them. Port of the layout in Transformer
 * Explainer's routes/+page.svelte (MIT), adapted so every column is driven by
 * the normalized NeuralFoundry architecture rather than a hard-coded GPT-2.
 *
 * Columns (the reference's 4-track grid, expanded to 5 so GQA, MLP variant and
 * layer navigation are all legable):
 *   [ tokens / embedding / position ] [ QKV ] [ attention ] [ MLP ] [ × blocks ] [ logits ]
 */

import { useCallback, useMemo, useRef, useState } from "react";
import type { NormalizedArchitecture } from "../architecture";
import { formatParamCount } from "../architecture";
import { VectorCanvas } from "./VectorCanvas";
import { FlowConnectors } from "./FlowConnectors";
import type { FlowModel, FlowStage } from "./model";
import { EXPANDABLE_STAGES } from "./model";
import type { ResolvedConnector } from "./paths";
import styles from "./flow.module.css";

interface AcademyFlowProps {
  arch: NormalizedArchitecture;
  flow: FlowModel;
  tokens: string[];
  onExpand: (stage: FlowStage) => void;
  expanded: FlowStage | null;
  layer: number;
  onLayerChange: (layer: number) => void;
  animationNonce: number;
}

const COLUMN_LABELS = ["Input · Embedding", "Q·K·V", "Attention", "MLP", "Blocks", "Output"];

function s(...parts: Array<string | false | null | undefined>): string {
  return parts.filter(Boolean).join(" ");
}

function rowClass(index: number, count: number) {
  return index === count - 1 ? styles.rowLast : undefined;
}

export function AcademyFlow({
  arch,
  flow,
  tokens,
  onExpand,
  expanded,
  layer,
  onLayerChange,
  animationNonce,
}: AcademyFlowProps) {
  const flowRef = useRef<HTMLDivElement | null>(null);
  const [hoverGroup, setHoverGroup] = useState<string | null>(null);
  const [, setConnectors] = useState<ResolvedConnector[]>([]);
  const tokenRows = useMemo(() => (tokens.length > 0 ? tokens.slice(0, 12) : ["…"]), [tokens]);

  const handleResolved = useCallback((next: ResolvedConnector[]) => setConnectors(next), []);
  const hoverProps = (group: string) => ({
    onMouseEnter: () => setHoverGroup(group),
    onMouseLeave: () => setHoverGroup(null),
  });

  const toggle = (stage: FlowStage) => {
    if (!EXPANDABLE_STAGES.includes(stage)) return;
    onExpand(expanded === stage ? "tokens" : stage);
  };

  const headLabel = {
    mha: `${flow.nQ} heads · independent K/V`,
    gqa: `${flow.nQ} Q heads · ${flow.nKv} KV heads (GQA)`,
    mqa: `${flow.nQ} Q heads · 1 shared KV (MQA)`,
    none: "no attention",
  }[flow.attentionMode];

  const stageButton = (stage: FlowStage, title: string, caption: string, extra?: string) => (
    <button
      type="button"
      className={styles.stage}
      onClick={() => toggle(stage)}
      aria-expanded={expanded === stage}
    >
      <strong>{title}</strong>
      <span>{caption}</span>
      {extra && <em>{extra}</em>}
    </button>
  );

  return (
    <section className={styles.flow} aria-label="Transformer forward pass">
      <header className={styles.head}>
        <div>
          <h2>{arch.architectureLabel}</h2>
          <p>
            {flow.dModel}-dim · {flow.nLayers} layers · {headLabel} · {formatParamCount(arch.knownParams)} params
          </p>
        </div>
        <span className={styles.mode}>{expanded ? `focused · ${expanded}` : "overview"}</span>
      </header>

      {flow.limitations.length > 0 && (
        <ul className={styles.limits}>
          {flow.limitations.map((item) => (
            <li key={item}>{item}</li>
          ))}
        </ul>
      )}

      <div className={styles.diagram} ref={flowRef}>
        <FlowConnectors
          specs={flow.connectors}
          containerRef={flowRef}
          rebuildKey={`${arch.id}:${animationNonce}:${layer}`}
          activeGroup={hoverGroup}
          onResolved={handleResolved}
        />

        <div className={styles.columns}>
          {/* Column 0: tokens → embedding → position */}
          <div className={styles.col} {...hoverProps("embedding")}>
            <div className={styles.colLabel}><span>01</span>{COLUMN_LABELS[0]}</div>
            <div className={styles.rows}>
              {tokenRows.map((token, index) => (
                <div key={index} className={s(styles.row, rowClass(index, tokenRows.length))}>
                  <span className={styles.token} data-flow-anchor data-flow-cell="tokens">{token}</span>
                  <span className={styles.vectorSlot} data-flow-anchor data-flow-cell="embedding">
                    <VectorCanvas seed={`${arch.id}:embed:${index}`} tone="residual" height={18} schematic />
                  </span>
                  <span className={styles.vectorSlot} data-flow-anchor data-flow-cell="position">
                    <VectorCanvas seed={`${arch.id}:pos:${index}`} tone="residual" height={18} schematic />
                  </span>
                </div>
              ))}
            </div>
            <div className={styles.meta}>
              {stageButton("embedding", "Embedding", flow.nodes.find((n) => n.id === "embedding")?.caption ?? "")}
              {stageButton("position", "Position", flow.posEncoding.label)}
            </div>
          </div>

          {flow.hasAttention && (
            <>
              {/* Column 1: QKV */}
              <div className={styles.col} {...hoverProps("qkv")}>
                <div className={styles.colLabel}><span>02</span>{COLUMN_LABELS[1]}</div>
                <div className={styles.rows}>
                  {tokenRows.map((token, index) => (
                    <div key={index} className={s(styles.row, styles.rowQkv, rowClass(index, tokenRows.length))}>
                      <span className={styles.qkvVec} data-flow-anchor data-flow-cell="qkv">
                        <span className={s(styles.headSlice, styles.q)} data-flow-anchor data-flow-cell="query" />
                        <span className={s(styles.headSlice, styles.k)} data-flow-anchor data-flow-cell="key" />
                        <span className={s(styles.headSlice, styles.v)} data-flow-anchor data-flow-cell="value" />
                      </span>
                    </div>
                  ))}
                </div>
                <div className={styles.meta}>
                  {stageButton("qkv", "Q · K · V", flow.nodes.find((n) => n.id === "qkv")?.caption ?? "")}
                </div>
              </div>

              {/* Column 2: attention → out */}
              <div className={styles.col} {...hoverProps("attention")}>
                <div className={styles.colLabel}><span>03</span>{COLUMN_LABELS[2]}</div>
                <div className={styles.rows}>
                  {tokenRows.map((token, index) => (
                    <div key={index} className={s(styles.row, styles.rowAttn, rowClass(index, tokenRows.length))}>
                      <span className={styles.attnHead} data-flow-anchor data-flow-cell="attention" />
                    </div>
                  ))}
                </div>
                <div className={styles.meta}>
                  {stageButton("attention", "Attention", headLabel)}
                  <div className={styles.kvMap} title="Query head → shared KV head">
                    {flow.kvHeadForQueryHead.slice(0, 12).map((kv, head) => (
                      <span key={head} className={styles.kvChip}>Q{head}→K{kv}</span>
                    ))}
                  </div>
                </div>
              </div>
            </>
          )}

          {/* MLP */}
          <div className={styles.col} {...hoverProps("mlp")}>
            <div className={styles.colLabel}><span>{flow.hasAttention ? "04" : "02"}</span>{COLUMN_LABELS[3]}</div>
            <div className={styles.rows}>
              {tokenRows.map((token, index) => (
                <div key={index} className={s(styles.row, styles.rowMlp, rowClass(index, tokenRows.length))}>
                  <span className={styles.vectorSlot} data-flow-anchor data-flow-cell="mlp">
                    <VectorCanvas seed={`${arch.id}:mlp-mid:${index}`} tone="mlp" height={18} schematic />
                  </span>
                </div>
              ))}
            </div>
            <div className={styles.meta}>
              {stageButton(
                "mlp",
                `${flow.mlp.kind.toUpperCase()} MLP`,
                flow.nodes.find((n) => n.id === "mlp")?.caption ?? "",
                `${flow.mlp.linearMatrices} matrices${flow.mlp.gated ? " · gated" : ""}`,
              )}
            </div>
          </div>

          {/* Block navigator */}
          <div className={styles.col} {...hoverProps("blocks")}>
            <div className={styles.colLabel}><span>{flow.hasAttention ? "05" : "03"}</span>{COLUMN_LABELS[4]}</div>
            <div className={styles.blockNav}>
              <div className={styles.blockCount}>
                {Math.max(0, flow.nLayers - layer - 1)}
                <span>more identical<br />blocks</span>
              </div>
              <div className={styles.blockControls}>
                <button type="button" onClick={() => onLayerChange(Math.max(0, layer - 1))} disabled={layer === 0} aria-label="Previous layer">‹</button>
                <span className={styles.blockIdx}>{layer + 1} / {flow.nLayers}</span>
                <button type="button" onClick={() => onLayerChange(Math.min(flow.nLayers - 1, layer + 1))} disabled={layer === flow.nLayers - 1} aria-label="Next layer">›</button>
              </div>
            </div>
          </div>

          {/* Logits / probabilities */}
          <div className={styles.col} {...hoverProps("logits")}>
            <div className={styles.colLabel}><span>{flow.hasAttention ? "06" : "04"}</span>{COLUMN_LABELS[5]}</div>
            <div className={styles.output}>
              <div className={`${styles.vectorSlot} ${styles.slotTall}`} data-flow-anchor data-flow-cell="logits">
                <VectorCanvas seed={`${arch.id}:logit`} tone="probability" height={92} schematic />
              </div>
              {stageButton("probabilities", "Next token", flow.nodes.find((n) => n.id === "probabilities")?.caption ?? "")}
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}

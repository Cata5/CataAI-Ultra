"use client";

import type { AttentionDetail } from "../types";
import { Column } from "./Column";
import { VectorCanvas } from "./VectorCanvas";
import styles from "../explainer.module.css";

interface QkvColumnProps {
  attention: AttentionDetail | null;
  active: boolean;
  highlight: number | null;
  onHighlight: (index: number | null) => void;
  onInfo: () => void;
}

export function QkvColumn({ attention, active, highlight, onHighlight, onInfo }: QkvColumnProps) {
  const caption = attention
    ? attention.kind.toUpperCase() + " · " + attention.n_heads + "Q / " + attention.n_kv_heads + "KV"
    : "Q · K · V projections";

  return (
    <Column id="qkv" flowAnchor="qkv" title="Q · K · V" caption={caption} active={active} dimmed={false} onInfo={onInfo}>
      {attention ? (
        <div className={styles.qkvBody}>
          <div className={styles.vectorCard}>
            <span className={styles.vectorLabel}>
              <i className={styles.swatchQuery} /> Query
              <em className={styles.vectorNote}>head {attention.head_index}</em>
            </span>
            <VectorCanvas grid={attention.q} colorKey="query" label="Query vectors" highlight={highlight} onHoverToken={onHighlight} height={64} />
          </div>
          <div className={styles.vectorCard}>
            <span className={styles.vectorLabel}>
              <i className={styles.swatchKey} /> Key
              <em className={styles.vectorNote}>KV {attention.kv_head_index}</em>
            </span>
            <VectorCanvas grid={attention.k} colorKey="key" label="Key vectors" highlight={highlight} height={64} />
          </div>
          <div className={styles.vectorCard}>
            <span className={styles.vectorLabel}>
              <i className={styles.swatchValue} /> Value
              <em className={styles.vectorNote}>KV {attention.kv_head_index}</em>
            </span>
            <VectorCanvas grid={attention.v} colorKey="value" label="Value vectors" highlight={highlight} height={64} />
          </div>
          <p className={styles.vectorExplain} title={attention.kind === "mha"
            ? "Every query head owns its own key and value head."
            : "Query heads are drawn from their group's KV head; the values shown are the shared ones, not copies."}>
            {attention.kind === "mha"
              ? attention.n_heads + " Q heads, " + attention.n_kv_heads + " KV heads — one each."
              : attention.n_heads + " Q heads share " + attention.n_kv_heads + " KV — " + attention.group_size + " queries per KV head."}
          </p>
        </div>
      ) : (
        <p className={styles.columnEmpty}>Run the model to project its activations into queries, keys and values.</p>
      )}
    </Column>
  );
}
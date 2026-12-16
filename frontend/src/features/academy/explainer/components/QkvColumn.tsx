"use client";

import { useState } from "react";
import type { AttentionDetail } from "../types";
import { Column } from "./Column";
import { VectorCanvas } from "./VectorCanvas";
import { QkvAnimationModal } from "./QkvAnimationModal";
import styles from "../explainer.module.css";

interface QkvColumnProps {
  attention: AttentionDetail | null;
  tokens?: string[];
  reducedMotion?: boolean;
  active: boolean;
  highlight: number | null;
  onHighlight: (index: number | null) => void;
  onInfo: () => void;
}

export function QkvColumn({
  attention,
  tokens = [],
  reducedMotion = false,
  active,
  highlight,
  onHighlight,
  onInfo,
}: QkvColumnProps) {
  const [ropeView, setRopeView] = useState<"post" | "pre">("post");
  const [selectedToken, setSelectedToken] = useState<number | null>(null);
  const hasRopeDelta = Boolean(attention?.rope && attention?.q_pre_rope && attention?.k_pre_rope);
  const qGrid = attention ? (ropeView === "pre" && attention.q_pre_rope ? attention.q_pre_rope : attention.q) : null;
  const kGrid = attention ? (ropeView === "pre" && attention.k_pre_rope ? attention.k_pre_rope : attention.k) : null;
  const caption = attention
    ? attention.kind.toUpperCase() +
      " · " +
      attention.n_heads +
      "Q / " +
      attention.n_kv_heads +
      "KV" +
      (attention.rope ? " · RoPE" : "")
    : "Q · K · V projections";

  return (
    <Column id="qkv" flowAnchor="qkv" title="Q · K · V" caption={caption} active={active} dimmed={false} onInfo={onInfo}>
      {attention && qGrid && kGrid ? (
        <div className={styles.qkvBody}>
          {attention.rope || attention.kind !== "mha" ? (
            <div className={styles.archPillRow}>
              {attention.rope ? <span className={styles.archBadge}>RoPE rotated Q/K</span> : null}
              {attention.kind !== "mha" ? (
                <span className={[styles.archBadge, styles.archBadgeAccent].join(" ")}>
                  {attention.group_size}× smaller KV cache
                </span>
              ) : null}
            </div>
          ) : null}

          {hasRopeDelta ? (
            <div className={styles.viewSwitch} role="group" aria-label="RoPE rotation view">
              <button
                type="button"
                aria-pressed={ropeView === "post"}
                className={[styles.viewButton, ropeView === "post" ? styles.viewButtonActive : ""].join(" ")}
                onClick={() => setRopeView("post")}
              >
                Post-RoPE
              </button>
              <button
                type="button"
                aria-pressed={ropeView === "pre"}
                className={[styles.viewButton, ropeView === "pre" ? styles.viewButtonActive : ""].join(" ")}
                onClick={() => setRopeView("pre")}
              >
                Pre-RoPE
              </button>
            </div>
          ) : null}

          <div className={styles.vectorCard}>
            <span className={styles.vectorLabel}>
              <i className={styles.swatchQuery} /> Query
              <em className={styles.vectorNote}>
                head {attention.head_index} · {attention.projections.q_out_features}-d
              </em>
            </span>
            <VectorCanvas grid={qGrid} colorKey="query" label="Query vectors" highlight={highlight} onHoverToken={onHighlight} onSelectToken={setSelectedToken} height={64} />
          </div>
          <div className={styles.vectorCard}>
            <span className={styles.vectorLabel}>
              <i className={styles.swatchKey} /> Key
              <em className={styles.vectorNote}>
                KV {attention.kv_head_index} · {attention.projections.k_out_features}-d
              </em>
            </span>
            <VectorCanvas grid={kGrid} colorKey="key" label="Key vectors" highlight={highlight} onHoverToken={onHighlight} onSelectToken={setSelectedToken} height={64} />
          </div>
          <div className={styles.vectorCard}>
            <span className={styles.vectorLabel}>
              <i className={styles.swatchValue} /> Value
              <em className={styles.vectorNote}>
                KV {attention.kv_head_index} · {attention.projections.v_out_features}-d
              </em>
            </span>
            <VectorCanvas grid={attention.v} colorKey="value" label="Value vectors" highlight={highlight} onHoverToken={onHighlight} onSelectToken={setSelectedToken} height={64} />
          </div>
          <p className={styles.vectorExplain} title={attention.kind === "mha"
            ? "Every query head owns its own key and value head."
            : "Query heads are drawn from their group's KV head; the values shown are the shared ones, not copies."}>
            {attention.kind === "mha"
              ? attention.n_heads + " Q heads, " + attention.n_kv_heads + " KV heads — one each. Click any band to animate."
              : attention.n_heads + " Q heads share " + attention.n_kv_heads + " KV — " + attention.group_size + " queries per KV head. Click any band to animate."}
          </p>
        </div>
      ) : (
        <p className={styles.columnEmpty}>Run the model to project its activations into queries, keys and values.</p>
      )}
      {attention && selectedToken !== null ? (
        <QkvAnimationModal
          attention={attention}
          tokenIndex={selectedToken}
          tokenText={tokens[selectedToken] ?? `#${selectedToken}`}
          reducedMotion={reducedMotion}
          onClose={() => setSelectedToken(null)}
        />
      ) : null}
    </Column>
  );
}
"use client";

import { useState } from "react";
import type { MlpPart } from "../stages";
import type { MlpDetail } from "../types";
import { Column } from "./Column";
import { VectorCanvas } from "./VectorCanvas";
import { MlpAnimationModal } from "./MlpAnimationModal";
import styles from "../explainer.module.css";

interface MlpColumnProps {
  mlp: MlpDetail | null;
  tokens?: string[];
  reducedMotion?: boolean;
  active: boolean;
  stagePart: MlpPart | null;
  highlight: number | null;
  onHighlight: (index: number | null) => void;
  onInfo: () => void;
}

export function MlpColumn({
  mlp,
  tokens = [],
  reducedMotion = false,
  active,
  stagePart,
  highlight,
  onHighlight,
  onInfo,
}: MlpColumnProps) {
  const [selectedToken, setSelectedToken] = useState<number | null>(null);
  const isGated = mlp ? mlp.kind === "swiglu" || mlp.kind === "geglu" : false;
  const caption = mlp
    ? (mlp.activation_name ?? mlp.kind) + (mlp.expanded ? " · " + mlp.expanded.dims + "-d hidden" : "")
    : "Feed-forward network";

  return (
    <Column id="mlp" flowAnchor="mlp" title="MLP" caption={caption} active={active} dimmed={false} onInfo={onInfo}>
      {mlp ? (
        <div className={styles.mlpBody}>
          <div className={styles.archPillRow}>
            <span className={[styles.archBadge, isGated ? styles.archBadgeAccent : ""].join(" ")}>
              {mlp.kind === "geglu"
                ? "GeGLU · 2-Branch (GELU Gate ⊙ Up)"
                : isGated
                  ? "SwiGLU · 2-Branch (SiLU Gate ⊙ Up)"
                  : "GELU · 1-Branch FFN"}
            </span>
          </div>
          <div className={[styles.vectorCard, stagePart === "input" ? styles.vectorCardFocus : ""].join(" ")}>
            <span className={styles.vectorLabel}>Input</span>
            {mlp.input ? (
              <VectorCanvas grid={mlp.input} colorKey="mlp" label="MLP input vectors" highlight={highlight} onHoverToken={onHighlight} onSelectToken={setSelectedToken} height={44} />
            ) : null}
          </div>

          {isGated ? (
            <>
              <div className={styles.mlpGateRow}>
                <div className={[styles.vectorCard, stagePart === "gate" ? styles.vectorCardFocus : ""].join(" ")}>
                  <span className={styles.vectorLabel}>
                    Gate {mlp.activation_name ? "· " + mlp.activation_name : ""}
                  </span>
                  {mlp.gate ? <VectorCanvas grid={mlp.gate} colorKey="mlp" label="Activated gate branch" highlight={highlight} onHoverToken={onHighlight} onSelectToken={setSelectedToken} height={44} /> : null}
                </div>
                <div className={[styles.vectorCard, stagePart === "up" ? styles.vectorCardFocus : ""].join(" ")}>
                  <span className={styles.vectorLabel}>Up</span>
                  {mlp.up ? <VectorCanvas grid={mlp.up} colorKey="mlp" label="Up branch" highlight={highlight} onHoverToken={onHighlight} onSelectToken={setSelectedToken} height={44} /> : null}
                </div>
              </div>
              <div className={[styles.vectorCard, stagePart === "expanded" ? styles.vectorCardFocus : ""].join(" ")}>
                <span className={styles.vectorLabel}>Gate × Up</span>
                {mlp.formula ? (
                  <em className={styles.formulaLine} title={mlp.formula}>
                    {mlp.formula}
                  </em>
                ) : null}
                {mlp.expanded ? <VectorCanvas grid={mlp.expanded} colorKey="mlp" label="Expanded hidden representation" highlight={highlight} onHoverToken={onHighlight} onSelectToken={setSelectedToken} height={44} /> : null}
              </div>
            </>
          ) : (
            <div className={[styles.vectorCard, stagePart === "expanded" ? styles.vectorCardFocus : ""].join(" ")}>
              <span className={styles.vectorLabel}>
                Hidden layer {mlp.activation_name ? "· " + mlp.activation_name : ""}
              </span>
              {mlp.formula ? (
                <em className={styles.formulaLine} title={mlp.formula}>
                  {mlp.formula}
                </em>
              ) : null}
              {mlp.expanded ? <VectorCanvas grid={mlp.expanded} colorKey="mlp" label="Activated hidden layer" highlight={highlight} onHoverToken={onHighlight} onSelectToken={setSelectedToken} height={44} /> : null}
            </div>
          )}

          <div className={[styles.vectorCard, stagePart === "output" ? styles.vectorCardFocus : ""].join(" ")}>
            <span className={styles.vectorLabel}>Down projection</span>
            {mlp.output ? <VectorCanvas grid={mlp.output} colorKey="residual" label="MLP output vectors" highlight={highlight} onHoverToken={onHighlight} onSelectToken={setSelectedToken} height={44} /> : null}
          </div>

          <p className={styles.vectorExplain}>
            {mlp.note ? mlp.note + " " : ""}Click any band to animate activation & gating.
          </p>
        </div>
      ) : (
        <p className={styles.columnEmpty}>The feed-forward activations appear after a forward pass.</p>
      )}
      {mlp && selectedToken !== null ? (
        <MlpAnimationModal
          mlp={mlp}
          tokenIndex={selectedToken}
          tokenText={tokens[selectedToken] ?? `#${selectedToken}`}
          reducedMotion={reducedMotion}
          onClose={() => setSelectedToken(null)}
        />
      ) : null}
    </Column>
  );
}
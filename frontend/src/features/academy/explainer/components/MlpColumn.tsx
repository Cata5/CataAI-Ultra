"use client";

import type { MlpPart } from "../stages";
import type { MlpDetail } from "../types";
import { Column } from "./Column";
import { VectorCanvas } from "./VectorCanvas";
import styles from "../explainer.module.css";

interface MlpColumnProps {
  mlp: MlpDetail | null;
  active: boolean;
  stagePart: MlpPart | null;
  highlight: number | null;
  onHighlight: (index: number | null) => void;
  onInfo: () => void;
}

export function MlpColumn({ mlp, active, stagePart, highlight, onHighlight, onInfo }: MlpColumnProps) {
  const isGated = mlp ? mlp.kind === "swiglu" || mlp.kind === "geglu" : false;
  const caption = mlp
    ? (mlp.activation_name ?? mlp.kind) + (mlp.expanded ? " · " + mlp.expanded.dims + "-d hidden" : "")
    : "Feed-forward network";

  return (
    <Column id="mlp" flowAnchor="mlp" title="MLP" caption={caption} active={active} dimmed={false} onInfo={onInfo}>
      {mlp ? (
        <div className={styles.mlpBody}>
          <div className={[styles.vectorCard, stagePart === "input" ? styles.vectorCardFocus : ""].join(" ")}>
            <span className={styles.vectorLabel}>Input</span>
            {mlp.input ? (
              <VectorCanvas grid={mlp.input} colorKey="mlp" label="MLP input vectors" highlight={highlight} onHoverToken={onHighlight} height={44} />
            ) : null}
          </div>

          {isGated ? (
            <>
              <div className={styles.mlpGateRow}>
                <div className={[styles.vectorCard, stagePart === "gate" ? styles.vectorCardFocus : ""].join(" ")}>
                  <span className={styles.vectorLabel}>
                    Gate {mlp.activation_name ? "· " + mlp.activation_name : ""}
                  </span>
                  {mlp.gate ? <VectorCanvas grid={mlp.gate} colorKey="mlp" label="Activated gate branch" height={44} /> : null}
                </div>
                <div className={[styles.vectorCard, stagePart === "up" ? styles.vectorCardFocus : ""].join(" ")}>
                  <span className={styles.vectorLabel}>Up</span>
                  {mlp.up ? <VectorCanvas grid={mlp.up} colorKey="mlp" label="Up branch" height={44} /> : null}
                </div>
              </div>
              <div className={[styles.vectorCard, stagePart === "expanded" ? styles.vectorCardFocus : ""].join(" ")}>
                <span className={styles.vectorLabel}>Gate × Up</span>
                {mlp.formula ? (
                  <em className={styles.formulaLine} title={mlp.formula}>
                    {mlp.formula}
                  </em>
                ) : null}
                {mlp.expanded ? <VectorCanvas grid={mlp.expanded} colorKey="mlp" label="Expanded hidden representation" height={44} /> : null}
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
              {mlp.expanded ? <VectorCanvas grid={mlp.expanded} colorKey="mlp" label="Activated hidden layer" height={44} /> : null}
            </div>
          )}

          <div className={[styles.vectorCard, stagePart === "output" ? styles.vectorCardFocus : ""].join(" ")}>
            <span className={styles.vectorLabel}>Down projection</span>
            {mlp.output ? <VectorCanvas grid={mlp.output} colorKey="residual" label="MLP output vectors" height={44} /> : null}
          </div>

          {mlp.note ? <p className={styles.vectorExplain}>{mlp.note}</p> : null}
        </div>
      ) : (
        <p className={styles.columnEmpty}>The feed-forward activations appear after a forward pass.</p>
      )}
    </Column>
  );
}
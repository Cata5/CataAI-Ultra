"use client";

import type { LayerDetail, ModelDescription } from "../types";
import { Column } from "./Column";
import { shortNumber } from "../format";
import { VectorCanvas } from "./VectorCanvas";
import styles from "../explainer.module.css";

interface NormColumnProps {
  layer: LayerDetail | null;
  model: ModelDescription | null;
  active: boolean;
  highlight: number | null;
  onHighlight: (index: number | null) => void;
  onInfo: () => void;
}

function isAllZero(grid: LayerDetail["conv"]): boolean {
  if (!grid) return true;
  return grid.rows.every((row) => row.every((value) => Math.abs(value) < 1e-9));
}

export function NormColumn({ layer, model, active, highlight, onHighlight, onInfo }: NormColumnProps) {
  const caption = model
    ? model.norm_type.replace("_", " ") + (layer ? " · residual ×" + shortNumber(layer.residual_scale, 4) : "")
    : "Pre-attention norm";

  return (
    <Column id="norm" flowAnchor="norm" title="Norm" caption={caption} active={active} dimmed={false} onInfo={onInfo}>
      {layer?.norm1 ? (
        <div className={styles.vectorCard}>
          <span className={styles.vectorLabel}>
            Normalised input
            <em className={styles.vectorNote}>{layer.pre_norm ? "pre-norm" : "post-norm"}</em>
          </span>
          <VectorCanvas
            grid={layer.norm1}
            colorKey="embedding"
            label="Normalised activations feeding attention"
            highlight={highlight}
            onHoverToken={onHighlight}
            height={72}
          />
        </div>
      ) : (
        <p className={styles.columnEmpty}>Normalised activations appear after a forward pass.</p>
      )}
      {layer?.conv && isAllZero(layer.conv) ? (
        <p className={styles.vectorExplain}>
          Conv returned exactly zero on every dimension — drawn as-is, not hidden.
        </p>
      ) : layer?.conv ? (
        <div className={styles.vectorCard}>
          <span className={styles.vectorLabel}>
            Conv
            <em className={styles.vectorNote}>kernel {model?.kernel_size ?? "?"}</em>
          </span>
          <VectorCanvas grid={layer.conv} colorKey="value" label="Local convolution output" height={44} />
        </div>
      ) : model?.local_conv ? (
        <p className={styles.vectorExplain}>
          This network mixes a depthwise convolution into the block, but its activations were not captured for this layer.
        </p>
      ) : null}
    </Column>
  );
}
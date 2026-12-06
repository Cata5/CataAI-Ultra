"use client";

import type { ExplainerPayload } from "../types";
import styles from "../explainer.module.css";

interface LayerRailProps {
  payload: ExplainerPayload | null;
  onSelect: (index: number) => void;
  busy: boolean;
}

export function LayerRail({ payload, onSelect, busy }: LayerRailProps) {
  if (!payload) return null;
  const layers = payload.layers;
  const max = layers.reduce((value, layer) => Math.max(value, layer.delta_norm ?? 0), 1e-6);
  return (
    <div className={styles.layerRail} role="group" aria-label="Layers">
      <span className={styles.railTitle}>
        Layers <em className={styles.railNote}>{payload.model.n_layers} blocks in this network</em>
      </span>
      <ol className={styles.layerList}>
        {layers.map((layer) => (
          <li key={layer.index}>
            <button
              type="button"
              className={[styles.layerButton, layer.index === payload.layer_index ? styles.layerButtonActive : ""].join(" ")}
              onClick={() => onSelect(layer.index)}
              disabled={busy}
              aria-pressed={layer.index === payload.layer_index}
              title={"Layer " + layer.index + " · output norm " + (layer.output_norm ?? 0).toFixed(2) + " · delta " + (layer.delta_norm ?? 0).toFixed(2)}
            >
              <span className={styles.layerIndex}>{layer.index}</span>
              <span
                className={styles.layerBar}
                style={{ height: Math.max(3, ((layer.delta_norm ?? 0) / max) * 100) + "%" }}
              />
            </button>
          </li>
        ))}
      </ol>
    </div>
  );
}

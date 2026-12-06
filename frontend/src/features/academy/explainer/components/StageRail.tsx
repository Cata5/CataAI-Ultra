"use client";

import { STAGES, type Stage } from "../stages";
import styles from "../explainer.module.css";

interface StageRailProps {
  activeId: string;
  onSelect: (stage: Stage) => void;
  playing: boolean;
  onTogglePlay: () => void;
  demo: boolean;
}

export function StageRail({ activeId, onSelect, playing, onTogglePlay, demo }: StageRailProps) {
  return (
    <nav className={styles.stageRail} aria-label="Forward pass stages">
      <div className={styles.stageRailHead}>
        <span className={styles.railTitle}>Forward pass</span>
        {demo ? (
          <button type="button" className={styles.ghostButton} onClick={onTogglePlay} aria-pressed={playing}>
            {playing ? "Pause tour" : "Play tour"}
          </button>
        ) : null}
      </div>
      <ol className={styles.stageList}>
        {STAGES.map((stage) => (
          <li key={stage.id}>
            <button
              type="button"
              className={[styles.stageButton, stage.id === activeId ? styles.stageButtonActive : ""].join(" ")}
              onClick={() => onSelect(stage)}
              aria-current={stage.id === activeId ? "step" : undefined}
              title={stage.title}
            >
              <span className={styles.stageIndex}>{stage.index}</span>
              <span className={styles.stageLabel}>{stage.label}</span>
            </button>
          </li>
        ))}
      </ol>
    </nav>
  );
}

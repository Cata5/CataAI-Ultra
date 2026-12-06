"use client";

import type { ReactNode } from "react";
import type { ColumnId } from "../stages";
import styles from "../explainer.module.css";

interface ColumnProps {
  id: ColumnId;
  flowAnchor: string;
  title: string;
  caption: string;
  active: boolean;
  dimmed: boolean;
  onInfo?: () => void;
  children: ReactNode;
  expanded?: boolean;
  onToggle?: () => void;
}

export function Column({ id, flowAnchor, title, caption, active, dimmed, onInfo, children, expanded, onToggle }: ColumnProps) {
  const classes = [styles.column, active ? styles.columnActive : "", dimmed ? styles.columnDimmed : ""].filter(Boolean).join(" ");
  return (
    <section className={classes} data-column={id} data-flow={flowAnchor} aria-current={active ? "step" : undefined}>
      <header className={styles.columnHeader}>
        <div>
          <h3 className={styles.columnTitle}>{title}</h3>
          <p className={styles.columnCaption}>{caption}</p>
        </div>
        <div className={styles.columnActions}>
          {onToggle ? (
            <button type="button" className={styles.ghostButton} onClick={onToggle} aria-expanded={expanded}>
              {expanded ? "Collapse" : "Expand"}
            </button>
          ) : null}
          {onInfo ? (
            <button type="button" className={styles.iconButton} onClick={onInfo} aria-label={"Read about " + title}>
              ?
            </button>
          ) : null}
        </div>
      </header>
      {children}
    </section>
  );
}

"use client";

import { pageById } from "../textbook";
import type { ExplainerPayload } from "../types";
import styles from "../explainer.module.css";

interface TextbookPanelProps {
  pageId: string | null;
  payload: ExplainerPayload | null;
  onClose: () => void;
}

export function TextbookPanel({ pageId, payload, onClose }: TextbookPanelProps) {
  const page = pageById(pageId);
  if (!page) return null;
  const skipped = payload && page.skippedFor ? page.skippedFor(payload) : null;
  const applies = page.applies ? (payload ? page.applies(payload) : true) : true;

  return (
    <aside className={styles.textbook} aria-label="Textbook">
      <header className={styles.textbookHeader}>
        <h3>{page.title}</h3>
        <button type="button" className={styles.iconButton} onClick={onClose} aria-label="Close the textbook panel">
          ✕
        </button>
      </header>
      <p className={styles.textbookLead}>{page.lead}</p>
      <div className={styles.textbookBody}>
        {page.body.map((paragraph) => (
          <p key={paragraph.slice(0, 24)}>{paragraph}</p>
        ))}
      </div>
      {skipped ? <p className={styles.textbookCaution}>{skipped}</p> : null}
      {!skipped && !applies ? (
        <p className={styles.textbookCaution}>This page explains a variant the loaded model does not use.</p>
      ) : null}
      {page.look ? (
        <p className={styles.textbookLook}>
          <strong>Look at the diagram:</strong> {page.look}
        </p>
      ) : null}
    </aside>
  );
}

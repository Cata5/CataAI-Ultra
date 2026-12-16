"use client";

import { useEffect, useMemo } from "react";
import katex from "katex";
import "katex/dist/katex.min.css";
import { pageById } from "../textbook";
import type { ExplainerPayload } from "../types";
import styles from "../explainer.module.css";

interface TextbookPanelProps {
  pageId: string | null;
  payload: ExplainerPayload | null;
  onClose: () => void;
}

function escapeHtml(text: string): string {
  return text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function renderInlineMathHtml(text: string): string {
  const parts = text.split(/(\$[^$]+\$)/g);
  return parts
    .map((part) => {
      if (part.startsWith("$") && part.endsWith("$") && part.length > 2) {
        const expr = part.slice(1, -1);
        try {
          return katex.renderToString(expr, {
            displayMode: false,
            throwOnError: false,
            strict: false,
          });
        } catch {
          return escapeHtml(part);
        }
      }
      return escapeHtml(part);
    })
    .join("");
}

export function TextbookPanel({ pageId, payload, onClose }: TextbookPanelProps) {
  const variant = payload?.layer?.attention_streams
    ? "encdec"
    : payload &&
        (payload.model.attention_kind === "gqa" ||
          payload.model.ffn_kind === "swiglu" ||
          payload.embeddings.position_kind === "rope")
      ? "modern"
      : "classic";
  const page = pageById(pageId, variant);

  useEffect(() => {
    if (!page) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [page, onClose]);

  const formulaHtml = useMemo(() => {
    if (!page?.formula?.equation) return null;
    try {
      return katex.renderToString(page.formula.equation, {
        displayMode: true,
        throwOnError: false,
        strict: false,
      });
    } catch {
      return null;
    }
  }, [page?.formula?.equation]);

  const symbolsHtml = useMemo(() => {
    if (!page?.formula?.symbols) return null;
    return renderInlineMathHtml(page.formula.symbols);
  }, [page?.formula?.symbols]);

  if (!page) return null;
  const skipped = payload && page.skippedFor ? page.skippedFor(payload) : null;
  const applies = page.applies ? (payload ? page.applies(payload) : true) : true;

  return (
    <div
      className={styles.textbookBackdrop}
      role="presentation"
      onClick={(event) => {
        if (event.target === event.currentTarget) onClose();
      }}
    >
      <aside
        className={styles.textbook}
        role="dialog"
        aria-modal="true"
        aria-label={page.title}
      >
        <header className={styles.textbookHeader}>
          <h3>{page.title}</h3>
          <button type="button" className={styles.iconButton} onClick={onClose} aria-label="Close the textbook panel">
            ✕
          </button>
        </header>
        <p className={styles.textbookLead}>{page.lead}</p>
        {page.formula ? (
          <div className={styles.textbookFormula}>
            <span className={styles.textbookFormulaLabel}>Mathematical Formula</span>
            {formulaHtml ? (
              <div
                className={styles.textbookEquation}
                dangerouslySetInnerHTML={{ __html: formulaHtml }}
              />
            ) : (
              <code className={styles.textbookEquation}>{page.formula.equation}</code>
            )}
            {symbolsHtml ? (
              <span
                className={styles.textbookSymbols}
                dangerouslySetInnerHTML={{ __html: symbolsHtml }}
              />
            ) : (
              <span className={styles.textbookSymbols}>{page.formula.symbols}</span>
            )}
          </div>
        ) : null}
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
    </div>
  );
}

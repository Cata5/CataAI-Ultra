"use client";

import { useLayoutEffect, useRef, useState } from "react";
import gsap from "gsap";
import { Flip } from "gsap/Flip";
import type { ExplainerPayload } from "../types";
import { Column } from "./Column";
import { VectorCanvas } from "./VectorCanvas";
import { TokenEmbeddingModal } from "./TokenEmbeddingModal";
import styles from "../explainer.module.css";

if (typeof window !== "undefined") {
  gsap.registerPlugin(Flip);
}

interface EmbeddingColumnProps {
  payload: ExplainerPayload | null;
  active: boolean;
  highlight: number | null;
  onHighlight: (index: number | null) => void;
  onSelectToken?: (index: number) => void;
  onInfo: () => void;
  reducedMotion: boolean;
}

export function EmbeddingColumn({ payload, active, highlight, onHighlight, onSelectToken, onInfo, reducedMotion }: EmbeddingColumnProps) {
  const [expanded, setExpanded] = useState(false);
  const [localSelected, setLocalSelected] = useState<number | null>(null);
  const selectToken = (index: number) => {
    if (onSelectToken) onSelectToken(index);
    else setLocalSelected(index);
  };
  const containerRef = useRef<HTMLDivElement | null>(null);
  const flipState = useRef<ReturnType<typeof Flip.getState> | null>(null);
  const embeddings = payload?.embeddings;

  const toggle = () => {
    if (!reducedMotion && containerRef.current) {
      flipState.current = Flip.getState(containerRef.current.querySelectorAll("[data-flip-card]"));
    }
    setExpanded((value) => !value);
  };

  useLayoutEffect(() => {
    if (!flipState.current) return;
    Flip.from(flipState.current, { duration: reducedMotion ? 0 : 0.5, ease: "power2.inOut", absolute: true });
    flipState.current = null;
  }, [expanded, reducedMotion]);

  return (
    <Column
      id="embedding"
      flowAnchor="embedding"
      title="Embedding"
      caption={
        embeddings
          ? embeddings.token.dims + "-d vectors" + (embeddings.token.sampled ? " (sampled)" : "") + " · " + embeddings.position_kind
          : "Token + position vectors"
      }
      active={active}
      dimmed={false}
      onInfo={onInfo}
      expanded={expanded}
      onToggle={toggle}
    >
      <div ref={containerRef} className={styles.embeddingBody}>
        {embeddings && !embeddings.position_is_additive ? (
          <div className={styles.archPillRow}>
            <span className={styles.archBadge}>No W_P · RoPE in Attention</span>
          </div>
        ) : null}
        <div data-flip-card className={styles.vectorCard}>
          <span className={styles.vectorLabel}>
            Input vectors
            {embeddings ? <em className={styles.vectorNote}>click a band</em> : null}
          </span>
          {embeddings ? (
            <VectorCanvas
              grid={embeddings.input}
              colorKey="embedding"
              label={"Input embedding vectors for " + embeddings.input.rows.length + " tokens"}
              highlight={highlight}
              onHoverToken={onHighlight}
              onSelectToken={selectToken}
            />
          ) : (
            <p className={styles.columnEmpty}>Embedding activations appear after a forward pass.</p>
          )}
        </div>
        {expanded ? (
          <>
            <div data-flip-card className={styles.vectorCard}>
              <span className={styles.vectorLabel}>Token part</span>
              {embeddings ? (
                <VectorCanvas grid={embeddings.token} colorKey="embedding" label="Token embedding rows" highlight={highlight} onHoverToken={onHighlight} onSelectToken={selectToken} height={54} />
              ) : null}
            </div>
            <div data-flip-card className={styles.vectorCard}>
              <span className={styles.vectorLabel}>
                Position part
                {embeddings && !embeddings.position_is_additive ? <em className={styles.vectorNote}>n/a</em> : null}
              </span>
              {embeddings ? (
                embeddings.position_is_additive ? (
                  <VectorCanvas grid={embeddings.position} colorKey="residual" label="Additive position vectors" highlight={highlight} onHoverToken={onHighlight} onSelectToken={selectToken} height={54} />
                ) : (
                  <p className={styles.vectorExplain}>
                    {embeddings.rope_note ||
                      "This model rotates queries and keys instead of adding a position vector, so there is nothing to add here."}
                  </p>
                )
              ) : null}
            </div>
          </>
        ) : null}
      </div>
      {payload && localSelected !== null ? (
        <TokenEmbeddingModal
          payload={payload}
          tokenIndex={localSelected}
          reducedMotion={reducedMotion}
          onClose={() => setLocalSelected(null)}
        />
      ) : null}
    </Column>
  );
}

"use client";

import { useEffect, useRef, useState } from "react";
import gsap from "gsap";
import type { Candidate, SamplingOptions } from "../sampling";
import { Column } from "./Column";
import { OutputLogitsModal } from "./OutputLogitsModal";
import styles from "../explainer.module.css";

interface OutputColumnProps {
  candidates: Candidate[];
  sampled: Candidate | null;
  sampling: SamplingOptions;
  active: boolean;
  reducedMotion: boolean;
  highlight: number | null;
  onHighlight: (index: number | null) => void;
  onInfo: () => void;
  hasLogits: boolean;
}

export function OutputColumn({
  candidates,
  sampled,
  sampling,
  active,
  reducedMotion,
  highlight,
  onHighlight,
  onInfo,
  hasLogits,
}: OutputColumnProps) {
  const listRef = useRef<HTMLOListElement | null>(null);
  const [selectedCandidate, setSelectedCandidate] = useState<Candidate | null>(null);

  useEffect(() => {
    const list = listRef.current;
    if (!list || reducedMotion) return;
    const bars = list.querySelectorAll("[data-bar]");
    gsap.fromTo(
      bars,
      { scaleY: 0.2, opacity: 0.4 },
      { scaleY: 1, opacity: 1, duration: 0.45, ease: "power2.out", stagger: 0.04, transformOrigin: "left center" },
    );
  }, [candidates.map((candidate) => candidate.id + ":" + candidate.probability.toFixed(4)).join("|"), reducedMotion]);

  const max = candidates.reduce((value, candidate) => Math.max(value, candidate.probability), 1e-6);

  return (
    <Column
      id="output"
      flowAnchor="output"
      title="Next token"
      caption={hasLogits ? "top-" + (sampling.topK ?? candidates.length) + " · T " + sampling.temperature.toFixed(2) : "logits"}
      active={active}
      dimmed={false}
      onInfo={onInfo}
    >
      {hasLogits && candidates.length ? (
        <div className={styles.outputBody}>
          <div className={styles.sampledToken}>
            <span className={styles.sampledLabel}>Sampled</span>
            <span className={styles.sampledValue}>{sampled ? sampled.token.replace(/ /g, "·") || "∅" : "—"}</span>
            <span className={styles.sampledMeta}>{sampled ? "#" + sampled.id + " · " + (sampled.probability * 100).toFixed(1) + "%" : ""}</span>
          </div>
          <ol ref={listRef} className={styles.probList}>
            {candidates.map((candidate) => (
              <li
                key={candidate.id}
                className={[styles.probRow, highlight !== null && sampled?.id === candidate.id ? styles.probRowActive : ""].join(" ")}
                style={{ cursor: "pointer" }}
                title="Click to animate logit → temperature → softmax"
                onMouseEnter={() => onHighlight(null)}
                onClick={() => setSelectedCandidate(candidate)}
              >
                <span className={styles.probToken}>{candidate.token.replace(/ /g, "·") || "∅"}</span>
                <span className={styles.probTrack}>
                  <span
                    data-bar
                    className={styles.probBar}
                    style={{ width: Math.max(1.5, (candidate.probability / max) * 100) + "%" }}
                  />
                </span>
                <span className={styles.probValue}>{(candidate.probability * 100).toFixed(1)}%</span>
              </li>
            ))}
          </ol>
          <p className={styles.vectorExplain}>
            Click any candidate bar to animate logits → T scaling → softmax. Sliders update probabilities live without re-running the model.
          </p>
        </div>
      ) : (
        <p className={styles.columnEmpty}>
          {hasLogits ? "No tokens survived the current top-k / top-p settings." : "Real logits require a forward pass: pick Live model and run a prompt."}
        </p>
      )}
      {selectedCandidate !== null && candidates.length > 0 ? (
        <OutputLogitsModal
          candidates={candidates}
          selectedCandidate={selectedCandidate}
          sampling={sampling}
          reducedMotion={reducedMotion}
          onClose={() => setSelectedCandidate(null)}
        />
      ) : null}
    </Column>
  );
}

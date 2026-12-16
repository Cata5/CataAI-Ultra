"use client";

import { displayToken } from "../format";
import type { ExplainerPayload } from "../types";
import { Column } from "./Column";
import styles from "../explainer.module.css";

interface TokensColumnProps {
  payload: ExplainerPayload | null;
  active: boolean;
  highlight: number | null;
  onHighlight: (index: number | null) => void;
  onSelectToken?: (index: number) => void;
  onInfo: () => void;
}

export function TokensColumn({ payload, active, highlight, onHighlight, onSelectToken, onInfo }: TokensColumnProps) {
  const texts = payload?.tokenizer.token_text ?? [];
  return (
    <Column
      id="input"
      flowAnchor="tokens"
      title="Input"
      caption={payload ? payload.tokens.count + " tokens · click any token" : "Prompt tokens"}
      active={active}
      dimmed={false}
      onInfo={onInfo}
    >
      {payload ? (
        <ol className={styles.tokenList}>
          {texts.map((text, index) => (
            <li key={index}>
              <button
                type="button"
                className={[styles.tokenChip, highlight === index ? styles.tokenChipActive : ""].join(" ")}
                onMouseEnter={() => onHighlight(index)}
                onMouseLeave={() => onHighlight(null)}
                onFocus={() => onHighlight(index)}
                onBlur={() => onHighlight(null)}
                onClick={() => onSelectToken?.(index)}
                title="Click to animate how this token becomes embedding lines"
              >
                <span className={styles.tokenText}>{displayToken(text)}</span>
                <span className={styles.tokenId}>{payload.tokens.ids[index]}</span>
              </button>
            </li>
          ))}
        </ol>
      ) : (
        <p className={styles.columnEmpty}>Run a prompt to tokenise it with the bundled BPE vocabulary.</p>
      )}
    </Column>
  );
}
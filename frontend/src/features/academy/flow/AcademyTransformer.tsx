"use client";

/**
 * Top-level Academy Transformer view: the flow diagram, the expanded stage
 * detail, and the live/exploration data source, wired together.
 *
 * Replaces the previous static "Walkthrough" cards. It is deliberately the same
 * surface the reference devotes its whole page to.
 */

import { useMemo, useState } from "react";
import type { NormalizedArchitecture } from "../architecture";
import { useTokenizedText } from "../useTokenizedText";
import { flowFromArchitecture, type FlowStage } from "./model";
import { AcademyFlow } from "./AcademyFlow";
import { StageDetail } from "./StageDetail";
import { useAcademyData } from "./useAcademyData";
import styles from "./flow.module.css";

interface AcademyTransformerProps {
  arch: NormalizedArchitecture;
  prompt?: string;
  checkpoint?: string | null;
}

export function AcademyTransformer({ arch, prompt = "Data visualization empowers users to", checkpoint = null }: AcademyTransformerProps) {
  const [expanded, setExpanded] = useState<FlowStage>("tokens");
  const [layer, setLayer] = useState(0);
  const [head, setHead] = useState(0);
  const [cell, setCell] = useState({ row: 0, col: 0 });

  const flow = useMemo(() => flowFromArchitecture(arch), [arch]);
  const tokenizer = useTokenizedText(prompt);
  const tokenText = useMemo(() => tokenizer.tokens.map((token) => token.text), [tokenizer.tokens]);

  // Keep the selected head valid when the architecture changes.
  const safeHead = Math.min(head, Math.max(0, flow.nQ - 1));

  const { state, attention } = useAcademyData(arch, {
    checkpoint,
    prompt,
    layer,
    head: safeHead,
    tokens: tokenizer.tokens,
  });

  return (
    <div className={styles.shell}>
      <ModeBanner mode={state.mode} error={state.error} schematic={state.schematic} loading={state.loading} onRetry={state.refresh} tokenApproximate={tokenizer.approximate} />
      <AcademyFlow
        arch={arch}
        flow={flow}
        tokens={tokenText}
        onExpand={setExpanded}
        expanded={expanded === "tokens" ? null : expanded}
        layer={Math.min(layer, flow.nLayers - 1)}
        onLayerChange={setLayer}
        animationNonce={layer}
      />
      {expanded !== "tokens" && (
        <StageDetail
          stage={expanded}
          arch={arch}
          flow={flow}
          attention={attention}
          mode={state.mode}
          layer={layer}
          head={safeHead}
          onHeadChange={setHead}
          selectedCell={cell}
          onSelectCell={setCell}
          onClose={() => setExpanded("tokens")}
        />
      )}
    </div>
  );
}

function ModeBanner({
  mode,
  error,
  schematic,
  loading,
  tokenApproximate,
  onRetry,
}: {
  mode: "exploration" | "live";
  error: string | null;
  schematic: boolean;
  loading: boolean;
  tokenApproximate: boolean;
  onRetry: () => void;
}) {
  return (
    <div className={`${styles.banner} ${mode === "live" ? styles.bannerLive : styles.bannerExplore}`} role="status">
      <span className={styles.bannerDot} />
      <div>
        <strong>
          {mode === "live" ? "Live model" : "Architecture exploration"}
          {loading ? " · loading…" : ""}
        </strong>
        <span>
          {mode === "live"
            ? "Attention comes from the loaded checkpoint's real forward pass."
            : "No weights are loaded. Dimensions and shapes are real; vectors on the canvas are schematic and sampling is hidden."}
          {tokenApproximate ? " Tokens are a word split, not the model's tokenizer." : ""}
        </span>
        {error && (
          <span className={styles.bannerError}>
            {error}{" "}
            <button type="button" onClick={onRetry}>Retry</button>
          </span>
        )}
      </div>
    </div>
  );
}

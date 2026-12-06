"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import gsap from "gsap";
import { STAGES, stageById, type Stage } from "../stages";
import { computeProbabilities, mulberry32, pickCandidate } from "../sampling";
import { useExplainer, type ExplainerMode } from "../useExplainer";
import { useReducedMotion } from "../useReducedMotion";
import { useFlowAnchors } from "../flow/useFlowAnchors";
import { FlowSankey } from "../flow/FlowSankey";
import { AttentionColumn } from "./AttentionColumn";
import { EmbeddingColumn } from "./EmbeddingColumn";
import { LayerRail } from "./LayerRail";
import { MlpColumn } from "./MlpColumn";
import { NormColumn } from "./NormColumn";
import { OutputColumn } from "./OutputColumn";
import { QkvColumn } from "./QkvColumn";
import { StageRail } from "./StageRail";
import { TextbookPanel } from "./TextbookPanel";
import { TokensColumn } from "./TokensColumn";
import styles from "../explainer.module.css";

const EXAMPLES = [
  "Data visualization empowers users to",
  "Attention lets every token look at",
  "NeuralFoundry trains small models from scratch",
];

const MODES: Array<{ id: ExplainerMode; label: string; hint: string }> = [
  { id: "live", label: "Live model", hint: "Run your prompt through real weights on this machine." },
  { id: "architecture", label: "Architecture", hint: "Shapes and parameter counts only — no activations are invented." },
  { id: "demo", label: "Guided demo", hint: "A scripted tour that still runs the real model once." },
];

function hashString(value: string): number {
  let hash = 2166136261;
  for (let index = 0; index < value.length; index += 1) {
    hash ^= value.charCodeAt(index);
    hash = Math.imul(hash, 16777619);
  }
  return hash >>> 0;
}

export function ExplainerWorkbench() {
  const ex = useExplainer();
  const reducedMotion = useReducedMotion();
  const [prompt, setPrompt] = useState(EXAMPLES[0]);
  const [networkId, setNetworkId] = useState<string>("");
  const [checkpoint, setCheckpoint] = useState<string>("");
  const [stageId, setStageId] = useState("tokens");
  const [playing, setPlaying] = useState(false);
  const [highlight, setHighlight] = useState<number | null>(null);
  const [pageId, setPageId] = useState<string | null>(null);
  const [advanced, setAdvanced] = useState(false);

  const flowRef = useRef<HTMLDivElement | null>(null);
  const columnsRef = useRef<HTMLDivElement | null>(null);
  const lastLayer = useRef<number | null>(null);
  const anchors = useFlowAnchors(flowRef, [ex.payload?.layer_index, ex.mode]);
  const stage: Stage = stageById(stageId) ?? STAGES[0];

  const payload = ex.payload;
  const layer = payload?.layer ?? null;
  const vocabulary = ex.vocabulary;

  const candidates = useMemo(() => {
    if (!payload) return [];
    return computeProbabilities(payload.logits, ex.sampling, (id) => vocabulary[id] ?? "#" + id);
  }, [payload, ex.sampling, vocabulary]);

  const sampled = useMemo(() => {
    if (!candidates.length) return null;
    const seed = hashString(prompt + "|" + ex.sampling.temperature.toFixed(2) + "|" + ex.sampling.topK + "|" + ex.sampling.topP);
    return pickCandidate(candidates, mulberry32(seed));
  }, [candidates, prompt, ex.sampling]);

  const tokens = payload?.tokenizer.token_text ?? [];
  const busy = ex.status === "loading";

  const run = useCallback(
    async (requestedLayer?: number, requestedHead?: number) => {
      await ex.run({
        prompt,
        networkId: networkId || null,
        checkpoint: checkpoint || null,
        layerIndex: requestedLayer ?? payload?.layer_index ?? 0,
        headIndex: requestedHead ?? layer?.attention?.head_index ?? 0,
      });
    },
    [ex, prompt, networkId, checkpoint, payload?.layer_index, layer?.attention?.head_index],
  );

  // Mode changes: architecture mode never runs the model; the guided demo runs it once.
  useEffect(() => {
    if (ex.mode === "architecture") {
      void ex.loadArchitecture(networkId || null, checkpoint || null);
    }
    if (ex.mode === "demo") {
      setStageId("tokens");
      setPlaying(true);
      void run(0, 0);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ex.mode]);

  useEffect(() => {
    if (!playing) return;
    const current = STAGES.findIndex((item) => item.id === stageId);
    if (current >= STAGES.length - 1) {
      setPlaying(false);
      return;
    }
    const timer = window.setTimeout(() => setStageId(STAGES[current + 1].id), reducedMotion ? 2200 : 4200);
    return () => window.clearTimeout(timer);
  }, [playing, stageId, reducedMotion]);

  // Block transition: the reference collapses and re-expands the columns when the layer changes.
  useEffect(() => {
    if (!payload) return;
    const index = payload.layer_index;
    if (lastLayer.current === null) {
      lastLayer.current = index;
      return;
    }
    if (lastLayer.current === index) return;
    lastLayer.current = index;
    const columns = columnsRef.current;
    if (!columns) return;
    if (reducedMotion) return;
    const timeline = gsap.timeline();
    timeline
      .to(columns, { opacity: 0.15, x: 14, duration: 0.22, ease: "power2.in" })
      .to(columns, { opacity: 1, x: 0, duration: 0.5, ease: "power2.out" });
    return () => {
      timeline.kill();
    };
  }, [payload?.layer_index, payload, reducedMotion]);

  // Stage changes open the matching textbook page when the panel is already open.
  useEffect(() => {
    if (pageId !== null) setPageId(stage.pageId);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [stage.pageId]);

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.target instanceof HTMLElement && ["INPUT", "TEXTAREA", "SELECT"].includes(event.target.tagName)) return;
      const index = STAGES.findIndex((item) => item.id === stageId);
      if (event.key === "ArrowRight" && index < STAGES.length - 1) {
        setStageId(STAGES[index + 1].id);
        setPlaying(false);
      }
      if (event.key === "ArrowLeft" && index > 0) {
        setStageId(STAGES[index - 1].id);
        setPlaying(false);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [stageId]);

  const source = payload?.source;
  const verification = layer?.verification;
  const isActive = (column: string) => stage.columns.includes(column as never);
  const isDimmed = (column: string) => stage.columns.length > 0 && !isActive(column);

  const flowSize = flowRef.current
    ? { width: flowRef.current.clientWidth, height: flowRef.current.scrollHeight }
    : { width: 0, height: 0 };

  return (
    <section className={styles.explainer} aria-label="Transformer Explainer workbench">
      <div className={styles.toolbar}>
        <div className={styles.modeGroup} role="group" aria-label="Explainer mode">
          {MODES.map((mode) => (
            <button
              key={mode.id}
              type="button"
              className={[styles.modeButton, ex.mode === mode.id ? styles.modeButtonActive : ""].join(" ")}
              aria-pressed={ex.mode === mode.id}
              onClick={() => ex.setMode(mode.id)}
              title={mode.hint}
            >
              {mode.label}
            </button>
          ))}
        </div>
        <p className={styles.modeHint}>{MODES.find((mode) => mode.id === ex.mode)?.hint}</p>
        <button type="button" className={styles.ghostButton} onClick={() => setAdvanced((value) => !value)} aria-expanded={advanced}>
          {advanced ? "Hide model" : "Choose model"}
        </button>
      </div>

      {ex.mode !== "architecture" ? (
        <div className={styles.promptRow}>
          <label className={styles.promptField}>
            <span className={styles.fieldLabel}>Prompt</span>
            <textarea
              value={prompt}
              rows={2}
              onChange={(event) => setPrompt(event.target.value)}
              placeholder="Type a prompt to feed the network"
              spellCheck={false}
            />
          </label>
          <div className={styles.promptActions}>
            <button type="button" className={styles.primaryButton} onClick={() => void run()} disabled={busy || !prompt.trim()}>
              {busy ? "Running…" : "Run forward pass"}
            </button>
            <div className={styles.examples}>
              {EXAMPLES.map((example) => (
                <button key={example} type="button" className={styles.exampleChip} onClick={() => setPrompt(example)}>
                  {example.length > 28 ? example.slice(0, 26) + "…" : example}
                </button>
              ))}
            </div>
          </div>
        </div>
      ) : null}

      {advanced && ex.mode !== "architecture" ? (
        <div className={styles.modelRow}>
          <label className={styles.field}>
            <span className={styles.fieldLabel}>Network</span>
            <select value={networkId} onChange={(event) => setNetworkId(event.target.value)}>
              <option value="">{ex.catalog?.default_model.label ?? "Default model"}</option>
              {(ex.catalog?.architectures ?? []).map((entry) => (
                <option key={entry.id} value={entry.id} disabled={!entry.explainable}>
                  {entry.name} · {entry.family} · {entry.n_layers}×{entry.d_model}
                </option>
              ))}
            </select>
          </label>
          <label className={styles.field}>
            <span className={styles.fieldLabel}>Checkpoint</span>
            <select value={checkpoint} onChange={(event) => setCheckpoint(event.target.value)}>
              <option value="">None (built-in weights)</option>
              {(ex.catalog?.checkpoints ?? []).map((entry) => (
                <option key={entry.path} value={entry.path}>
                  {entry.name}
                  {entry.step ? " · step " + entry.step : ""}
                </option>
              ))}
            </select>
          </label>
        </div>
      ) : null}

      <div className={styles.samplingRow} role="group" aria-label="Sampling controls">
        <label className={styles.slider}>
          <span className={styles.fieldLabel}>Temperature {ex.sampling.temperature.toFixed(2)}</span>
          <input
            type="range"
            min={0.1}
            max={2}
            step={0.05}
            value={ex.sampling.temperature}
            onChange={(event) => ex.setSampling({ ...ex.sampling, temperature: Number(event.target.value) })}
          />
        </label>
        <label className={styles.slider}>
          <span className={styles.fieldLabel}>Top-k {ex.sampling.topK ?? "off"}</span>
          <input
            type="range"
            min={1}
            max={50}
            step={1}
            value={ex.sampling.topK ?? 50}
            onChange={(event) => ex.setSampling({ ...ex.sampling, topK: Number(event.target.value) })}
          />
        </label>
        <label className={styles.slider}>
          <span className={styles.fieldLabel}>
            Top-p {ex.sampling.topP ? ex.sampling.topP.toFixed(2) : "off"}
            <input
              type="checkbox"
              checked={ex.sampling.topP !== null}
              onChange={(event) => ex.setSampling({ ...ex.sampling, topP: event.target.checked ? 0.9 : null })}
              aria-label="Enable top-p"
            />
          </span>
          <input
            type="range"
            min={0.1}
            max={0.99}
            step={0.01}
            disabled={ex.sampling.topP === null}
            value={ex.sampling.topP ?? 0.9}
            onChange={(event) => ex.setSampling({ ...ex.sampling, topP: Number(event.target.value) })}
          />
        </label>
      </div>

      <div className={styles.statusRow} aria-live="polite">
        <span className={[styles.badge, ex.mode === "demo" ? styles.badgeDemo : styles.badgeLive].join(" ")}>
          {ex.mode === "demo" ? "Guided demo · real forward pass" : ex.mode === "architecture" ? "Architecture only" : "Live weights"}
        </span>
        {source ? <span className={styles.statusItem}>{source.weights}</span> : null}
        {payload?.device ? <span className={styles.statusItem}>{payload.device}</span> : null}
        {payload ? <span className={styles.statusItem}>{payload.tokens.count} tokens</span> : null}
        {payload?.tokenizer ? <span className={styles.statusItem}>vocab {payload.tokenizer.vocab_size.toLocaleString("en-US")}</span> : null}
        {verification && verification.ok !== undefined ? (
          <span className={[styles.statusItem, verification.ok ? styles.statusOk : styles.statusWarn].join(" ")}>
            {verification.ok ? "replay verified" : "replay mismatch"}
            {verification.block_max_abs_diff !== undefined ? " · " + verification.block_max_abs_diff.toExponential(1) : ""}
          </span>
        ) : null}
        {source?.truncated ? <span className={styles.statusWarn}>prompt truncated to {payload?.tokens.count} tokens</span> : null}
        {reducedMotion ? <span className={styles.statusItem}>reduced motion</span> : null}
      </div>

      {ex.error ? <p className={styles.errorBox} role="alert">{ex.error}</p> : null}
      {payload?.limitation ? <p className={styles.limitation}>{payload.limitation}</p> : null}

      <StageRail
        activeId={stage.id}
        onSelect={(next) => {
          setStageId(next.id);
          setPlaying(false);
        }}
        playing={playing}
        onTogglePlay={() => setPlaying((value) => !value)}
        demo={ex.mode === "demo"}
      />

      <div className={styles.body}>
        <div className={styles.flowArea} ref={flowRef}>
          {flowSize.width > 0 ? (
            <FlowSankey
              anchors={anchors}
              stage={stage}
              reducedMotion={reducedMotion}
              layerIndex={payload?.layer_index ?? 0}
              width={flowSize.width}
              height={flowSize.height}
            />
          ) : null}
          <div className={styles.columns} ref={columnsRef}>
            <TokensColumn payload={payload} active={isActive("input")} highlight={highlight} onHighlight={setHighlight} onInfo={() => setPageId("tokenization")} />
            <EmbeddingColumn
              payload={payload}
              active={isActive("embedding")}
              highlight={highlight}
              onHighlight={setHighlight}
              onInfo={() => setPageId("embedding")}
              reducedMotion={reducedMotion}
            />
            <NormColumn
              layer={layer}
              model={payload?.model ?? null}
              active={isActive("norm")}
              highlight={highlight}
              onHighlight={setHighlight}
              onInfo={() => setPageId("norm")}
            />
            <QkvColumn attention={layer?.attention ?? null} active={isActive("qkv")} highlight={highlight} onHighlight={setHighlight} onInfo={() => setPageId("qkv")} />
            <AttentionColumn
              attention={layer?.attention ?? null}
              active={isActive("attention") || isActive("heads")}
              stageMatrix={stage.matrix}
              tokens={tokens}
              onSelectHead={(head) => void run(undefined, head)}
              onInfo={() => setPageId(payload?.model.attention_kind && payload.model.attention_kind !== "mha" ? "grouping" : "scores")}
            />
            <MlpColumn
              mlp={layer?.mlp ?? null}
              active={isActive("mlp")}
              stagePart={stage.mlpPart}
              highlight={highlight}
              onHighlight={setHighlight}
              onInfo={() => setPageId("mlp")}
            />
            <OutputColumn
              candidates={candidates}
              sampled={sampled}
              sampling={ex.sampling}
              active={isActive("output") || stage.id === "logits"}
              reducedMotion={reducedMotion}
              highlight={highlight}
              onHighlight={setHighlight}
              onInfo={() => setPageId("sampling")}
              hasLogits={Boolean(payload?.logits.length)}
            />
          </div>
          <div className={styles.stageSummary}>
            <span className={styles.stageSummaryIndex}>Stage {stage.index}/12</span>
            <p>{stage.summary}</p>
            {isDimmed("qkv") ? null : null}
          </div>
        </div>
        <TextbookPanel pageId={pageId} payload={payload} onClose={() => setPageId(null)} />
      </div>

      <LayerRail payload={payload} onSelect={(index) => void run(index)} busy={busy} />

      {ex.mode === "architecture" && ex.architecture ? (
        <div className={styles.architecturePanel}>
          <h3>{ex.architecture.model.family}</h3>
          <dl className={styles.archGrid}>
            <div><dt>Layers</dt><dd>{ex.architecture.model.n_layers}</dd></div>
            <div><dt>d_model</dt><dd>{ex.architecture.model.d_model}</dd></div>
            <div><dt>Heads</dt><dd>{ex.architecture.model.n_heads} q / {ex.architecture.model.n_kv_heads} kv</dd></div>
            <div><dt>Norm</dt><dd>{ex.architecture.model.norm_type}</dd></div>
            <div><dt>Positions</dt><dd>{ex.architecture.model.pos_encoding}</dd></div>
            <div><dt>FFN</dt><dd>{ex.architecture.model.ffn_kind ?? "—"}</dd></div>
            <div><dt>Parameters</dt><dd>{ex.architecture.model.total_parameters.toLocaleString("en-US")}</dd></div>
            <div><dt>Context</dt><dd>{ex.architecture.model.max_seq_len}</dd></div>
          </dl>
          <p className={styles.vectorExplain}>
            Block types: {ex.architecture.model.block_types.slice(0, 6).join(", ")}
            {ex.architecture.model.block_types.length > 6 ? " …" : ""}. Switch to Live model to see real activations.
          </p>
        </div>
      ) : null}
    </section>
  );
}

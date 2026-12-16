"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import gsap from "gsap";
import { STAGES, stageById, type Stage } from "../stages";
import { computeProbabilities, mulberry32, pickCandidate } from "../sampling";
import { useExplainer, type ExplainerMode } from "../useExplainer";
import type { AcademyModuleId } from "../explainerApi";
import { useReducedMotion } from "../useReducedMotion";
import { useFlowAnchors } from "../flow/useFlowAnchors";
import { FlowSankey } from "../flow/FlowSankey";
import { AttentionColumn, type AttentionStreamKey } from "./AttentionColumn";
import { EmbeddingColumn } from "./EmbeddingColumn";
import { LayerRail } from "./LayerRail";
import { MlpColumn } from "./MlpColumn";
import { NormColumn } from "./NormColumn";
import { OutputColumn } from "./OutputColumn";
import { ProbabilityInspector } from "./ProbabilityInspector";
import { QkvColumn } from "./QkvColumn";
import { StageRail } from "./StageRail";
import { TextbookPanel } from "./TextbookPanel";
import { TokenEmbeddingModal } from "./TokenEmbeddingModal";
import { TokensColumn } from "./TokensColumn";
import styles from "../explainer.module.css";

const EXAMPLES = [
  "Data visualization empowers users to",
  "Attention lets every token look at",
  "NeuralFoundry trains small models from scratch",
];

export type DisclosureLevel = "guided" | "explore" | "advanced";

const LEVELS: Array<{ id: DisclosureLevel; label: string; hint: string }> = [
  { id: "guided", label: "Guided", hint: "5 essential stages with step-by-step navigation" },
  { id: "explore", label: "Explore", hint: "Q/K/V, Norm, layer rail, and sampling controls" },
  { id: "advanced", label: "Advanced", hint: "Full tensor diagnostics and Token Probability Inspector" },
];

const GUIDED_CHAPTERS = [
  { id: "tokens", chapter: "Chapter 1 · From Text to Tokens" },
  { id: "embedding", chapter: "Chapter 2 · Embeddings" },
  { id: "scores", chapter: "Chapter 3 · Self-Attention" },
  { id: "mlp", chapter: "Chapter 4 · Transformer Block" },
  { id: "logits", chapter: "Chapter 5 · Predicting the Next Token" },
] as const;

const MODES: Array<{ id: ExplainerMode; label: string; hint: string }> = [
  { id: "live", label: "Interactive", hint: "Run your prompt through the classic decoder-only Transformer." },
  { id: "demo", label: "Guided tour", hint: "Step automatically through every stage of the forward pass." },
];

function hashString(value: string): number {
  let hash = 2166136261;
  for (let index = 0; index < value.length; index += 1) {
    hash ^= value.charCodeAt(index);
    hash = Math.imul(hash, 16777619);
  }
  return hash >>> 0;
}

const PREFS_KEY = "nf_academy_prefs";

function loadAcademyPrefs(): { level?: DisclosureLevel; stageId?: string; prompt?: string } {
  if (typeof window === "undefined") return {};
  try {
    const raw = window.localStorage.getItem(PREFS_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw);
    return parsed && typeof parsed === "object" ? parsed : {};
  } catch {
    return {};
  }
}

const ENCDEC_EXAMPLES = [
  "Translate English to French: The cat sat on the mat.",
  "Answer: What is the capital of France?",
  "Summarize: Self-attention lets every token read context in parallel.",
];

export function ExplainerWorkbench({ moduleId = "classic-transformer" }: { moduleId?: AcademyModuleId } = {}) {
  const ex = useExplainer(moduleId);
  const reducedMotion = useReducedMotion();
  const initialPrefs = useMemo(() => loadAcademyPrefs(), []);
  const [prompt, setPrompt] = useState(() => {
    if (moduleId === "encoder-decoder") {
      return initialPrefs.prompt && !EXAMPLES.includes(initialPrefs.prompt)
        ? initialPrefs.prompt
        : ENCDEC_EXAMPLES[0];
    }
    return initialPrefs.prompt || EXAMPLES[0];
  });
  const [targetPrompt, setTargetPrompt] = useState("");
  const [activeStream, setActiveStream] = useState<AttentionStreamKey>("cross");
  const [level, setLevel] = useState<DisclosureLevel>(() =>
    initialPrefs.level === "explore" || initialPrefs.level === "advanced" || initialPrefs.level === "guided"
      ? initialPrefs.level
      : "guided",
  );
  const [stageId, setStageId] = useState(() => initialPrefs.stageId || "tokens");
  const [playing, setPlaying] = useState(false);
  const [highlight, setHighlight] = useState<number | null>(null);
  const [inspectToken, setInspectToken] = useState<number | null>(null);
  const [pageId, setPageId] = useState<string | null>(null);
  const prevModeRef = useRef<ExplainerMode>(ex.mode);

  useEffect(() => {
    try {
      window.localStorage.setItem(PREFS_KEY, JSON.stringify({ level, stageId, prompt }));
    } catch {
      // ignore storage errors
    }
  }, [level, stageId, prompt]);

  const flowRef = useRef<HTMLDivElement | null>(null);
  const columnsRef = useRef<HTMLDivElement | null>(null);
  const lastLayer = useRef<number | null>(null);
  const anchors = useFlowAnchors(flowRef, [ex.payload?.layer_index, ex.mode]);
  const stage: Stage = stageById(stageId) ?? STAGES[0];

  const payload = ex.payload;
  const layer = payload?.layer ?? null;
  const activeAttention =
    layer?.attention_streams?.[activeStream] ?? layer?.attention ?? null;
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
        ...(moduleId === "encoder-decoder" ? { targetPrompt } : {}),
        networkId: null,
        checkpoint: null,
        layerIndex: requestedLayer ?? payload?.layer_index ?? 0,
        headIndex: requestedHead ?? layer?.attention?.head_index ?? 0,
      });
    },
    [ex, prompt, targetPrompt, moduleId, payload?.layer_index, layer?.attention?.head_index],
  );

  // Never auto-load the model on mount. Only run when the user explicitly switches to Guided tour.
  useEffect(() => {
    const prev = prevModeRef.current;
    prevModeRef.current = ex.mode;
    if (prev !== ex.mode && ex.mode === "demo") {
      setStageId("tokens");
      setPlaying(true);
      if (prompt.trim()) {
        void run(0, 0);
      }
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

  const guidedStages = useMemo(
    () =>
      GUIDED_CHAPTERS.flatMap((entry) => {
        const s = stageById(entry.id);
        return s ? [{ ...s, chapter: entry.chapter }] : [];
      }),
    [],
  );
  const activeGuidedIndex = Math.max(0, guidedStages.findIndex((item) => item.id === stage.id));
  const isGuided = level === "guided";
  const isAdvancedLevel = level === "advanced";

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
        <div className={styles.modeGroup} role="group" aria-label="Disclosure level">
          {LEVELS.map((entry) => (
            <button
              key={entry.id}
              type="button"
              className={[styles.modeButton, level === entry.id ? styles.modeButtonActive : ""].join(" ")}
              aria-pressed={level === entry.id}
              onClick={() => setLevel(entry.id)}
              title={entry.hint}
            >
              {entry.label}
            </button>
          ))}
        </div>
        <p className={styles.modeHint}>{MODES.find((mode) => mode.id === ex.mode)?.hint}</p>
      </div>

      <div className={styles.promptRow}>
          <label className={styles.promptField}>
            <span className={styles.fieldLabel}>
              {moduleId === "encoder-decoder" ? "Encoder source prompt" : "Prompt"}
            </span>
            <textarea
              value={prompt}
              rows={2}
              onChange={(event) => setPrompt(event.target.value)}
              placeholder={
                moduleId === "encoder-decoder"
                  ? "Type a source prompt for the Encoder (e.g. Translate English to French: ...)"
                  : "Type a prompt to feed the network"
              }
              spellCheck={false}
            />
            {moduleId === "encoder-decoder" ? (
              <input
                type="text"
                className="input mt-2"
                value={targetPrompt}
                onChange={(event) => setTargetPrompt(event.target.value)}
                placeholder="Optional Decoder target prefix (leave empty to auto-decode 3 tokens)"
                aria-label="Decoder target prefix"
                spellCheck={false}
              />
            ) : null}
          </label>
          <div className={styles.promptActions}>
            <button type="button" className={styles.primaryButton} onClick={() => void run()} disabled={busy || !prompt.trim()}>
              {busy ? "Running…" : "Run forward pass"}
            </button>
            <div className={styles.examples}>
              {(moduleId === "encoder-decoder" ? ENCDEC_EXAMPLES : EXAMPLES).map((example) => (
                <button key={example} type="button" className={styles.exampleChip} onClick={() => setPrompt(example)}>
                  {example.length > 28 ? example.slice(0, 26) + "…" : example}
                </button>
              ))}
            </div>
          </div>
        </div>

      {!isGuided ? (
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
          <span className={styles.fieldLabel}>
            Top-k {ex.sampling.topK !== null ? ex.sampling.topK : "off"}
            <input
              type="checkbox"
              checked={ex.sampling.topK !== null}
              onChange={(event) => ex.setSampling({ ...ex.sampling, topK: event.target.checked ? 10 : null })}
              aria-label="Enable top-k"
            />
          </span>
          <input
            type="range"
            min={1}
            max={50}
            step={1}
            disabled={ex.sampling.topK === null}
            value={ex.sampling.topK ?? 10}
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
      ) : null}

      <div className={styles.statusRow} aria-live="polite">
        <span className={[styles.badge, ex.mode === "demo" ? styles.badgeDemo : styles.badgeLive].join(" ")}>
          {moduleId === "modern-decoder"
            ? ex.mode === "demo"
              ? "Guided tour · SmolLM2-135M"
              : "SmolLM2-135M · Pretrained 135M"
            : moduleId === "encoder-decoder"
              ? ex.mode === "demo"
                ? "Guided tour · Flan-T5-Small"
                : "Flan-T5-Small · Pretrained 77M"
              : ex.mode === "demo"
                ? "Guided tour · GPT-2 Small"
                : "GPT-2 Small · Pretrained 124M"}
        </span>
        {ex.runtimeStatus ? (
          <span
            className={[
              styles.statusItem,
              ex.runtimeStatus.state === "suspended_for_training" || ex.runtimeStatus.state === "error"
                ? styles.statusWarn
                : ex.runtimeStatus.state === "ready"
                  ? styles.statusOk
                  : "",
            ].join(" ")}
          >
            {ex.runtimeStatus.label}
          </span>
        ) : null}
        {payload?.model ? (
          <span className={styles.statusItem}>
            {payload.model.n_layers}L · {payload.model.d_model}-d ·{" "}
            {payload.model.n_kv_heads && payload.model.n_kv_heads !== payload.model.n_heads
              ? `${payload.model.n_heads}Q/${payload.model.n_kv_heads}KV GQA`
              : `${payload.model.n_heads}H (${payload.model.d_h ?? 64}-d) · ${(payload.model.attention_kind ?? "mha").toUpperCase()}`}{" "}
            · {payload.model.ffn_kind ?? "gelu_new"}
          </span>
        ) : null}
        {source ? <span className={styles.statusItem}>{source.weights}</span> : null}
        {payload?.device ? <span className={styles.statusItem}>{payload.device}</span> : null}
        {payload?.performance ? (
          <span className={styles.statusItem}>
            {payload.performance.dtype} · {payload.performance.latency_ms.toFixed(1)} ms
          </span>
        ) : null}
        {(payload?.memory ?? ex.runtimeStatus?.memory)?.cuda_available ? (
          <span className={styles.statusItem}>
            VRAM {(payload?.memory ?? ex.runtimeStatus?.memory)?.allocated_mb.toFixed(1)} MB
          </span>
        ) : null}
        {payload ? <span className={styles.statusItem}>{payload.tokens.count} tokens</span> : null}
        {payload?.tokenizer ? <span className={styles.statusItem}>vocab {payload.tokenizer.vocab_size.toLocaleString("en-US")}</span> : null}
        {isAdvancedLevel && verification && verification.ok !== undefined ? (
          <span className={[styles.statusItem, verification.ok ? styles.statusOk : styles.statusWarn].join(" ")}>
            {verification.ok ? "replay verified" : "replay mismatch"}
            {verification.block_max_abs_diff !== undefined ? " · " + verification.block_max_abs_diff.toExponential(1) : ""}
          </span>
        ) : null}
        {source?.truncated ? <span className={styles.statusWarn}>prompt truncated to {payload?.tokens.count} tokens</span> : null}
        {reducedMotion ? <span className={styles.statusItem}>reduced motion</span> : null}
        {ex.runtimeStatus && !ex.runtimeStatus.training_active ? (
          ex.runtimeStatus.model_loaded ? (
            <button type="button" className={styles.ghostButton} onClick={() => void ex.unloadModel()} disabled={busy}>
              Unload GPU
            </button>
          ) : (
            <button type="button" className={styles.ghostButton} onClick={() => void ex.loadModel()} disabled={busy}>
              {moduleId === "modern-decoder"
                ? ex.runtimeStatus.reload_available
                  ? "Reload SmolLM2"
                  : "Load SmolLM2"
                : moduleId === "encoder-decoder"
                  ? ex.runtimeStatus.reload_available
                    ? "Reload Flan-T5"
                    : "Load Flan-T5"
                  : ex.runtimeStatus.reload_available
                    ? "Reload GPT-2"
                    : "Load GPT-2"}
            </button>
          )
        ) : null}
      </div>

      {ex.error ? <p className={styles.errorBox} role="alert">{ex.error}</p> : null}
      {payload?.limitation ? <p className={styles.limitation}>{payload.limitation}</p> : null}

      {isGuided ? (
        <nav className={styles.guidedBar} aria-label="Guided forward pass stages">
          <div className={styles.guidedSteps}>
            {guidedStages.map((item, idx) => (
              <button
                key={item.id}
                type="button"
                className={[styles.stageButton, item.id === stage.id ? styles.stageButtonActive : ""].join(" ")}
                aria-current={item.id === stage.id ? "step" : undefined}
                onClick={() => {
                  setStageId(item.id);
                  setPlaying(false);
                }}
              >
                <span className={styles.stageIndex}>{idx + 1}</span>
                <span>{item.label}</span>
              </button>
            ))}
          </div>
          <div className={styles.guidedActions}>
            <button
              type="button"
              className={styles.ghostButton}
              disabled={activeGuidedIndex <= 0}
              onClick={() => {
                setStageId(guidedStages[Math.max(0, activeGuidedIndex - 1)].id);
                setPlaying(false);
              }}
            >
              Previous
            </button>
            <button
              type="button"
              className={styles.ghostButton}
              disabled={activeGuidedIndex >= guidedStages.length - 1}
              onClick={() => {
                setStageId(guidedStages[Math.min(guidedStages.length - 1, activeGuidedIndex + 1)].id);
                setPlaying(false);
              }}
            >
              Next
            </button>
            <button type="button" className={styles.ghostButton} onClick={() => setPlaying((value) => !value)}>
              {playing ? "Pause tour" : "Play tour"}
            </button>
          </div>
        </nav>
      ) : (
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
      )}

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
          <div className={[styles.columns, isGuided ? styles.columnsGuided : ""].join(" ")} ref={columnsRef}>
            <TokensColumn payload={payload} active={isActive("input")} highlight={highlight} onHighlight={setHighlight} onSelectToken={setInspectToken} onInfo={() => setPageId("tokenization")} />
            <EmbeddingColumn
              payload={payload}
              active={isActive("embedding")}
              highlight={highlight}
              onHighlight={setHighlight}
              onSelectToken={setInspectToken}
              onInfo={() => setPageId("embedding")}
              reducedMotion={reducedMotion}
            />
            {!isGuided ? (
              <NormColumn
                layer={layer}
                model={payload?.model ?? null}
                tokens={tokens}
                reducedMotion={reducedMotion}
                active={isActive("norm")}
                highlight={highlight}
                onHighlight={setHighlight}
                onInfo={() => setPageId("norm")}
              />
            ) : null}
            {!isGuided ? (
              <QkvColumn
                attention={activeAttention}
                tokens={tokens}
                reducedMotion={reducedMotion}
                active={isActive("qkv")}
                highlight={highlight}
                onHighlight={setHighlight}
                onInfo={() =>
                  setPageId(
                    layer?.attention_streams
                      ? activeStream === "encoder_self"
                        ? "encdec_encoder"
                        : activeStream === "decoder_self"
                          ? "encdec_decoder"
                          : "encdec_cross"
                      : "qkv",
                  )
                }
              />
            ) : null}
            <AttentionColumn
              attention={activeAttention}
              attentionStreams={layer?.attention_streams ?? null}
              activeStream={activeStream}
              onSelectStream={setActiveStream}
              active={isActive("attention") || isActive("heads")}
              stageMatrix={stage.matrix}
              tokens={tokens}
              reducedMotion={reducedMotion}
              onSelectHead={(head) => void run(undefined, head)}
              onInfo={() =>
                setPageId(
                  layer?.attention_streams
                    ? activeStream === "encoder_self"
                      ? "encdec_encoder"
                      : activeStream === "decoder_self"
                        ? "encdec_decoder"
                        : "encdec_cross"
                    : payload?.model.attention_kind && payload.model.attention_kind !== "mha"
                      ? "grouping"
                      : "scores",
                )
              }
            />
            <MlpColumn
              mlp={layer?.mlp ?? null}
              tokens={tokens}
              reducedMotion={reducedMotion}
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
            <span className={styles.stageSummaryIndex}>
              {isGuided ? guidedStages[activeGuidedIndex]?.chapter ?? `Chapter ${activeGuidedIndex + 1}/5` : `Stage ${stage.index}/12`}
            </span>
            <p>{stage.summary}</p>
          </div>
        </div>
        <TextbookPanel pageId={pageId} payload={payload} onClose={() => setPageId(null)} />
        {payload && inspectToken !== null ? (
          <TokenEmbeddingModal
            payload={payload}
            tokenIndex={inspectToken}
            reducedMotion={reducedMotion}
            onClose={() => setInspectToken(null)}
          />
        ) : null}
      </div>

      {!isGuided ? <LayerRail payload={payload} onSelect={(index) => void run(index)} busy={busy} /> : null}

      {isAdvancedLevel && payload?.logits.length ? (
        <ProbabilityInspector
          logits={payload.logits}
          sampling={ex.sampling}
          eosTokenId={payload.tokenizer.eos_token_id}
          selectedTokenId={sampled?.id ?? null}
          decode={(id) => vocabulary[id] ?? "#" + id}
        />
      ) : null}

    </section>
  );
}

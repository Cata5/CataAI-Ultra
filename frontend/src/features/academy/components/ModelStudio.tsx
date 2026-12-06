"use client";

import { useCallback, useEffect, useMemo, useRef, useState, type KeyboardEvent as ReactKeyboardEvent, type PointerEvent as ReactPointerEvent } from "react";
import {
  ArrowRight,
  ArrowUpRight,
  BookOpen,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  CircleHelp,
  Eye,
  FlaskConical,
  Layers3,
  Maximize2,
  Minus,
  MousePointerClick,
  Pause,
  Play,
  Plus,
  Sparkles,
  X,
} from "lucide-react";
import styles from "../academy.module.css";
import { buildArchitectureGraph, type GraphNode } from "../architectureGraph";
import { formatExact, formatMB, formatParamCount, type ComponentKind, type NormalizedArchitecture } from "../architecture";
import { computeAttention, defaultCausal, tokenLimitFor } from "../attentionMath";
import type { ExplanationLevel } from "../content";
import type { AcademyTab } from "../types";
import { useTokenizedText } from "../useTokenizedText";
import { Badge, Formula, ParamBar } from "./shared";

interface ModelStudioProps {
  arch: NormalizedArchitecture;
  level: ExplanationLevel;
  compareIds: string[];
  onNavigate: (tab: AcademyTab) => void;
  onOpenLab: (arch: NormalizedArchitecture) => void;
  onOpenLibrary: () => void;
  onToggleCompare: (id: string) => void;
}

const KIND_LABEL: Record<ComponentKind, string> = {
  io: "Signal",
  embed: "Embedding",
  pos: "Position",
  norm: "Normalization",
  attn: "Attention",
  mlp: "Feed-forward",
  conv: "Convolution",
  head: "Output head",
  block: "Block",
  custom: "Custom module",
  unsupported: "Unsupported",
};

const KIND_TONE: Record<ComponentKind, string> = {
  io: "neutral",
  embed: "cyan",
  pos: "blue",
  norm: "green",
  attn: "violet",
  mlp: "amber",
  conv: "pink",
  head: "coral",
  block: "neutral",
  custom: "amber",
  unsupported: "neutral",
};

function compactToken(value: string, max = 8): string {
  const clean = value.replace(/\n/g, " ").trim();
  return clean.length > max ? `${clean.slice(0, max - 1)}…` : clean;
}

function parameterLabel(node?: GraphNode): string {
  if (!node) return "—";
  if (node.params === 0) return "No learned parameters";
  return `${formatExact(node.params)} parameters`;
}

function Connector({ label, vertical = false }: { label?: string; vertical?: boolean }) {
  return (
    <div className={`${styles.connector} ${vertical ? styles.connectorVertical : ""}`} aria-hidden="true">
      <span className={styles.connectorLine} />
      <span className={styles.connectorArrow} />
      <span className={styles.flowDot} />
      <span className={`${styles.flowDot} ${styles.flowDotLate}`} />
      {label && <em className={styles.connectorLabel}>{label}</em>}
    </div>
  );
}

function LayerGlyph({ active, count }: { active: number; count: number }) {
  return (
    <span className={styles.layerGlyph} aria-hidden="true">
      {Array.from({ length: Math.min(5, count) }, (_, index) => (
        <i key={index} className={index === active % 5 ? styles.layerGlyphActive : ""} />
      ))}
    </span>
  );
}

export function ModelStudio({ arch, level, compareIds, onNavigate, onOpenLab, onOpenLibrary, onToggleCompare }: ModelStudioProps) {
  const [activeLayer, setActiveLayer] = useState(0);
  const [prompt, setPrompt] = useState("The cat sat on the mat.");
  const [head, setHead] = useState(0);
  const [interiorOpen, setInteriorOpen] = useState(true);
  const [flowing, setFlowing] = useState(true);
  const [inspectorId, setInspectorId] = useState<string | null>(null);
  const [scale, setScale] = useState(1);
  const [offset, setOffset] = useState({ x: 0, y: 0 });
  const [dragging, setDragging] = useState(false);
  const studioRef = useRef<HTMLDivElement>(null);
  const viewportRef = useRef<HTMLDivElement>(null);
  const diagramRef = useRef<HTMLDivElement>(null);
  const dragRef = useRef<{ x: number; y: number; ox: number; oy: number } | null>(null);
  const tokenizer = useTokenizedText(prompt);
  const limit = tokenLimitFor(arch);
  const hiddenTokens = Math.max(0, tokenizer.tokens.length - limit);
  const attention = useMemo(
    () => computeAttention(arch, tokenizer.tokens, { head, causal: defaultCausal(arch), seed: `${arch.id}:studio` }),
    [arch, tokenizer.tokens, head],
  );
  const graph = useMemo(() => buildArchitectureGraph(arch, { expanded: true, activeLayer }), [arch, activeLayer]);
  const layer = arch.layers[Math.min(activeLayer, arch.layers.length - 1)];
  const node = useCallback((id?: string | null) => (id ? graph.nodes.find((item) => item.id === id) || null : null), [graph.nodes]);
  const embedding = node("embedding");
  const finalNorm = node("final_norm");
  const headNode = node("head");
  const output = node("output");
  const norm1 = node(`layer-${activeLayer}-norm1`);
  const norm2 = node(`layer-${activeLayer}-norm2`);
  const qkv = node(`layer-${activeLayer}-qkv`);
  const mlp = node(`layer-${activeLayer}-mlp`);
  const up = node(`layer-${activeLayer}-up`);
  const down = node(`layer-${activeLayer}-down`);
  const conv = node(`layer-${activeLayer}-conv`);
  const act = node(`layer-${activeLayer}-act`);
  const custom = node(`layer-${activeLayer}-custom`);
  const hasAttention = arch.attentionMode !== "none";
  const isMlp = arch.family === "mlp";
  const isCnn = arch.family === "cnn";
  const selectedNode = inspectorId ? node(inspectorId) : null;
  const stageNode = hasAttention ? qkv : isCnn ? conv : up;
  const stageShape = stageNode?.shape || `[B, S, ${arch.dModel}]`;
  const tokenPreview = attention?.tokens.slice(0, 5) || [];
  const compareSelected = compareIds.includes(arch.id);

  useEffect(() => {
    setActiveLayer(0);
    setInspectorId(null);
    setHead(0);
  }, [arch.id]);

  useEffect(() => {
    if (!selectedNode) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") setInspectorId(null);
    };
    document.addEventListener("keydown", onKeyDown);
    return () => document.removeEventListener("keydown", onKeyDown);
  }, [selectedNode]);

  const fit = useCallback(() => {
    const viewport = viewportRef.current;
    const diagram = diagramRef.current;
    if (!viewport || !diagram) return;
    const width = viewport.clientWidth;
    const height = viewport.clientHeight;
    if (width < 760) {
      setScale(1);
      setOffset({ x: 0, y: 0 });
      return;
    }
    const next = Math.min(1.08, Math.max(0.42, Math.min((width - 46) / diagram.offsetWidth, (height - 38) / diagram.offsetHeight)));
    setScale(next);
    setOffset({ x: Math.max(18, (width - diagram.offsetWidth * next) / 2), y: Math.max(16, (height - diagram.offsetHeight * next) / 2) });
  }, []);

  useEffect(() => {
    const viewport = viewportRef.current;
    const diagram = diagramRef.current;
    if (!viewport || !diagram) return;
    if (typeof ResizeObserver === "undefined") {
      fit();
      return;
    }
    const observer = new ResizeObserver(() => fit());
    observer.observe(viewport);
    observer.observe(diagram);
    fit();
    return () => observer.disconnect();
  }, [fit, arch.id, activeLayer, interiorOpen]);

  useEffect(() => {
    const viewport = viewportRef.current;
    if (!viewport) return;
    const onWheel = (event: WheelEvent) => {
      if (!event.ctrlKey && !event.metaKey) return;
      event.preventDefault();
      const rect = viewport.getBoundingClientRect();
      const px = event.clientX - rect.left;
      const py = event.clientY - rect.top;
      setScale((current) => {
        const next = Math.min(1.6, Math.max(0.48, current * (event.deltaY > 0 ? 0.93 : 1.07)));
        setOffset((currentOffset) => ({
          x: px - ((px - currentOffset.x) / current) * next,
          y: py - ((py - currentOffset.y) / current) * next,
        }));
        return next;
      });
    };
    viewport.addEventListener("wheel", onWheel, { passive: false });
    return () => viewport.removeEventListener("wheel", onWheel);
  }, []);

  const zoomBy = (factor: number) => {
    const viewport = viewportRef.current;
    if (!viewport) return;
    const px = viewport.clientWidth / 2;
    const py = viewport.clientHeight / 2;
    const next = Math.min(1.6, Math.max(0.48, scale * factor));
    setOffset((current) => ({ x: px - ((px - current.x) / scale) * next, y: py - ((py - current.y) / scale) * next }));
    setScale(next);
  };

  const onPointerDown = (event: ReactPointerEvent<HTMLDivElement>) => {
    if ((event.target as Element).closest("button, input, [data-canvas-control]")) return;
    event.currentTarget.setPointerCapture(event.pointerId);
    dragRef.current = { x: event.clientX, y: event.clientY, ox: offset.x, oy: offset.y };
    setDragging(true);
  };

  const onPointerMove = (event: ReactPointerEvent<HTMLDivElement>) => {
    if (!dragRef.current) return;
    setOffset({ x: dragRef.current.ox + event.clientX - dragRef.current.x, y: dragRef.current.oy + event.clientY - dragRef.current.y });
  };

  const endDrag = () => {
    dragRef.current = null;
    setDragging(false);
  };

  const select = (id?: string | null) => {
    if (!id || !node(id)) return;
    setInspectorId(id);
  };

  const selectable = (id?: string | null) => ({
    role: "button" as const,
    tabIndex: 0,
    onClick: () => select(id),
    onKeyDown: (event: ReactKeyboardEvent<HTMLElement>) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        select(id);
      }
    },
    "aria-label": node(id) ? `Inspect ${node(id)?.label}` : undefined,
  });

  const inspectStep = (id?: string | null, then?: () => void) => {
    if (id && node(id)) {
      setInspectorId(id);
      const reduce = typeof window.matchMedia === "function" && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
      studioRef.current?.scrollIntoView({ behavior: reduce ? "auto" : "smooth", block: "start" });
      return;
    }
    then?.();
  };

  const learnSteps = hasAttention
    ? [
        { number: "01", title: "IDs become vectors", id: "embedding", text: level === "beginner" ? "Each token is looked up in a learned table. The result is a vector with one number per residual channel." : "E[t] selects a d_model row, then the position signal is added or applied to Q/K through RoPE.", shape: embedding?.shape || `[B, S, ${arch.dModel}]` },
        { number: "02", title: "Tokens exchange context", id: qkv ? `layer-${activeLayer}-qkv` : null, text: level === "beginner" ? "Queries and keys decide who should talk to whom. Values carry the information that moves across the sequence." : "Scores are QKᵀ / √d_h, softmaxed row-wise with the decoder mask, then multiplied by V and projected by W_O.", shape: qkv?.shape || stageShape },
        { number: "03", title: "Each token is transformed", id: mlp ? `layer-${activeLayer}-mlp` : null, text: level === "beginner" ? "A small feed-forward network widens each token, applies a non-linearity, and projects it back into the residual stream." : `The MLP expands to d_ff = ${arch.dFf.toLocaleString("en-US")}, applies ${arch.activation.toUpperCase()}, then projects back to ${arch.dModel}.`, shape: mlp?.shape || `[B, S, ${arch.dModel}]` },
      ]
    : isCnn
      ? [
          { number: "01", title: "Embed local features", id: embedding?.id || null, text: "The input is embedded and passed into a stack of causal convolutions. Order is preserved by left-only padding.", shape: embedding?.shape || `[B, S, ${arch.dModel}]` },
          { number: "02", title: "Mix the recent past", id: conv ? `layer-${activeLayer}-conv` : null, text: `A ${layer.kernelSize}-tap causal kernel mixes each position with the tokens immediately before it.`, shape: conv?.shape || `[B, S, ${arch.dModel}]` },
          { number: "03", title: "Activate and normalize", id: act ? `layer-${activeLayer}-act` : null, text: `${arch.activation.toUpperCase()} adds non-linearity, then ${arch.normType.toUpperCase()} stabilizes the residual path.`, shape: act?.shape || `[B, S, ${arch.dModel}]` },
        ]
      : [
          { number: "01", title: "Normalize the signal", id: norm1 ? `layer-${activeLayer}-norm1` : null, text: "Normalization keeps activation scale stable before the feed-forward transformation.", shape: norm1?.shape || `[B, S, ${arch.dModel}]` },
          { number: "02", title: "Expand to d_ff", id: up ? `layer-${activeLayer}-up` : null, text: `The hidden width grows to ${arch.dFf.toLocaleString("en-US")}, giving the block room to model non-linear feature interactions.`, shape: up?.shape || `[B, S, ${arch.dFf}]` },
          { number: "03", title: "Project back", id: down ? `layer-${activeLayer}-down` : null, text: `The ${arch.dFf.toLocaleString("en-US")}-wide vector is projected back to ${arch.dModel} and added to the residual stream.`, shape: down?.shape || `[B, S, ${arch.dModel}]` },
        ];

  return (
    <div className={styles.modelStudio} ref={studioRef}>
      <section className={styles.studio}>
        <header className={styles.studioHead}>
          <div className={styles.studioHeading}>
            <span className={styles.studioKicker}><Sparkles size={12} /> Interactive forward pass</span>
            <h2 className={styles.studioTitle}>The architecture, in motion.</h2>
            <p className={styles.studioSub}>Follow one prompt through the saved stack. Select any component for its tensor shape, parameter count and role.</p>
          </div>
          <div className={styles.studioHeaderTools}>
            <label className={styles.studioPromptField}>
              <span>Prompt</span>
              <input value={prompt} maxLength={120} onChange={(event) => setPrompt(event.target.value)} aria-label="Prompt text for the model preview" spellCheck={false} />
              <span className={styles.promptMeta}>
                {tokenizer.loading ? "tokenizing…" : `${tokenizer.tokens.length} tokens`}
                {tokenizer.approximate && !tokenizer.loading ? " · word split" : ""}
              </span>
            </label>
            <button type="button" className={flowing ? styles.flowToggleActive : styles.flowToggle} onClick={() => setFlowing((value) => !value)} aria-pressed={flowing}>
              {flowing ? <Pause size={13} /> : <Play size={13} />} {flowing ? "Pause flow" : "Resume flow"}
            </button>
          </div>
        </header>

        <div className={styles.studioMetaRow}>
          <div className={styles.studioPills}>
            <span className={styles.familyPill}>{arch.familyLabel}</span>
            <span>{arch.nLayers} layers</span>
            <span className={styles.metaDot}>·</span>
            <span>d_model {arch.dModel}</span>
            <span className={styles.metaDot}>·</span>
            <span>{arch.attentionMode === "none" ? "no attention" : `${arch.attentionMode.toUpperCase()} ${arch.nQ}:${arch.nKv}`}</span>
            <span className={styles.metaDot}>·</span>
            <span>{arch.activation.toUpperCase()}</span>
          </div>
          <div className={styles.studioMetaActions}>
            <button type="button" className={styles.metaButton} onClick={onOpenLibrary}><Layers3 size={13} /> Switch architecture</button>
            <button type="button" className={compareSelected ? styles.metaButtonActive : styles.metaButton} onClick={() => onToggleCompare(arch.id)} aria-pressed={compareSelected}>
              {compareSelected ? "In compare" : "Compare"}
            </button>
          </div>
        </div>

        <div
          ref={viewportRef}
          className={`${styles.canvasViewport} ${dragging ? styles.canvasDragging : ""} ${flowing ? styles.flowing : styles.flowPaused}`}
          onPointerDown={onPointerDown}
          onPointerMove={onPointerMove}
          onPointerUp={endDrag}
          onPointerCancel={endDrag}
        >
          <div className={styles.canvasDiagram} ref={diagramRef} style={{ transform: `translate(${offset.x}px, ${offset.y}px) scale(${scale})` }}>
            <div className={styles.inputColumn}>
              <div className={styles.flowStage}>
                <div className={styles.stageLabel}><span>Input</span><em>tokenized text</em></div>
                <div className={styles.studioTokenStage}>
                  <div className={styles.tokenList}>
                    {tokenizer.tokens.slice(0, 6).map((token, index) => (
                      <span key={`${token.text}-${index}`} className={styles.tokenPill} style={{ animationDelay: `${index * 55}ms` }} title={token.id === null ? token.text : `token ${token.id}: ${token.text}`}>
                        <b>{index + 1}</b>{compactToken(token.text, 12)}
                      </span>
                    ))}
                    {tokenizer.tokens.length === 0 && <span className={styles.tokenPlaceholder}>Type a prompt</span>}
                    {tokenizer.tokens.length > 6 && <span className={styles.tokenMore}>+{tokenizer.tokens.length - 6} tokens</span>}
                  </div>
                  <div className={styles.stageFootnote}>
                    <span>[B, S]</span>
                    {tokenizer.approximate ? "fallback split" : "live tokenizer"}
                  </div>
                </div>
              </div>

              <Connector label="look up" vertical />

              <div className={styles.flowStage}>
                <div className={styles.stageLabel}><span>Embedding</span><em>{arch.posEncoding} position</em></div>
                <div className={styles.studioEmbedStage} {...selectable(embedding?.id)}>
                  <div className={styles.embedHead}>
                    <span className={styles.moduleIcon}><BookOpen size={13} /></span>
                    <div><strong>Token embedding</strong><small>{embedding ? formatParamCount(embedding.params) : "—"} params</small></div>
                  </div>
                  <div className={styles.vectorSlab} aria-hidden="true">
                    {Array.from({ length: 7 }, (_, index) => <i key={index} style={{ height: `${34 + ((index * 29) % 46)}%` }} />)}
                  </div>
                  <div className={styles.shapeLine}>{embedding?.shape || `[B, S, ${arch.dModel}]`}</div>
                  <div className={styles.positionChip}>
                    {arch.posEncoding === "rope" ? "RoPE applied to Q · K" : arch.posEncoding === "learned" ? "learned position added" : `${arch.posEncoding} position`}
                  </div>
                </div>
              </div>
            </div>

            <Connector label="carry" />

            <div className={`${styles.flowStage} ${styles.blockStage}`}>
              <div className={styles.stageLabel}>
                <span>{hasAttention ? "Transformer block" : isCnn ? "Convolution block" : "MLP block"}</span>
                <em>× {arch.nLayers} layers</em>
              </div>
              <div className={styles.blockStack}>
                <span className={styles.stackBackOne} aria-hidden="true" />
                <span className={styles.stackBackTwo} aria-hidden="true" />
                <div className={styles.blockCard}>
                  <header className={styles.blockHead}>
                    <div className={styles.blockTitle}>
                      <LayerGlyph active={activeLayer} count={arch.nLayers} />
                      <div>
                        <strong>{hasAttention ? "Self-attention + MLP" : isCnn ? "Causal convolution" : "Feed-forward block"}</strong>
                        <span>Layer {String(activeLayer + 1).padStart(2, "0")} / {arch.nLayers} · {layer.preNorm ? "pre-norm" : "post-norm"}</span>
                      </div>
                    </div>
                    <div className={styles.blockControls} data-canvas-control>
                      <button type="button" className={styles.iconButton} disabled={activeLayer === 0} onClick={() => setActiveLayer((value) => Math.max(0, value - 1))} aria-label="Previous layer"><ChevronLeft size={14} /></button>
                      <button type="button" className={styles.iconButton} disabled={activeLayer >= arch.nLayers - 1} onClick={() => setActiveLayer((value) => Math.min(arch.nLayers - 1, value + 1))} aria-label="Next layer"><ChevronRight size={14} /></button>
                      <button type="button" className={styles.interiorToggle} onClick={() => setInteriorOpen((value) => !value)} aria-pressed={interiorOpen}>
                        {interiorOpen ? "Hide" : "Show"} interior <ChevronDown size={12} className={interiorOpen ? styles.chevronUp : ""} />
                      </button>
                    </div>
                  </header>

                  <div className={styles.blockBody}>
                    <div className={styles.residualRail} aria-hidden="true"><span>residual stream</span><i /></div>
                    <div className={styles.studioBlockFlow}>
                      {custom ? (
                        <div className={styles.customBlock}>
                          <Badge tone="amber">custom module</Badge>
                          <strong>{custom.label}</strong>
                          <p>Academy will not invent the internal tensors of a registered custom module.</p>
                        </div>
                      ) : isMlp ? (
                        <>
                          <div className={styles.blockMiniRow}>
                            <span>Residual stream</span>
                            <span className={styles.miniFlowLine} aria-hidden="true" />
                            <span>{stageShape}</span>
                          </div>
                          <div className={styles.blockNodeRow} {...selectable(norm1?.id)}>
                            <span className={styles.blockNodeLabel}><span className={styles.kindDotNorm} />Normalization</span>
                            <span>{arch.normType.toUpperCase()}</span>
                          </div>
                          <div className={styles.blockLink}><span>+</span></div>
                          <div className={`${styles.moduleCard} ${styles.mlpModule}`} {...selectable(arch.family === "mlp" ? up?.id : mlp?.id)}>
                            <header><span className={styles.moduleKicker}>Feed-forward</span><strong>{arch.activation.toUpperCase()} projection</strong><Badge tone="amber">{arch.dFf.toLocaleString("en-US")} wide</Badge></header>
                            <div className={styles.mlpVisual}>
                              <span><small>{arch.dModel}</small><i style={{ width: "22%" }} /></span>
                              <span><small>{arch.dFf}</small><i style={{ width: "100%" }} /></span>
                              <span><small>{arch.dModel}</small><i style={{ width: "22%" }} /></span>
                            </div>
                            <p>Expand, apply {arch.activation.toUpperCase()}, project back to the residual width.</p>
                            <div className={styles.moduleFooter}><span>{mlp ? formatParamCount(mlp.params) : "—"} params</span><span>{mlp?.shape}</span></div>
                          </div>
                        </>
                      ) : (
                        <>
                          <div className={styles.blockMiniRow}>
                            <span>Residual stream</span>
                            <span className={styles.miniFlowLine} aria-hidden="true" />
                            <span>{stageShape}</span>
                          </div>
                          <div className={styles.blockNodeRow} {...selectable(norm1?.id)}>
                            <span className={styles.blockNodeLabel}><span className={styles.kindDotNorm} />Normalization</span>
                            <span>{arch.normType.toUpperCase()}</span>
                          </div>
                          <div className={styles.blockLink}><span>+</span></div>
                          <div className={styles.attentionModule}>
                            <header className={styles.moduleHeader} {...selectable(qkv?.id)}>
                              <div>
                                <span className={styles.moduleKicker}>{isCnn ? "Local mixing" : "Self-attention"}</span>
                                <strong>{isCnn ? "Causal convolution" : `${arch.attentionMode.toUpperCase()} attention`}</strong>
                              </div>
                              <Badge tone="violet">{isCnn ? `kernel ${layer.kernelSize}` : `${arch.nQ}Q / ${arch.nKv}KV`}</Badge>
                            </header>
                            {isCnn ? (
                              <div className={styles.cnnVisual}>
                                <span /><span /><span /><span /><span /><span /><span />
                                <small>{layer.kernelSize}-tap causal kernel · left padding only</small>
                              </div>
                            ) : interiorOpen ? (
                              <div className={styles.attentionBody}>
                                <div className={styles.qkvColumn}>
                                  {(["Q", "K", "V"] as const).map((label) => (
                                    <span key={label} className={styles.qkvChip}><b>{label}</b><small>{label === "Q" ? `${arch.nQ} × ${arch.dH}` : `${arch.nKv} × ${arch.dH}`}</small></span>
                                  ))}
                                  <span className={styles.scaleChip}>scale 1/√{arch.dH}</span>
                                </div>
                                <div className={styles.miniMatrixBlock}>
                                  <div className={styles.miniMatrixTop}><span>Q</span><span>K →</span></div>
                                  <div className={styles.miniMatrix} style={{ gridTemplateColumns: `repeat(${Math.max(1, tokenPreview.length)}, 1fr)` }} role="img" aria-label={`Attention weight preview for ${tokenPreview.length} tokens, head ${head + 1}`}>
                                    {tokenPreview.map((rowToken, rowIndex) => tokenPreview.map((colToken, colIndex) => {
                                      const weight = attention?.weights[rowIndex]?.[colIndex] ?? 0;
                                      const masked = attention ? !Number.isFinite(attention.scores[rowIndex]?.[colIndex]) : colIndex > rowIndex;
                                      return <span key={`${rowIndex}-${colIndex}`} className={masked ? styles.miniCellMasked : styles.miniCell} style={masked ? undefined : { backgroundColor: `color-mix(in srgb, var(--ac-violet) ${Math.round(12 + weight * 74)}%, var(--ac-surface-2))` }} title={`${rowToken.text} → ${colToken.text}: ${weight.toFixed(3)}`} />;
                                    }))}
                                  </div>
                                  <div className={styles.miniMatrixLabels}>{tokenPreview.map((token, index) => <span key={`${token.text}-${index}`}>{compactToken(token.text, 6)}</span>)}</div>
                                </div>
                                <div className={styles.attentionAside}>
                                  <div className={styles.headStack}>
                                    {Array.from({ length: Math.min(4, arch.nQ) }, (_, index) => (
                                      <button key={index} type="button" data-canvas-control className={head === index ? styles.headChipActive : styles.headChip} onClick={(event) => { event.stopPropagation(); setHead(index); }} aria-pressed={head === index} aria-label={`Show attention head ${index + 1}`}>h{index + 1}</button>
                                    ))}
                                  </div>
                                  <span>{attention?.causal ? "causal mask" : "bidirectional"}</span>
                                  <span>softmax · untrained</span>
                                </div>
                              </div>
                            ) : (
                              <div className={styles.collapsedInterior}>
                                <span className={styles.collapsedBar} /><span className={styles.collapsedBar} /><span className={styles.collapsedBar} />
                                <small>{formatParamCount(qkv?.params || 0)} QKV parameters · {arch.dH} dims per head</small>
                              </div>
                            )}
                            <div className={styles.moduleFooter}>
                              <span>{qkv ? formatParamCount(qkv.params) : "—"} params</span>
                              <span>{qkv?.shape}</span>
                            </div>
                          </div>
                          <div className={styles.blockLink}><span>+</span></div>
                          <div className={styles.blockNodeRow} {...selectable(norm2?.id)}>
                            <span className={styles.blockNodeLabel}><span className={styles.kindDotNorm} />Normalization</span>
                            <span>{arch.normType.toUpperCase()}</span>
                          </div>
                          <div className={styles.blockLink}><span>+</span></div>
                          <div className={`${styles.moduleCard} ${styles.mlpModule}`} {...selectable(mlp?.id)}>
                            <header className={styles.moduleHeader}>
                              <div><span className={styles.moduleKicker}>Feed-forward</span><strong>{arch.activation === "swiglu" || arch.activation === "geglu" ? "Gated MLP + residual" : "MLP + residual"}</strong></div>
                              <Badge tone="amber">{arch.dFf.toLocaleString("en-US")} wide</Badge>
                            </header>
                            <div className={styles.mlpVisual}>
                              <span><small>{arch.dModel}</small><i style={{ width: "22%" }} /></span>
                              <span><small>{arch.dFf}</small><i style={{ width: "100%" }} /></span>
                              <span><small>{arch.dModel}</small><i style={{ width: "22%" }} /></span>
                            </div>
                            <div className={styles.moduleFooter}><span>{mlp ? formatParamCount(mlp.params) : "—"} params</span><span>{mlp?.shape}</span></div>
                          </div>
                        </>
                      )}
                    </div>
                  </div>

                  <footer className={styles.blockFooter}>
                    <span className={styles.blockFooterNote}><CircleHelp size={12} /> Click any block to inspect the exact tensor and parameter count.</span>
                    {hasAttention && <button type="button" data-canvas-control className={styles.blockFooterLink} onClick={() => onNavigate("attention")}>Open attention lab <ArrowRight size={12} /></button>}
                  </footer>
                </div>
              </div>
            </div>

            <Connector label="project" />

            <div className={styles.flowStage}>
              <div className={styles.stageLabel}><span>Output</span><em>next-token scores</em></div>
              <div className={styles.outputStack}>
                <button type="button" className={styles.outputNode} onClick={() => select(finalNorm?.id)}>
                  <span><small>Final norm</small><strong>{arch.normType.toUpperCase()}</strong></span>
                  <span className={styles.outputShape}>{finalNorm?.shape || `[B, S, ${arch.dModel}]`}</span>
                </button>
                <button type="button" className={styles.outputNode} onClick={() => select(headNode?.id)}>
                  <span><small>{hasAttention ? "LM head" : "Classifier"}</small><strong>{formatParamCount(headNode?.params || 0)} params</strong></span>
                  <span className={styles.outputShape}>{headNode?.shape || `[B, S, ${arch.vocabSize}]`}</span>
                </button>
                <div className={`${styles.logitsCard}`} {...selectable(output?.id)}>
                  <div className={styles.logitsHead}><span>{hasAttention ? "Logit field" : "Class scores"}</span><span>{arch.vocabSize.toLocaleString("en-US")} {hasAttention ? "vocab" : "classes"}</span></div>
                  <div className={styles.logitsBars} aria-hidden="true">
                    {[36, 52, 26, 70, 44, 60, 30, 48, 22, 58, 34, 64, 28, 46, 38, 54].map((height, index) => <span key={index} style={{ height: `${height}%`, opacity: 0.24 + ((index * 7) % 20) / 100 }} />)}
                  </div>
                  <div className={styles.logitsNote}><CircleHelp size={11} /> Shape preview only. No checkpoint is loaded, so no probabilities are invented.</div>
                </div>
              </div>
            </div>
          </div>

          <div className={styles.canvasZoom} data-canvas-control>
            <button type="button" onClick={() => zoomBy(0.88)} aria-label="Zoom out"><Minus size={14} /></button>
            <span>{Math.round(scale * 100)}%</span>
            <button type="button" onClick={() => zoomBy(1.14)} aria-label="Zoom in"><Plus size={14} /></button>
            <button type="button" onClick={fit} aria-label="Fit diagram to view"><Maximize2 size={13} /></button>
          </div>

          <div className={styles.canvasGuide}><MousePointerClick size={12} /> Select a component to inspect it <span>·</span> ⌘ + scroll to zoom <span>·</span> drag to pan</div>
          {hiddenTokens > 0 && <div className={styles.canvasTokenWarning}><CircleHelp size={12} /> {hiddenTokens} later tokens sit beyond the readable preview limit.</div>}

          {selectedNode && (
            <aside className={styles.inspector} data-canvas-control aria-label={`${selectedNode.label} details`}>
              <header className={styles.inspectorTop}>
                <Badge tone={KIND_TONE[selectedNode.kind]}>{KIND_LABEL[selectedNode.kind]}</Badge>
                <button type="button" className={styles.inspectorClose} onClick={() => setInspectorId(null)} aria-label="Close component inspector"><X size={15} /></button>
              </header>
              <h3 className={styles.inspectorTitle}>{selectedNode.label}</h3>
              <div className={styles.inspectorShape}>{selectedNode.shape}</div>
              <p className={styles.inspectorDescription}>{selectedNode.description}</p>
              {selectedNode.formula && <Formula>{selectedNode.formula}</Formula>}
              <div className={styles.inspectorFacts}>
                <div><span>Parameters</span><strong>{parameterLabel(selectedNode)}</strong></div>
                <div><span>Count basis</span><strong>{selectedNode.paramsExact ? "exact registry math" : "partial / unavailable"}</strong></div>
                {selectedNode.parts && selectedNode.parts.length > 0 && (
                  <div className={styles.inspectorParts}>
                    <span>Breakdown</span>
                    {selectedNode.parts.map((part) => <div key={part.label}><em>{part.label}</em><strong>{formatParamCount(part.params)}</strong></div>)}
                  </div>
                )}
              </div>
              <footer className={styles.inspectorActions}>
                {hasAttention && selectedNode.kind === "attn" && <button type="button" className={styles.inspectorPrimary} onClick={() => onNavigate("attention")}><Eye size={13} /> Open attention lab</button>}
                <button type="button" className={styles.inspectorSecondary} onClick={() => onOpenLab(arch)}><FlaskConical size={13} /> Try in custom lab</button>
              </footer>
            </aside>
          )}
        </div>

        <footer className={styles.studioFooter}>
          <div className={styles.studioMetrics}>
            <span><small>Parameters</small><strong>{formatParamCount(arch.knownParams)}</strong></span>
            <span><small>Layers</small><strong>{arch.nLayers}</strong></span>
            <span><small>d_model</small><strong>{arch.dModel}</strong></span>
            <span><small>Heads</small><strong>{arch.attentionMode === "none" ? "—" : `${arch.nQ} : ${arch.nKv}`}</strong></span>
            <span><small>Context</small><strong>{arch.maxSeqLen.toLocaleString("en-US")}</strong></span>
            <span><small>KV @ 4K</small><strong>{formatMB(arch.memory.kvCacheMB(4096))}</strong></span>
          </div>
          <div className={styles.anatomy}>
            <div className={styles.anatomyHead}><span>Parameter anatomy</span><span>from the saved config</span></div>
            <ParamBar breakdown={arch.breakdown} />
          </div>
        </footer>
      </section>

      <section className={styles.learnPanel} aria-labelledby="academy-learn-title">
        <header className={styles.learnHead}>
          <div>
            <span className={styles.learnKicker}>Reading the stack</span>
            <h2 id="academy-learn-title">Three moves, repeated {arch.nLayers} times.</h2>
            <p>{level === "beginner" ? "The same small sequence of operations is what turns a prompt into context-aware vectors. Start with any step." : "These are the exact shapes and operations of the selected registry entry. Select a step to open its component inspector above."}</p>
          </div>
          {hasAttention && <button type="button" className={styles.learnLink} onClick={() => onNavigate("walkthrough")}>Take the guided pass <ArrowUpRight size={14} /></button>}
        </header>
        <div className={styles.learnSteps}>
          {learnSteps.map((step) => (
            <button key={step.number} type="button" className={styles.learnStep} onClick={() => inspectStep(step.id, () => onNavigate("walkthrough"))} disabled={!step.id}>
              <span className={styles.learnStepNumber}>{step.number}</span>
              <span className={styles.learnStepBody}>
                <strong>{step.title}</strong>
                <span>{step.text}</span>
                <em>{step.shape}</em>
              </span>
              <ArrowUpRight size={14} className={styles.learnStepArrow} />
            </button>
          ))}
        </div>
      </section>
    </div>
  );
}

import { useEffect, useMemo, useState } from "react";
import { ArrowLeft, ArrowRight, Check, CircleHelp, GitBranch, Layers3, Sparkles, TriangleAlert, Wand2 } from "lucide-react";
import styles from "../academy.module.css";
import { formatParamCount, type NormalizedArchitecture } from "../architecture";
import { computeAttention, defaultCausal, type AttentionResult } from "../attentionMath";
import { WALKTHROUGH_STAGES, type ExplanationLevel } from "../content";
import type { AcademyTab } from "../types";
import { useTokenizedText } from "../useTokenizedText";
import { AttentionHeatmap } from "./AttentionHeatmap";
import { Badge, Formula, HeadTopology, SectionHeader, Spinner } from "./shared";

interface WalkthroughProps {
  arch: NormalizedArchitecture;
  architectures: NormalizedArchitecture[];
  level: ExplanationLevel;
  onSelectArchitecture: (id: string) => void;
  onNavigate: (tab: AcademyTab) => void;
}

function VectorStrip({ values, label, color = "cyan" }: { values: number[]; label: string; color?: string }) {
  const shown = values.slice(0, 10);
  const max = Math.max(...shown.map((value) => Math.abs(value)), 0.001);
  return (
    <div className={styles.vectorStrip}>
      <div className={styles.vectorStripLabel}>{label}</div>
      <div className={styles.vectorBars}>
        {shown.map((value, index) => (
          <div key={index} className={styles.vectorColumn}>
            <div className={styles.vectorBarTrack}><span className={styles.vectorBar} style={{ height: `${Math.max(4, Math.abs(value) / max * 100)}%`, background: `var(--ac-${color})`, opacity: value >= 0 ? 0.9 : 0.38 }} /></div>
            <span className={styles.vectorValue}>{value.toFixed(2)}</span>
          </div>
        ))}
      </div>
      <span className={styles.vectorNote}>first {shown.length} of {values.length} dims · schematic</span>
    </div>
  );
}

function RopeVisual({ dH }: { dH: number }) {
  return (
    <div className={styles.ropeWrap}>
      <svg viewBox="0 0 420 200" className={styles.ropeSvg} role="img" aria-label="Rotary position encoding rotates query and key pairs by a position-dependent angle">
        <line x1="40" y1="132" x2="390" y2="132" className={styles.ropeAxis} />
        {Array.from({ length: 18 }, (_, index) => {
          const angle = index * 0.32;
          const x = 50 + index * 18;
          const y = 100 - Math.sin(angle) * 24;
          return <circle key={index} cx={x} cy={y} r={index === 11 ? 6 : 3} className={index === 11 ? styles.ropeActive : styles.ropeDot} />;
        })}
        <path d="M 40 100 C 100 42, 160 42, 220 100 S 340 158, 390 100" className={styles.ropeWave} fill="none" />
        <text x="50" y="165" className={styles.svgLabel}>position 0</text>
        <text x="330" y="165" className={styles.svgLabel}>position t</text>
        <text x="285" y="28" className={styles.svgLabel}>d_head = {dH}</text>
      </svg>
      <div className={styles.ropeCaption}><Formula>q_t = R(t·θ) · q,  k_t = R(t·θ) · k</Formula><span>Relative dot products survive the rotation.</span></div>
    </div>
  );
}

function BlockVisual({ arch }: { arch: NormalizedArchitecture }) {
  return (
    <div className={styles.blockFlow}>
      <div className={styles.blockFlowNode}>x</div>
      <span className={styles.blockFlowArrow}>→</span>
      <div className={styles.blockFlowNode}>Norm</div>
      <span className={styles.blockFlowArrow}>→</span>
      <div className={`${styles.blockFlowNode} ${styles.blockFlowAttn}`}>Attention</div>
      <span className={styles.blockFlowArrow}>+</span>
      <div className={styles.blockFlowNode}>Norm</div>
      <span className={styles.blockFlowArrow}>→</span>
      <div className={`${styles.blockFlowNode} ${styles.blockFlowMlp}`}>MLP<span>{arch.dFf.toLocaleString("en-US")}</span></div>
      <span className={styles.blockFlowArrow}>+</span>
      <div className={styles.blockFlowResidual}>residual stream</div>
    </div>
  );
}

function LogitsVisual({ arch }: { arch: NormalizedArchitecture }) {
  return (
    <div className={styles.logitsVisual}>
      <div className={styles.logitsHeader}><span className={styles.diagramLabel}>final hidden state</span><Badge tone="cyan">[B, S, {arch.dModel}]</Badge></div>
      <div className={styles.logitsArrow}>↓ LM head · {arch.vocabSize.toLocaleString("en-US")} vocabulary rows</div>
      <div className={styles.logitsGrid}>
        {Array.from({ length: 56 }, (_, index) => <span key={index} className={index === 34 ? styles.logitTarget : styles.logitCell} />)}
      </div>
      <div className={styles.logitsFooter}><span>logits [B, S, {arch.vocabSize.toLocaleString("en-US")}]</span><span>softmax → probability per vocabulary item</span></div>
      <div className={styles.schematicNotice}><CircleHelp size={13} /> No checkpoint is loaded, so these cells show shape only — no fabricated probabilities.</div>
    </div>
  );
}

function TrainingVisual({ arch }: { arch: NormalizedArchitecture }) {
  return (
    <div className={styles.trainingVisual}>
      <svg viewBox="0 0 420 190" className={styles.lossChart} role="img" aria-label="Conceptual training loss curve">
        <line x1="38" y1="155" x2="395" y2="155" className={styles.ropeAxis} />
        <line x1="38" y1="20" x2="38" y2="155" className={styles.ropeAxis} />
        <path d="M 38 34 C 100 42, 120 86, 180 96 S 280 128, 390 142" className={styles.lossCurve} fill="none" />
        <text x="44" y="18" className={styles.svgLabel}>loss</text>
        <text x="345" y="176" className={styles.svgLabel}>updates</text>
      </svg>
      <div className={styles.trainingSteps}>
        <span><b>1</b> predict next token</span>
        <span><b>2</b> cross-entropy loss</span>
        <span><b>3</b> backpropagate</span>
        <span><b>4</b> optimizer step</span>
      </div>
      <div className={styles.schematicNotice}><CircleHelp size={13} /> Conceptual loop. Loss values depend on data, optimizer and checkpoint, none of which are stored in this architecture config.</div>
      <div className={styles.trainingMeta}>{formatParamCount(arch.knownParams)} parameters would receive gradients in a real training job.</div>
    </div>
  );
}

function AttentionFacts({ result, arch }: { result: AttentionResult; arch: NormalizedArchitecture }) {
  return (
    <div className={styles.attentionFacts}>
      <div><span>query head</span><strong>{result.head + 1} / {arch.nQ}</strong></div>
      <div><span>KV head</span><strong>{result.kvHead + 1} / {arch.nKv}</strong></div>
      <div><span>scale</span><strong>1/√{result.dH} = {result.scale.toFixed(4)}</strong></div>
      <div><span>mask</span><strong>{result.causal ? "causal" : "bidirectional"}</strong></div>
    </div>
  );
}

export function Walkthrough({ arch, architectures, level, onSelectArchitecture, onNavigate }: WalkthroughProps) {
  const [text, setText] = useState("The cat sat on the mat.");
  const [stageIndex, setStageIndex] = useState(0);
  const [head, setHead] = useState(0);
  const [selectedCell, setSelectedCell] = useState({ row: 0, col: 0 });
  const tokenizer = useTokenizedText(text);
  const eligible = architectures.filter((item) => item.attentionMode !== "none");
  const stage = WALKTHROUGH_STAGES[stageIndex];
  const attention = useMemo(() => computeAttention(arch, tokenizer.tokens, { head, causal: defaultCausal(arch) }), [arch, tokenizer.tokens, head]);
  const tokenRow = attention?.tokens[selectedCell.row] || tokenizer.tokens[0];

  useEffect(() => {
    if (!attention) return;
    setSelectedCell((current) => ({ row: Math.min(current.row, attention.tokens.length - 1), col: Math.min(current.col, attention.tokens.length - 1) }));
  }, [attention]);

  useEffect(() => { setHead(0); }, [arch.id]);

  if (arch.attentionMode === "none") {
    return (
      <div className={styles.walkthrough}>
        <SectionHeader kicker="guided pass" title="Follow a token through a Transformer" description="This architecture has no attention blocks. Choose a transformer to run the guided attention walkthrough." />
        <div className={styles.empty}><Layers3 size={22} /><h3>{arch.name} is not a Transformer</h3><p>Academy keeps the distinction: a pure MLP or CNN has no Q/K/V path to walk through.</p><div className={styles.emptyAction}><select className={styles.select} value="" onChange={(event) => onSelectArchitecture(event.target.value)} aria-label="Choose a transformer"><option value="" disabled>Choose a transformer…</option>{eligible.map((item) => <option key={item.id} value={item.id}>{item.name}</option>)}</select></div></div>
      </div>
    );
  }

  const facts = (() => {
    switch (stage.id) {
      case "tokens": return [["token count", String(tokenizer.tokens.length)], ["vocabulary", arch.vocabSize.toLocaleString("en-US")], ["max context", arch.maxSeqLen.toLocaleString("en-US")]];
      case "embed": return [["embedding matrix", `${arch.vocabSize.toLocaleString("en-US")} × ${arch.dModel}`], ["parameters", formatParamCount(arch.breakdown.embedding)], ["token vectors", `${tokenizer.tokens.length} × ${arch.dModel}`]];
      case "position": return [["encoding", arch.posEncoding], ["max positions", arch.maxSeqLen.toLocaleString("en-US")], ["learned parameters", formatParamCount(arch.breakdown.position)]];
      case "qkv": return [["Q shape", `[B, ${arch.nQ}, S, ${arch.dH}]`], ["K/V shape", `[B, ${arch.nKv}, S, ${arch.dH}]`], ["mode", arch.attentionMode.toUpperCase()]];
      case "scores": return [["matrix", "S × S per head"], ["scale", `1/√${arch.dH}`], ["mask", defaultCausal(arch) ? "causal" : "bidirectional"]];
      case "mix": return [["heads", `${arch.nQ} query heads`], ["KV sharing", `${arch.groupSize} queries / KV`], ["output", `[B, S, ${arch.dModel}]`]];
      case "residual": return [["placement", arch.preNorm ? "pre-norm" : "post-norm"], ["FFN width", arch.dFf.toLocaleString("en-US")], ["activation", arch.activation.toUpperCase()]];
      case "logits": return [["head", arch.tieEmbeddings ? "tied LM head" : "LM head"], ["vocab logits", arch.vocabSize.toLocaleString("en-US")], ["head params", formatParamCount(arch.breakdown.head)]];
      default: return [["blocks", String(arch.nLayers)], ["parameters", formatParamCount(arch.knownParams)], ["weights loaded", "0"]];
    }
  })();

  return (
    <div className={styles.walkthrough}>
      <SectionHeader kicker="guided pass" title="Follow a token through the real stack" description="The tokenizer call is live. Later vector values come from deterministic schematic projections, because no checkpoint weights are loaded." aside={<button type="button" className={styles.secondaryButton} onClick={() => onNavigate("attention")}>Open attention lab <ArrowRight size={13} /></button>} />
      <div className={styles.promptPanel}>
        <div className={styles.promptField}>
          <label htmlFor="walkthrough-prompt" className={styles.inputLabel}>Prompt</label>
          <textarea id="walkthrough-prompt" className={styles.textarea} value={text} maxLength={220} onChange={(event) => setText(event.target.value)} rows={2} />
          <div className={styles.promptMeta}>
            <span>{tokenizer.loading ? <><Spinner /> tokenizing…</> : <>{tokenizer.tokens.length} tokens · {text.length} characters</>}</span>
            {tokenizer.approximate && <Badge tone="amber">word split fallback</Badge>}
            {!tokenizer.approximate && !tokenizer.loading && <Badge tone="green">live tokenizer</Badge>}
          </div>
        </div>
        <div className={styles.promptField}>
          <label htmlFor="walkthrough-arch" className={styles.inputLabel}>Architecture</label>
          <select id="walkthrough-arch" className={styles.select} value={arch.id} onChange={(event) => onSelectArchitecture(event.target.value)}>
            {eligible.map((item) => <option key={item.id} value={item.id}>{item.name} — {item.nLayers}L · {item.attentionMode.toUpperCase()} {item.nQ}:{item.nKv}</option>)}
          </select>
          <div className={styles.promptMeta}><span>{arch.familyLabel}</span><Badge tone="violet">{arch.architectureLabel}</Badge></div>
        </div>
      </div>
      {tokenizer.error && <div className={styles.inlineWarning}><TriangleAlert size={14} /><span>{tokenizer.error}</span><button type="button" className={styles.ghostButton} onClick={tokenizer.retry}>Retry</button></div>}

      <div className={styles.stageLayout}>
        <nav className={styles.stageRail} aria-label="Walkthrough stages">
          {WALKTHROUGH_STAGES.map((item, index) => (
            <button key={item.id} type="button" className={index === stageIndex ? styles.stageButtonActive : styles.stageButton} onClick={() => setStageIndex(index)} aria-current={index === stageIndex}>
              <span className={styles.stageNumber}>{String(index + 1).padStart(2, "0")}</span>
              <span><strong>{item.title}</strong><small>{item.short}</small></span>
              {index < stageIndex && <Check size={13} className={styles.stageDone} />}
            </button>
          ))}
        </nav>

        <section className={styles.stageBody} key={stage.id}>
          <div className={styles.stageCopy}>
            <div className={styles.kicker}>stage {String(stageIndex + 1).padStart(2, "0")} / {String(WALKTHROUGH_STAGES.length).padStart(2, "0")}</div>
            <h3 className={styles.stageHeading}>{stage.title}</h3>
            <p className={styles.stageText}>{level === "beginner" ? stage.beginner : stage.advanced}</p>
            <Formula>{stage.formula}</Formula>
            <div className={styles.stageFacts}>
              {facts.map(([label, value]) => <div key={label}><span>{label}</span><strong>{value}</strong></div>)}
            </div>
          </div>
          <div className={styles.stageVisual}>
            {stage.id === "tokens" && (
              <div className={styles.tokenStage}>
                <div className={styles.tokenStageText}>“{text}”</div>
                <div className={styles.tokenLine}>
                  {tokenizer.tokens.map((token, index) => (
                    <span key={`${token.text}-${index}`} className={styles.tokenChip}><span className={styles.tokenId}>{token.id === null ? "?" : token.id}</span>{token.text}</span>
                  ))}
                </div>
                <div className={styles.tokenStageFoot}>{tokenizer.approximate ? "Fallback word split: IDs are unknown, not invented." : "IDs and pieces come from the live tokenizer endpoint."}</div>
              </div>
            )}
            {stage.id === "embed" && (
              <div className={styles.embedStage}>
                <div className={styles.embedToken}>{tokenRow?.text || "token"}</div>
                <div className={styles.embedArrow}>lookup row {tokenRow?.id ?? "?"}</div>
                <div className={styles.embedMatrix} aria-hidden="true">
                  {Array.from({ length: 12 }, (_, index) => <span key={index} style={{ opacity: 0.2 + (index % 5) * 0.14 }} />)}
                </div>
                <div className={styles.embedMeta}>a {arch.dModel}-dimensional learned vector<br /><span>values withheld — weights not loaded</span></div>
              </div>
            )}
            {stage.id === "position" && <RopeVisual dH={arch.dH} />}
            {stage.id === "qkv" && (
              <div className={styles.qkvStage}>
                <div className={styles.qkvShapes}><span>Q <b>[B, {arch.nQ}, S, {arch.dH}]</b></span><span>K <b>[B, {arch.nKv}, S, {arch.dH}]</b></span><span>V <b>[B, {arch.nKv}, S, {arch.dH}]</b></span></div>
                <HeadTopology nQ={arch.nQ} nKv={arch.nKv} />
                <div className={styles.qkvNote}>{arch.nQ} query heads share {arch.nKv} KV head{arch.nKv === 1 ? "" : "s"} · {arch.attentionMode.toUpperCase()}</div>
              </div>
            )}
            {(stage.id === "scores" || stage.id === "mix") && attention && (
              <div className={styles.attentionStage}>
                <div className={styles.attentionStageTop}>
                  <Badge tone="cyan">{stage.id === "scores" ? "softmax(QKᵀ / √d + mask)" : "A · V"}</Badge>
                  <div className={styles.headPicker}>
                    {Array.from({ length: Math.min(arch.nQ, 8) }, (_, index) => <button key={index} type="button" className={index === head ? styles.headButtonActive : styles.headButton} onClick={() => setHead(index)} aria-pressed={index === head}>h{index + 1}</button>)}
                  </div>
                </div>
                {stage.id === "scores" ? <AttentionHeatmap result={attention} selected={selectedCell} onSelect={setSelectedCell} compact /> : (
                  <div className={styles.mixStage}>
                    <div className={styles.mixRow}><span>query token</span><strong>{attention.tokens[selectedCell.row]?.text}</strong></div>
                    <VectorStrip values={attention.output[selectedCell.row]} label="attention output (head)" color="cyan" />
                    <div className={styles.mixTop}><span>Top context for this row</span>{attention.top[selectedCell.row] && <Badge tone="green">→ {attention.tokens[attention.top[selectedCell.row].tokenIndex]?.text} · {attention.top[selectedCell.row].weight.toFixed(2)}</Badge>}</div>
                  </div>
                )}
                <AttentionFacts result={attention} arch={arch} />
                <div className={styles.schematicNotice}><CircleHelp size={13} /> Schematic projection from saved dimensions. Not a trained checkpoint attention map.</div>
              </div>
            )}
            {stage.id === "residual" && <BlockVisual arch={arch} />}
            {stage.id === "logits" && <LogitsVisual arch={arch} />}
            {stage.id === "training" && <TrainingVisual arch={arch} />}
          </div>
          <div className={styles.stageNav}>
            <button type="button" className={styles.secondaryButton} onClick={() => setStageIndex((value) => Math.max(0, value - 1))} disabled={stageIndex === 0}><ArrowLeft size={14} /> Previous</button>
            <div className={styles.progressTrack}><span className={styles.progressFill} style={{ width: `${((stageIndex + 1) / WALKTHROUGH_STAGES.length) * 100}%` }} /></div>
            {stageIndex < WALKTHROUGH_STAGES.length - 1
              ? <button type="button" className={styles.primaryButton} onClick={() => setStageIndex((value) => Math.min(WALKTHROUGH_STAGES.length - 1, value + 1))}>Next stage <ArrowRight size={14} /></button>
              : <button type="button" className={styles.primaryButton} onClick={() => onNavigate("home")}>Inspect the stack <Layers3 size={14} /></button>}
          </div>
        </section>
      </div>
    </div>
  );
}

import { useEffect, useMemo, useState } from "react";
import { CircleHelp, Eye, Layers3, RefreshCw, TriangleAlert } from "lucide-react";
import styles from "../academy.module.css";
import type { NormalizedArchitecture } from "../architecture";
import { computeAttention, defaultCausal, formatWeight, headShareSummary, tokenLimitFor } from "../attentionMath";
import type { ExplanationLevel } from "../content";
import { useTokenizedText } from "../useTokenizedText";
import { AttentionHeatmap } from "./AttentionHeatmap";
import { Badge, Formula, HeadTopology, SectionHeader, Spinner } from "./shared";

interface AttentionLabProps {
  arch: NormalizedArchitecture;
  architectures: NormalizedArchitecture[];
  level: ExplanationLevel;
  onSelectArchitecture: (id: string) => void;
}

export function AttentionLab({ arch, architectures, level, onSelectArchitecture }: AttentionLabProps) {
  const [text, setText] = useState("The cat sat on the mat.");
  const [head, setHead] = useState(0);
  const [causal, setCausal] = useState(defaultCausal(arch));
  const [seed, setSeed] = useState(0);
  const [selected, setSelected] = useState({ row: 0, col: 0 });
  const tokenizer = useTokenizedText(text);
  const eligible = architectures.filter((item) => item.attentionMode !== "none");
  const limit = tokenLimitFor(arch);
  const hidden = Math.max(0, tokenizer.tokens.length - limit);
  const result = useMemo(() => computeAttention(arch, tokenizer.tokens, { head, causal, seed: `${arch.id}:${seed}` }), [arch, tokenizer.tokens, head, causal, seed]);

  useEffect(() => { setHead(0); setCausal(defaultCausal(arch)); setSelected({ row: 0, col: 0 }); }, [arch.id]);
  useEffect(() => {
    if (!result) return;
    setSelected((current) => ({ row: Math.min(current.row, result.tokens.length - 1), col: Math.min(current.col, result.tokens.length - 1) }));
  }, [result]);

  if (arch.attentionMode === "none") {
    return (
      <div className={styles.attentionLab}>
        <SectionHeader kicker="attention lab" title="Attention needs a Transformer" description="Choose an architecture with attention blocks. Pure MLP and CNN specs stay in the library, but there is no Q/K/V map to draw for them." />
        <div className={styles.empty}><Layers3 size={22} /><h3>{arch.name} has no attention</h3><p>The lab will not invent heads for an architecture that does not have them.</p><div className={styles.emptyAction}><select className={styles.select} value="" onChange={(event) => onSelectArchitecture(event.target.value)} aria-label="Choose a transformer"><option value="" disabled>Choose a transformer…</option>{eligible.map((item) => <option key={item.id} value={item.id}>{item.name}</option>)}</select></div></div>
      </div>
    );
  }

  const cell = result ? {
    weight: result.weights[selected.row][selected.col],
    score: result.scores[selected.row][selected.col],
    masked: !Number.isFinite(result.scores[selected.row][selected.col]),
    query: result.tokens[selected.row],
    key: result.tokens[selected.col],
    entropy: result.entropyBits[selected.row],
    top: result.top[selected.row],
    rank: result.weights[selected.row].filter((weight) => weight > result.weights[selected.row][selected.col]).length + 1,
  } : null;
  const averageEntropy = result ? result.entropyBits.reduce((sum, value) => sum + value, 0) / Math.max(1, result.entropyBits.length) : 0;
  const focusedRow = result?.weights[selected.row] || [];

  return (
    <div className={styles.attentionLab}>
      <SectionHeader kicker="attention lab" title="Watch every token choose its context" description={level === "beginner" ? "Each query token scores every key token, then turns those scores into shares that add to 100%. The matrix is computed live from this saved architecture." : "Scaled dot products are softmaxed per query row. The heatmap, entropy and output vectors are computed live; projections are deterministic because no trained checkpoint is loaded."} aside={<Badge tone="amber" dot>untrained schematic projections</Badge>} />

      <div className={styles.labToolbar}>
        <div className={styles.labField}>
          <label htmlFor="attention-arch" className={styles.inputLabel}>Architecture</label>
          <select id="attention-arch" className={styles.select} value={arch.id} onChange={(event) => onSelectArchitecture(event.target.value)}>
            {eligible.map((item) => <option key={item.id} value={item.id}>{item.name} — {item.nQ}:{item.nKv} {item.attentionMode.toUpperCase()}</option>)}
          </select>
        </div>
        <div className={`${styles.labField} ${styles.labFieldWide}`}>
          <label htmlFor="attention-text" className={styles.inputLabel}>Prompt</label>
          <input id="attention-text" className={styles.input} value={text} maxLength={160} onChange={(event) => setText(event.target.value)} />
          <div className={styles.labMeta}>
            {tokenizer.loading ? <><Spinner /> tokenizing…</> : <>{result?.tokens.length || 0} tokens shown · limit {limit}</>}
            {tokenizer.approximate && <Badge tone="amber">fallback split</Badge>}
            {!tokenizer.approximate && !tokenizer.loading && <Badge tone="green">live tokenizer</Badge>}
          </div>
        </div>
        <div className={styles.labField}>
          <span className={styles.inputLabel}>Mask</span>
          <button type="button" className={result?.causal ? styles.toggleOn : styles.toggle} onClick={() => setCausal((value) => !value)} aria-pressed={!!result?.causal}>
            <span className={styles.toggleTrack}><span className={styles.toggleThumb} /></span>
            {result?.causal ? "causal" : "bidirectional"}
          </button>
        </div>
        <div className={styles.labField}>
          <span className={styles.inputLabel}>Projection</span>
          <button type="button" className={styles.secondaryButton} onClick={() => { setSeed((value) => value + 1); setSelected({ row: 0, col: 0 }); }}><RefreshCw size={13} /> Reseed</button>
        </div>
      </div>

      {hidden > 0 && <div className={styles.inlineWarning}><TriangleAlert size={14} /><span>{hidden} token{hidden === 1 ? " is" : "s are"} hidden to keep the matrix readable. Edit the prompt to focus the view.</span></div>}
      {tokenizer.error && <div className={styles.inlineWarning}><TriangleAlert size={14} /><span>{tokenizer.error}</span><button type="button" className={styles.ghostButton} onClick={tokenizer.retry}>Retry</button></div>}

      <div className={styles.matrixHead}>
        <div>
          <div className={styles.kicker}>matrix</div>
          <h3 className={styles.panelTitle}>Who looks at whom</h3>
        </div>
        <div className={styles.headPicker}>
          {Array.from({ length: arch.nQ }, (_, index) => <button key={index} type="button" className={index === head ? styles.headButtonActive : styles.headButton} aria-pressed={index === head} onClick={() => setHead(index)}>h{index + 1}</button>)}
        </div>
        <span className={styles.matrixHeadNote}>head h{head + 1} → KV k{(result?.kvHead ?? 0) + 1}</span>
      </div>

      <div className={styles.labGrid}>
        <section className={styles.heatmapPanel}>
          {result ? <AttentionHeatmap result={result} selected={selected} onSelect={setSelected} /> : <div className={styles.listEmpty}>Add a prompt to compute attention.</div>}
          <div className={styles.matrixLegend}><span><i className={styles.legendLow} /> low</span><span><i className={styles.legendHigh} /> high</span><span>rows = queries · columns = keys</span></div>
          <div className={styles.matrixFormula}><Formula>A = softmax(QKᵀ / √d{result?.causal ? " + causal mask" : ""})</Formula><span>Each row sums to 1.000.</span></div>
        </section>

        <aside className={styles.cellPanel}>
          <div className={styles.cellPanelHead}><Eye size={14} /><span>selected edge</span></div>
          {cell ? (
            <>
              <div className={styles.cellTokens}><span>{cell.query.text}</span><b>→</b><span>{cell.key.text}</span></div>
              <div className={styles.cellWeight}>{cell.masked ? "masked" : formatWeight(cell.weight, 4)}<small>attention weight</small></div>
              <div className={styles.cellGrid}>
                <div><span>scaled score</span><strong>{cell.masked ? "−∞" : formatWeight(cell.score, 3)}</strong></div>
                <div><span>rank in row</span><strong>{cell.masked ? "—" : `${cell.rank} of ${focusedRow.length}`}</strong></div>
                <div><span>row entropy</span><strong>{(cell.entropy * 100).toFixed(0)}%</strong></div>
                <div><span>top key</span><strong>{result?.tokens[cell.top.tokenIndex]?.text || "—"}</strong></div>
              </div>
              <div className={styles.cellBars}>
                <div className={styles.inspectorSubhead}>row distribution</div>
                {focusedRow.map((weight, index) => (
                  <button type="button" key={index} className={index === selected.col ? styles.cellBarActive : styles.cellBar} onClick={() => setSelected({ row: selected.row, col: index })}>
                    <span>{result?.tokens[index].text}</span>
                    <i style={{ width: `${Math.max(1, weight * 100)}%` }} />
                    <b>{formatWeight(weight, 2)}</b>
                  </button>
                ))}
              </div>
            </>
          ) : <p className={styles.listEmpty}>Select a cell in the matrix.</p>}
          <div className={styles.cellNote}><CircleHelp size={12} /> Scores use deterministic, untrained projections, not checkpoint weights.</div>
        </aside>
      </div>

      <div className={styles.labLower}>
        <section className={styles.labPanel}>
          <div className={styles.panelHeader}><div><div className={styles.kicker}>shape</div><h3 className={styles.panelTitle}>Head topology</h3></div><Badge tone="cyan">{arch.attentionMode.toUpperCase()}</Badge></div>
          <HeadTopology nQ={arch.nQ} nKv={arch.nKv} />
          <p className={styles.labNote}>{headShareSummary(arch)}. Every query head keeps its own Q projection; {arch.nKv === 1 ? "the single KV head is shared" : "KV heads are shared within groups"}.</p>
        </section>
        <section className={styles.labPanel}>
          <div className={styles.panelHeader}><div><div className={styles.kicker}>readout</div><h3 className={styles.panelTitle}>This projection</h3></div><Badge tone="violet">{result?.dH} dims</Badge></div>
          <div className={styles.labMetrics}>
            <div><span>average row entropy</span><strong>{(averageEntropy * 100).toFixed(0)}%</strong><small>0% = one-hot, 100% = flat</small></div>
            <div><span>query / key tokens</span><strong>{result?.tokens.length} / {result?.tokens.length}</strong><small>{result?.causal ? "lower-triangular visible" : "all pairs visible"}</small></div>
            <div><span>scale</span><strong>{result?.scale.toFixed(4)}</strong><small>1 / √{arch.dH}</small></div>
          </div>
          <p className={styles.labNote}>{level === "beginner" ? "A high-entropy row spreads its attention across many tokens. A low-entropy row is choosy. Neither is automatically good or bad." : "Entropy is normalized by log₂(S), so it is comparable across prompt lengths. The mask makes future keys unselectable before softmax."}</p>
        </section>
      </div>
    </div>
  );
}

import { useState } from "react";
import { ArrowRight, GitCompare, Info, Plus, X } from "lucide-react";
import styles from "../academy.module.css";
import { formatExact, formatMB, formatParamCount, type NormalizedArchitecture } from "../architecture";
import type { ExplanationLevel } from "../content";
import { Badge, HeadTopology, MiniStack, ModeBadge, ParamBar, SectionHeader } from "./shared";

interface CompareViewProps {
  architectures: NormalizedArchitecture[];
  compareIds: string[];
  level: ExplanationLevel;
  onToggleCompare: (id: string) => void;
  onOpenArchitecture: (id: string) => void;
}

const familyTone: Record<string, string> = { decoder_only: "violet", encoder_only: "cyan", hybrid: "pink", mlp: "amber", cnn: "green", encoder_decoder: "blue", unknown: "neutral" };

export function CompareView({ architectures, compareIds, level, onToggleCompare, onOpenArchitecture }: CompareViewProps) {
  const [pick, setPick] = useState("");
  const selected = compareIds.map((id) => architectures.find((arch) => arch.id === id)).filter((arch): arch is NormalizedArchitecture => Boolean(arch));
  const available = architectures.filter((arch) => !compareIds.includes(arch.id));
  const maxParams = Math.max(...selected.map((arch) => arch.knownParams), 1);
  const analysis: string[] = [];
  if (selected.length >= 2) {
    const byParams = [...selected].sort((a, b) => b.knownParams - a.knownParams);
    const byCache = [...selected].sort((a, b) => b.memory.kvCacheMB(4096) - a.memory.kvCacheMB(4096));
    const byDepth = [...selected].sort((a, b) => b.nLayers - a.nLayers);
    analysis.push(`${byParams[0].name} has the largest parameter count at ${formatParamCount(byParams[0].knownParams)}, ${(byParams[0].knownParams / Math.max(1, byParams[byParams.length - 1].knownParams)).toFixed(1)}× the smallest.`);
    analysis.push(`${byCache[0].name} stores ${formatMB(byCache[0].memory.kvCacheMB(4096))} of KV cache at 4K context; ${byCache[byCache.length - 1].name} stores ${formatMB(byCache[byCache.length - 1].memory.kvCacheMB(4096))}.`);
    analysis.push(`${byDepth[0].name} is the deepest stack (${byDepth[0].nLayers} blocks); ${byDepth[byDepth.length - 1].name} is the shallowest (${byDepth[byDepth.length - 1].nLayers}).`);
  }

  return (
    <div className={styles.compare}>
      <SectionHeader kicker="side by side" title="Put real architectures next to each other" description={level === "beginner" ? "Compare the shapes that decide parameter count, memory and how much context attention can mix. No benchmark scores, because none were measured." : "Every row is computed from the saved config. Cache and training rows use the same planning formulas as the estimator; they are estimates, not profiler traces."} aside={<Badge tone={selected.length >= 2 ? "green" : "neutral"} dot>{selected.length} of 4 selected</Badge>} />

      <div className={styles.compareToolbar}>
        <div className={styles.comparePicker}>
          <select className={styles.select} value={pick} onChange={(event) => setPick(event.target.value)} aria-label="Architecture to add to comparison">
            <option value="">Add an architecture…</option>
            {available.map((arch) => <option key={arch.id} value={arch.id}>{arch.name} — {arch.familyLabel}</option>)}
          </select>
          <button type="button" className={styles.secondaryButton} disabled={!pick || compareIds.length >= 4} onClick={() => { if (pick) { onToggleCompare(pick); setPick(""); } }}><Plus size={14} /> Add</button>
        </div>
        <span className={styles.compareToolbarNote}>Pick up to four. Remove a column at any time.</span>
      </div>

      {selected.length < 2 ? (
        <div className={styles.empty}><GitCompare size={24} /><h3>Two architectures make a comparison</h3><p>Add at least one more real registry architecture to see shapes and costs side by side.</p></div>
      ) : (
        <>
          <div className={styles.compareScroll}>
            <div className={styles.compareTable} style={{ gridTemplateColumns: `148px repeat(${selected.length}, minmax(196px, 1fr))` }}>
              <div className={styles.compareLabelCell} />
              {selected.map((arch) => (
                <div key={arch.id} className={styles.compareColumnHead}>
                  <div className={styles.compareHeadTop}><Badge tone={familyTone[arch.family] || "neutral"}>{arch.isCustom ? "yours" : "built-in"}</Badge><button type="button" className={styles.iconButton} onClick={() => onToggleCompare(arch.id)} aria-label={`Remove ${arch.name} from comparison`}><X size={13} /></button></div>
                  <button type="button" className={styles.compareName} onClick={() => onOpenArchitecture(arch.id)}>{arch.name}</button>
                  <div className={styles.compareSub}><ModeBadge arch={arch} /><span>{arch.nLayers}L · d{arch.dModel}</span></div>
                  <div className={styles.compareBar}><span style={{ width: `${(arch.knownParams / maxParams) * 100}%` }} /></div>
                  <div className={styles.compareBarLabel}>{formatParamCount(arch.knownParams)} params</div>
                </div>
              ))}

              <div className={styles.compareRowLabel}>Family</div>
              {selected.map((arch) => <div key={arch.id} className={styles.compareCell}>{arch.familyLabel}<small>{arch.implementationLabel}</small></div>)}
              <div className={styles.compareRowLabel}>Parameters</div>
              {selected.map((arch) => <div key={arch.id} className={styles.compareCell}>{formatExact(arch.knownParams)}<small>{formatMB(arch.memory.weightsMB)} bf16 weights</small></div>)}
              <div className={styles.compareRowLabel}>Depth × width</div>
              {selected.map((arch) => <div key={arch.id} className={styles.compareCell}>{arch.nLayers} × {arch.dModel}<small>head dim {arch.dH}</small></div>)}
              <div className={styles.compareRowLabel}>Attention</div>
              {selected.map((arch) => <div key={arch.id} className={styles.compareCell}>{arch.attentionMode === "none" ? "none" : `${arch.nQ} Q / ${arch.nKv} KV`}<small>{arch.attentionMode === "none" ? "no Q/K/V path" : `${arch.attentionMode.toUpperCase()} · ${arch.groupSize} queries per KV`}</small></div>)}
              <div className={styles.compareRowLabel}>Feed-forward</div>
              {selected.map((arch) => <div key={arch.id} className={styles.compareCell}>{arch.dFf.toLocaleString("en-US")}<small>{arch.activation.toUpperCase()} · {arch.normType.toUpperCase()}</small></div>)}
              <div className={styles.compareRowLabel}>Norm placement</div>
              {selected.map((arch) => <div key={arch.id} className={styles.compareCell}>{arch.preNorm ? "pre-norm" : "post-norm"}<small>{arch.qkNorm ? "QK norm on" : "QK norm off"}</small></div>)}
              <div className={styles.compareRowLabel}>Position</div>
              {selected.map((arch) => <div key={arch.id} className={styles.compareCell}>{arch.posEncoding}<small>{arch.maxSeqLen.toLocaleString("en-US")} positions</small></div>)}
              <div className={styles.compareRowLabel}>Local convolution</div>
              {selected.map((arch) => <div key={arch.id} className={styles.compareCell}>{arch.useLocalConv ? `kernel ${arch.kernelSize}` : "none"}<small>{arch.tieEmbeddings ? "tied embeddings" : "untied head"}</small></div>)}
              <div className={styles.compareRowLabel}>KV cache @ 4K</div>
              {selected.map((arch) => <div key={arch.id} className={styles.compareCell}>{formatMB(arch.memory.kvCacheMB(4096))}<small>2 × L × KV × d_h × 4096 × 2 B</small></div>)}
              <div className={styles.compareRowLabel}>Training memory</div>
              {selected.map((arch) => <div key={arch.id} className={styles.compareCell}>{formatMB(arch.memory.trainingMB)}<small>batch 1 × 2048, bf16</small></div>)}
              <div className={styles.compareRowLabel}>Parameter split</div>
              {selected.map((arch) => <div key={arch.id} className={styles.compareCell}><ParamBar breakdown={arch.breakdown} compact /></div>)}
              <div className={styles.compareRowLabel}>Layer stack</div>
              {selected.map((arch) => <div key={arch.id} className={`${styles.compareCell} ${styles.compareStack}`}><MiniStack arch={arch} maxLayers={9} /></div>)}
              <div className={styles.compareRowLabel}>Head topology</div>
              {selected.map((arch) => <div key={arch.id} className={`${styles.compareCell} ${styles.compareTopology}`}>{arch.attentionMode === "none" ? <span className={styles.compareMuted}>No attention heads</span> : <HeadTopology nQ={arch.nQ} nKv={arch.nKv} compact />}</div>)}
            </div>
          </div>

          <div className={styles.compareLower}>
            <section className={styles.labPanel}>
              <div className={styles.panelHeader}><div><div className={styles.kicker}>reading the table</div><h3 className={styles.panelTitle}>What actually differs</h3></div><Info size={15} className={styles.panelIcon} /></div>
              <div className={styles.analysisList}>{analysis.map((line) => <p key={line}>{line}</p>)}</div>
              <p className={styles.labNote}>Parameter count is not quality. Cache scales with KV heads and context; training memory also includes optimizer state and activations. Neither row is a measured peak.</p>
            </section>
            <section className={styles.labPanel}>
              <div className={styles.panelHeader}><div><div className={styles.kicker}>schoolbook, not spec</div><h3 className={styles.panelTitle}>MHA, GQA, MQA</h3></div></div>
              <div className={styles.patternGrid}>
                <div className={styles.patternCard}><span className={styles.patternGlyph}><HeadTopology nQ={8} nKv={8} compact /></span><strong>MHA</strong><small>8 independent KV heads</small></div>
                <div className={styles.patternCard}><span className={styles.patternGlyph}><HeadTopology nQ={8} nKv={2} compact /></span><strong>GQA</strong><small>4 queries share each KV</small></div>
                <div className={styles.patternCard}><span className={styles.patternGlyph}><HeadTopology nQ={8} nKv={1} compact /></span><strong>MQA</strong><small>one KV head for all queries</small></div>
              </div>
              <p className={styles.labNote}>These three patterns are labeled diagrams, not your architectures. The table above uses each saved config’s actual Q:KV ratio.</p>
            </section>
          </div>
          <button type="button" className={styles.ghostButton} onClick={() => onOpenArchitecture(selected[0].id)}>Inspect {selected[0].name} in Overview <ArrowRight size={13} /></button>
        </>
      )}
    </div>
  );
}

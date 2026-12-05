import { ArrowRight, Boxes, Clock3, Compass, FlaskConical, Layers3, Route, Sparkles } from "lucide-react";
import styles from "../academy.module.css";
import { WALKTHROUGH_STAGES } from "../content";
import { formatMB, formatParamCount, type NormalizedArchitecture } from "../architecture";
import { ArchitectureFingerprint, Badge, ModeBadge, SectionHeader } from "./shared";

export type AcademyTab = "home" | "explore" | "walkthrough" | "attention" | "playground" | "compare";

interface HomeViewProps {
  templates: NormalizedArchitecture[];
  custom: NormalizedArchitecture[];
  recent: NormalizedArchitecture[];
  loading: boolean;
  onNavigate: (tab: AcademyTab) => void;
  onSelect: (id: string) => void;
}

function familyCounts(architectures: NormalizedArchitecture[]) {
  const counts = new Map<string, number>();
  architectures.forEach((arch) => counts.set(arch.family, (counts.get(arch.family) || 0) + 1));
  return Array.from(counts.entries()).sort((a, b) => b[1] - a[1]);
}

const familyTone: Record<string, string> = {
  decoder_only: "violet", encoder_only: "cyan", hybrid: "pink", mlp: "amber", cnn: "green", encoder_decoder: "blue", unknown: "neutral",
};

function HeroPreview({ arch }: { arch: NormalizedArchitecture }) {
  return (
    <div className={styles.heroPreview}>
      <div className={styles.previewHeader}>
        <span className={styles.liveStatus}><span className={styles.statusDot} />live registry spec</span>
        <Badge tone={familyTone[arch.family] || "neutral"}>built-in</Badge>
      </div>
      <div className={styles.previewTitle}>{arch.name}</div>
      <div className={styles.previewSub}>{arch.architectureLabel} · {arch.nLayers} layers · d_model {arch.dModel}</div>
      <div className={styles.heroDiagram}>
        <div className={styles.heroTokens}>
          <span className={styles.diagramLabel}>tokens</span>
          {["Transformers", "learn", "from", "context"].map((token, index) => (
            <span key={token} className={styles.heroToken} style={{ animationDelay: `${index * 0.4}s` }}>{token}</span>
          ))}
        </div>
        <div className={styles.heroFlowColumn}>
          <div className={styles.flowRail} />
          <div className={styles.flowParticle} style={{ animationDelay: "0s" }} />
          <div className={styles.flowParticle} style={{ animationDelay: "0.9s" }} />
          <div className={styles.flowNode}>
            <span className={styles.diagramLabel}>embedding</span>
            <strong>E[{arch.vocabSize.toLocaleString("en-US")}, {arch.dModel}]</strong>
          </div>
          <div className={styles.flowNodeCore}>
            <span className={styles.diagramLabel}>residual stack</span>
            <div className={styles.coreLayers}>
              {Array.from({ length: Math.min(arch.nLayers, 5) }, (_, index) => <span key={index} className={styles.coreLayer} style={{ opacity: 0.4 + index * 0.12 }} />)}
            </div>
            <strong>× {arch.nLayers} blocks</strong>
            <span className={styles.coreMeta}>{arch.attentionMode.toUpperCase()} {arch.nQ}:{arch.nKv} · {arch.activation.toUpperCase()}</span>
          </div>
          <div className={styles.flowNode}>
            <span className={styles.diagramLabel}>LM head</span>
            <strong>[{arch.vocabSize.toLocaleString("en-US")}] logits</strong>
          </div>
        </div>
        <div className={styles.heroLogits}>
          <span className={styles.diagramLabel}>next token</span>
          <div className={styles.logitGrid} aria-hidden="true">
            {Array.from({ length: 28 }, (_, index) => <span key={index} className={index === 11 ? styles.logitTarget : styles.logitCell} />)}
          </div>
          <span className={styles.diagramCaption}>shape only · no weights loaded</span>
        </div>
      </div>
      <div className={styles.previewFooter}>
        <span><strong>{formatParamCount(arch.knownParams)}</strong> parameters</span>
        <span><strong>{formatMB(arch.memory.weightsMB)}</strong> bf16 weights</span>
        <span><strong>{arch.memory.kvCacheMB(4096).toFixed(0)} MB</strong> KV @ 4K</span>
      </div>
    </div>
  );
}

export function HomeView({ templates, custom, recent, loading, onNavigate, onSelect }: HomeViewProps) {
  const all = [...templates, ...custom];
  const feature = custom[0] || templates.find((arch) => arch.id === "general_causal_48m") || templates[0];
  const counts = familyCounts(all);
  const total = all.length;
  return (
    <div className={styles.home}>
      <section className={styles.hero}>
        <div className={styles.heroCopy}>
          <div className={styles.heroEyebrow}><span className={styles.heroMark}>✦</span> NeuralFoundry Academy <span className={styles.heroEdition}>field guide 01</span></div>
          <h1 className={styles.heroTitle}>See the model<br />you actually build.</h1>
          <p className={styles.heroText}>
            Transformers stop being a diagram on a slide. Start from a real NeuralFoundry architecture, open its blocks, follow one token through attention, then draft a variant without touching the saved model.
          </p>
          <div className={styles.heroActions}>
            <button type="button" className={styles.primaryButton} onClick={() => onNavigate("walkthrough")}>Follow a token <ArrowRight size={15} /></button>
            <button type="button" className={styles.secondaryButton} onClick={() => onNavigate("explore")}><Compass size={15} /> Explore architectures</button>
          </div>
          <div className={styles.heroMeta}>
            <div><strong>{loading ? "—" : total}</strong><span>registry specs</span></div>
            <div><strong>{templates.length}</strong><span>built-in</span></div>
            <div><strong>{custom.length}</strong><span>yours</span></div>
            <div><strong>0</strong><span>weight tensors loaded</span></div>
          </div>
        </div>
        {feature ? <HeroPreview arch={feature} /> : (
          <div className={styles.heroPreviewFallback}><Layers3 size={24} /><p>Waiting for the architecture registry…</p></div>
        )}
      </section>

      <div className={styles.heroFoot}>
        <div className={styles.libraryBar} aria-hidden="true">
          {counts.map(([family, count]) => <span key={family} className={`${styles.librarySeg} ${styles[`family_${family}`]}`} style={{ width: `${(count / Math.max(1, total)) * 100}%` }} />)}
        </div>
        <div className={styles.libraryLegend}>
          {counts.map(([family, count]) => <span key={family}><span className={`${styles.legendSwatch} ${styles[`family_${family}`]}`} />{family.replace("_", " ")} <strong>{count}</strong></span>)}
        </div>
        <span className={styles.heroFootNote}>Every diagram is derived from a saved registry config.</span>
      </div>

      <section className={styles.homeSection}>
        <SectionHeader kicker="ways in" title="Three ways to get your hands dirty" description="Start with a guided pass, inspect the real stack, or change the dimensions and watch the math respond." />
        <div className={styles.paths}>
          <button type="button" className={`${styles.pathCard} ${styles.pathViolet}`} onClick={() => onNavigate("explore")}>
            <div className={styles.pathIcon}><Boxes size={20} /></div>
            <div className={styles.pathVerb}>Inspect</div>
            <h3 className={styles.pathTitle}>Architecture Explorer</h3>
            <p className={styles.pathText}>Open any registry model, component by component, and see the exact tensor shapes behind it.</p>
            <span className={styles.pathLink}>{total || "—"} specs ready <ArrowRight size={13} /></span>
          </button>
          <button type="button" className={`${styles.pathCard} ${styles.pathCyan}`} onClick={() => onNavigate("walkthrough")}>
            <div className={styles.pathIcon}><Route size={20} /></div>
            <div className={styles.pathVerb}>Follow</div>
            <h3 className={styles.pathTitle}>Token Walkthrough</h3>
            <p className={styles.pathText}>Move from text and token IDs through Q/K/V, attention weights, residuals and logits.</p>
            <span className={styles.pathLink}>{WALKTHROUGH_STAGES.length} stages <ArrowRight size={13} /></span>
          </button>
          <button type="button" className={`${styles.pathCard} ${styles.pathAmber}`} onClick={() => onNavigate("playground")}>
            <div className={styles.pathIcon}><FlaskConical size={20} /></div>
            <div className={styles.pathVerb}>Draft</div>
            <h3 className={styles.pathTitle}>Architecture Lab</h3>
            <p className={styles.pathText}>Change width, depth and heads. Recalculate parameters and cache size before saving a new copy.</p>
            <span className={styles.pathLink}>draft safely <ArrowRight size={13} /></span>
          </button>
        </div>
      </section>

      <div className={styles.homeGrid}>
        <section className={styles.panel}>
          <div className={styles.panelHeader}>
            <div><div className={styles.kicker}>continue</div><h3 className={styles.panelTitle}>Recently explored</h3></div>
            <Clock3 size={16} className={styles.panelIcon} />
          </div>
          {recent.length > 0 ? (
            <div className={styles.recentList}>
              {recent.map((arch) => (
                <button type="button" key={arch.id} className={styles.recentItem} onClick={() => onSelect(arch.id)}>
                  <span className={styles.recentGlyph} style={{ background: `var(--ac-${familyTone[arch.family] || "violet"})` }} />
                  <span className={styles.recentMain}><strong>{arch.name}</strong><span>{arch.familyLabel} · {arch.nLayers} layers</span></span>
                  <span className={styles.recentMeta}><span>{formatParamCount(arch.knownParams)}</span><ArrowRight size={13} /></span>
                </button>
              ))}
            </div>
          ) : (
            <div className={styles.recentEmpty}>
              <Sparkles size={18} />
              <p>Your trail is empty. Open an architecture and it will appear here.</p>
              <button type="button" className={styles.ghostButton} onClick={() => onNavigate("explore")}>Choose one <ArrowRight size={13} /></button>
            </div>
          )}
        </section>
        <aside className={styles.panel}>
          <div className={styles.panelHeader}>
            <div><div className={styles.kicker}>registry</div><h3 className={styles.panelTitle}>What is on disk</h3></div>
            <Layers3 size={16} className={styles.panelIcon} />
          </div>
          <div className={styles.registrySummary}>
            <div className={styles.registryRow}><span className={styles.registryKey}>Built-in library</span><span className={styles.registryValue}>{templates.length}</span></div>
            <div className={styles.registryRow}><span className={styles.registryKey}>Your architectures</span><span className={styles.registryValue}>{custom.length}</span></div>
            <div className={styles.registryRow}><span className={styles.registryKey}>Smallest</span><span className={styles.registryValue}>{all.length ? formatParamCount(Math.min(...all.map((a) => a.knownParams))) : "—"}</span></div>
            <div className={styles.registryRow}><span className={styles.registryKey}>Largest</span><span className={styles.registryValue}>{all.length ? formatParamCount(Math.max(...all.map((a) => a.knownParams))) : "—"}</span></div>
          </div>
          <div className={styles.sideNote}>Academy reads configs, not checkpoints. Exploration never triggers a forward pass or a CUDA allocation.</div>
          <button type="button" className={`${styles.secondaryButton} ${styles.fullButton}`} onClick={() => onNavigate("explore")}>Open the library <ArrowRight size={14} /></button>
        </aside>
      </div>

      <section className={styles.homeSection}>
        <SectionHeader kicker="library" title="Built from what you already saved" description="No sample models and no placeholder cards: these are the architecture specs on this machine." aside={<button type="button" className={styles.ghostButton} onClick={() => onNavigate("explore")}>Browse all <ArrowRight size={13} /></button>} />
        <div className={styles.libraryGrid}>
          {all.slice(0, 6).map((arch) => (
            <button type="button" key={arch.id} className={styles.libraryCard} onClick={() => onSelect(arch.id)}>
              <div className={styles.libraryCardTop}><Badge tone={familyTone[arch.family] || "neutral"}>{arch.isCustom ? "yours" : "built-in"}</Badge><ModeBadge arch={arch} /></div>
              <ArchitectureFingerprint arch={arch} size={190} />
              <div className={styles.libraryCardName}>{arch.name}</div>
              <div className={styles.libraryCardMeta}>{arch.nLayers} layers · {formatParamCount(arch.knownParams)} params</div>
            </button>
          ))}
        </div>
      </section>
    </div>
  );
}

import { useEffect, useMemo, useState } from "react";
import { ArrowRight, Check, FlaskConical, GitCompare, Info, Layers3, Search, SlidersHorizontal, TriangleAlert } from "lucide-react";
import styles from "../academy.module.css";
import {
  formatExact,
  formatMB,
  formatParamCount,
  type NormalizedArchitecture,
} from "../architecture";
import { buildArchitectureGraph } from "../architectureGraph";
import { ArchitectureGraphView } from "./ArchitectureGraphView";
import { ArchitectureFingerprint, Badge, Formula, ModeBadge, ParamBar, Stat } from "./shared";

interface ExplorerProps {
  templates: NormalizedArchitecture[];
  custom: NormalizedArchitecture[];
  selectedId: string | null;
  onSelect: (id: string) => void;
  compareIds: string[];
  onToggleCompare: (id: string) => void;
  onOpenPlayground: (arch: NormalizedArchitecture) => void;
}

type LibraryFilter = "all" | "built-in" | "yours";
const familyTone: Record<string, string> = { decoder_only: "violet", encoder_only: "cyan", hybrid: "pink", mlp: "amber", cnn: "green", encoder_decoder: "blue", unknown: "neutral" };

export function ArchitectureExplorer({ templates, custom, selectedId, onSelect, compareIds, onToggleCompare, onOpenPlayground }: ExplorerProps) {
  const [query, setQuery] = useState("");
  const [filter, setFilter] = useState<LibraryFilter>("all");
  const [expanded, setExpanded] = useState(false);
  const [activeLayer, setActiveLayer] = useState(0);
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>("blocks");
  const all = useMemo(() => [...templates, ...custom], [templates, custom]);
  const selected = all.find((arch) => arch.id === selectedId) || all[0];

  useEffect(() => {
    setExpanded(false);
    setActiveLayer(0);
    setSelectedNodeId("blocks");
  }, [selected?.id]);

  const filtered = all.filter((arch) => {
    if (filter === "built-in" && arch.isCustom) return false;
    if (filter === "yours" && !arch.isCustom) return false;
    const haystack = `${arch.name} ${arch.id} ${arch.familyLabel} ${arch.architectureLabel}`.toLowerCase();
    return haystack.includes(query.trim().toLowerCase());
  });

  const graph = useMemo(() => selected ? buildArchitectureGraph(selected, { expanded, activeLayer }) : null, [selected, expanded, activeLayer]);

  if (!selected || !graph) {
    return <div className={styles.empty}><Layers3 size={22} /><h3>No architectures on disk</h3><p>Create one in Network Studio, then return here to inspect it.</p></div>;
  }

  const selectedNode = graph.nodes.find((node) => node.id === selectedNodeId) || null;
  const layer = selected.layers[Math.min(activeLayer, selected.layers.length - 1)];
  const inCompare = compareIds.includes(selected.id);
  const breakdownTotal = Math.max(1, selected.breakdown.total);

  return (
    <div className={styles.explorer}>
      <aside className={styles.explorerSidebar}>
        <div className={styles.listHeader}>
          <div>
            <div className={styles.kicker}>registry</div>
            <h2 className={styles.listTitle}>Architectures</h2>
          </div>
          <span className={styles.listCount}>{filtered.length}/{all.length}</span>
        </div>
        <label className={styles.searchBox}>
          <Search size={14} aria-hidden="true" />
          <input className={styles.searchInput} type="search" value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Search name, family, id" aria-label="Search architectures" />
        </label>
        <div className={styles.filterRow}>
          {(["all", "built-in", "yours"] as LibraryFilter[]).map((value) => (
            <button key={value} type="button" className={filter === value ? styles.filterChipActive : styles.filterChip} aria-pressed={filter === value} onClick={() => setFilter(value)}>{value === "all" ? "All" : value === "built-in" ? "Built-in" : "Yours"}</button>
          ))}
        </div>
        <div className={styles.archList} role="list">
          {filtered.map((arch) => (
            <button key={arch.id} type="button" role="listitem" className={arch.id === selected.id ? styles.archListItemActive : styles.archListItem} aria-current={arch.id === selected.id} onClick={() => onSelect(arch.id)}>
              <div className={styles.archListTop}>
                <span className={styles.archListName}>{arch.name}</span>
                {arch.isCustom && <Badge tone="green">yours</Badge>}
              </div>
              <div className={styles.archListMeta}><span>{arch.nLayers} layers</span><span>{formatParamCount(arch.knownParams)}</span><ModeBadge arch={arch} /></div>
              <div className={styles.archListFingerprint}><ArchitectureFingerprint arch={arch} size={180} /></div>
            </button>
          ))}
          {filtered.length === 0 && <div className={styles.listEmpty}>No architecture matches this search.</div>}
        </div>
      </aside>

      <main className={styles.explorerMain}>
        <header className={styles.detailHeader}>
          <div className={styles.detailTitleRow}>
            <div>
              <div className={styles.detailBadges}>
                <Badge tone={familyTone[selected.family] || "neutral"} dot>{selected.familyLabel}</Badge>
                <ModeBadge arch={selected} />
                <Badge tone="neutral">{selected.implementationLabel}</Badge>
                {selected.isCustom && <Badge tone="green">your registry</Badge>}
              </div>
              <h2 className={styles.detailTitle}>{selected.name}</h2>
              <p className={styles.detailDescription}>{selected.description}</p>
            </div>
            <div className={styles.detailActions}>
              <button type="button" className={inCompare ? styles.secondaryButton : styles.ghostButton} onClick={() => onToggleCompare(selected.id)} aria-pressed={inCompare}>
                {inCompare ? <Check size={14} /> : <GitCompare size={14} />}{inCompare ? "In compare" : "Compare"}
              </button>
              <button type="button" className={styles.secondaryButton} onClick={() => onOpenPlayground(selected)}><FlaskConical size={14} /> Open in Lab</button>
            </div>
          </div>
        </header>

        <div className={styles.statsGrid}>
          <Stat label="Trainable parameters" value={formatParamCount(selected.knownParams)} detail={formatExact(selected.knownParams)} tone="violet" />
          <Stat label="Depth × width" value={`${selected.nLayers} × ${selected.dModel}`} detail={`head dim ${selected.dH}`} tone="cyan" />
          <Stat label="Attention" value={selected.attentionMode === "none" ? "—" : `${selected.nQ}Q / ${selected.nKv}KV`} detail={selected.attentionMode === "none" ? "no attention blocks" : `${selected.attentionMode.toUpperCase()} · ${selected.groupSize} queries per KV`} tone="amber" />
          <Stat label="KV cache @ 4K" value={`${selected.memory.kvCacheMB(4096).toFixed(0)} MB`} detail={`${formatMB(selected.memory.weightsMB)} bf16 weights`} tone="pink" />
        </div>

        {selected.warnings.length > 0 && (
          <div className={styles.warningBox}>
            <div className={styles.warningTitle}><TriangleAlert size={14} /> Read before trusting this diagram</div>
            <ul>{selected.warnings.map((warning) => <li key={warning}>{warning}</li>)}</ul>
          </div>
        )}
        {selected.unsupported.length > 0 && (
          <div className={styles.unsupportedBox}>
            <div className={styles.warningTitle}><Info size={14} /> Unsupported contributions</div>
            <ul>{selected.unsupported.map((item) => <li key={item}>{item}</li>)}</ul>
          </div>
        )}

        <div className={styles.explorerWorkspace}>
          <ArchitectureGraphView
            arch={selected}
            expanded={expanded}
            onExpandedChange={(value) => { setExpanded(value); setSelectedNodeId(value ? `layer-${activeLayer}-norm1` : "blocks"); }}
            activeLayer={activeLayer}
            onLayerChange={(value) => { setActiveLayer(value); if (expanded) setSelectedNodeId(`layer-${value}-norm1`); }}
            selectedId={selectedNodeId}
            onSelect={setSelectedNodeId}
          />

          <aside className={styles.inspector}>
            {selectedNode ? (
              <>
                <div className={styles.inspectorEyebrow}><span className={`${styles.inspectorKind} ${styles[`kind_${selectedNode.kind}`]}`} />{selectedNode.groupId ? `layer ${activeLayer + 1}` : "component"}</div>
                <h3 className={styles.inspectorTitle}>{selectedNode.label}</h3>
                <div className={styles.inspectorParams}>{formatExact(selectedNode.params)} <span>parameters</span></div>
                <div className={styles.inspectorShape}>{selectedNode.shape}</div>
                <p className={styles.inspectorDescription}>{selectedNode.description}</p>
                {selectedNode.formula && <Formula>{selectedNode.formula}</Formula>}
                {selectedNode.parts && selectedNode.parts.length > 0 && (
                  <div className={styles.partsList}>
                    {selectedNode.parts.map((part) => (
                      <div key={part.label} className={styles.partRow}><span className={styles.partName}>{part.label}{part.formula && <small>{part.formula}</small>}</span><span className={styles.partValue}>{formatExact(part.params)}</span></div>
                    ))}
                  </div>
                )}
                {selectedNode.id === "blocks" && (
                  <div className={styles.inspectorLayers}>
                    <div className={styles.inspectorSubhead}>Layer ledger</div>
                    {selected.layers.slice(0, 8).map((item) => (
                      <div key={item.index} className={styles.partRow}><span className={styles.partName}>Layer {item.index + 1}{item.customModule ? ` · ${item.customModule}` : ` · ${item.activation}`}</span><span className={styles.partValue}>{item.paramsExact ? formatParamCount(item.params) : "partial"}</span></div>
                    ))}
                    {selected.layers.length > 8 && <div className={styles.inspectorMore}>+ {selected.layers.length - 8} more layers</div>}
                  </div>
                )}
                <div className={styles.inspectorHint}><SlidersHorizontal size={12} /> {expanded ? "Use the layer rail to inspect another block." : "Open the block to inspect its interior."}</div>
              </>
            ) : (
              <div className={styles.inspectorEmpty}>
                <Info size={20} />
                <h3>Select a component</h3>
                <p>Click any node to see its tensor shape, parameter count and why it exists.</p>
              </div>
            )}
          </aside>
        </div>

        <section className={styles.compositionPanel}>
          <div className={styles.compositionHeader}>
            <div><div className={styles.kicker}>parameter anatomy</div><h3 className={styles.panelTitle}>Where the weights live</h3></div>
            <span className={styles.compositionTotal}>{formatExact(selected.knownParams)} total</span>
          </div>
          <ParamBar breakdown={selected.breakdown} />
          {selected.mismatchPct !== null && selected.mismatchPct > 0.5 && <div className={styles.compositionWarning}>Computed breakdown differs from the registry total by {selected.mismatchPct.toFixed(1)}%.</div>}
          <div className={styles.compositionGrid}>
            <div><span>Embedding</span><strong>{formatParamCount(selected.breakdown.embedding)}</strong><small>{((selected.breakdown.embedding / breakdownTotal) * 100).toFixed(0)}%</small></div>
            <div><span>Attention + conv</span><strong>{formatParamCount(selected.breakdown.attention + selected.breakdown.conv)}</strong><small>{(((selected.breakdown.attention + selected.breakdown.conv) / breakdownTotal) * 100).toFixed(0)}%</small></div>
            <div><span>Feed-forward</span><strong>{formatParamCount(selected.breakdown.ffn)}</strong><small>{((selected.breakdown.ffn / breakdownTotal) * 100).toFixed(0)}%</small></div>
            <div><span>Norm + head</span><strong>{formatParamCount(selected.breakdown.norm + selected.breakdown.head)}</strong><small>{(((selected.breakdown.norm + selected.breakdown.head) / breakdownTotal) * 100).toFixed(0)}%</small></div>
          </div>
        </section>

        {selectedNode?.id === "blocks" && layer && (
          <div className={styles.layerNote}>
            <Layers3 size={14} />
            <span>Layer {activeLayer + 1} is {layer.preNorm ? "pre-norm" : "post-norm"} with {layer.nQ} query heads, {layer.nKv} KV heads, and {layer.dFf.toLocaleString("en-US")} FFN features. <button type="button" className={styles.inlineLink} onClick={() => { setExpanded(true); setSelectedNodeId(`layer-${activeLayer}-norm1`); }}>Open interior <ArrowRight size={12} /></button></span>
          </div>
        )}
      </main>
    </div>
  );
}

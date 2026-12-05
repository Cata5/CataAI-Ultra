import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ChevronDown, ChevronLeft, ChevronRight, ChevronUp, Maximize2, Minimize2, Minus, Plus, RotateCcw } from "lucide-react";
import styles from "../academy.module.css";
import { buildArchitectureGraph } from "../architectureGraph";
import { formatParamCount, type NormalizedArchitecture } from "../architecture";

interface ArchitectureGraphViewProps {
  arch: NormalizedArchitecture;
  expanded: boolean;
  onExpandedChange: (expanded: boolean) => void;
  activeLayer: number;
  onLayerChange: (layer: number) => void;
  selectedId: string | null;
  onSelect: (id: string) => void;
}

function truncate(value: string, max: number): string {
  return value.length > max ? `${value.slice(0, max - 1)}…` : value;
}

export function ArchitectureGraphView({ arch, expanded, onExpandedChange, activeLayer, onLayerChange, selectedId, onSelect }: ArchitectureGraphViewProps) {
  const graph = useMemo(() => buildArchitectureGraph(arch, { expanded, activeLayer }), [arch, expanded, activeLayer]);
  const viewportRef = useRef<HTMLDivElement>(null);
  const [scale, setScale] = useState(1);
  const [offset, setOffset] = useState({ x: 0, y: 0 });
  const [dragging, setDragging] = useState(false);
  const dragRef = useRef<{ x: number; y: number; ox: number; oy: number; moved: boolean } | null>(null);

  const fit = useCallback(() => {
    const viewport = viewportRef.current;
    if (!viewport) return;
    const width = viewport.clientWidth;
    const height = viewport.clientHeight;
    const nextScale = Math.max(0.58, Math.min(1, (width - 34) / graph.width, (height - 34) / graph.height));
    setScale(nextScale);
    setOffset({ x: Math.max(16, (width - graph.width * nextScale) / 2), y: 16 });
  }, [graph.height, graph.width]);

  useEffect(() => { fit(); }, [fit, expanded, activeLayer, arch.id]);

  useEffect(() => {
    const viewport = viewportRef.current;
    if (!viewport) return;
    const observer = new ResizeObserver(() => fit());
    observer.observe(viewport);
    return () => observer.disconnect();
  }, [fit]);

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
        const next = Math.min(1.65, Math.max(0.4, current * (event.deltaY > 0 ? 0.92 : 1.08)));
        setOffset((offsetCurrent) => ({
          x: px - ((px - offsetCurrent.x) / current) * next,
          y: py - ((py - offsetCurrent.y) / current) * next,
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
    const next = Math.min(1.65, Math.max(0.4, scale * factor));
    setOffset((current) => ({ x: px - ((px - current.x) / scale) * next, y: py - ((py - current.y) / scale) * next }));
    setScale(next);
  };

  const onPointerDown = (event: React.PointerEvent<HTMLDivElement>) => {
    if ((event.target as Element).closest("[data-graph-node]")) return;
    event.currentTarget.setPointerCapture(event.pointerId);
    dragRef.current = { x: event.clientX, y: event.clientY, ox: offset.x, oy: offset.y, moved: false };
    setDragging(true);
  };
  const onPointerMove = (event: React.PointerEvent<HTMLDivElement>) => {
    if (!dragRef.current) return;
    const dx = event.clientX - dragRef.current.x;
    const dy = event.clientY - dragRef.current.y;
    if (Math.abs(dx) + Math.abs(dy) > 3) dragRef.current.moved = true;
    setOffset({ x: dragRef.current.ox + dx, y: dragRef.current.oy + dy });
  };
  const onPointerUp = () => {
    dragRef.current = null;
    setDragging(false);
  };

  const nodes = graph.nodes;
  const nodeById = new Map(nodes.map((node) => [node.id, node]));
  return (
    <div className={styles.graphShell}>
      <div className={styles.graphToolbar}>
        <div className={styles.graphToolbarTitle}>
          <span className={styles.kicker}>dataflow</span>
          <strong>{expanded ? "Block interior" : "Architecture"}</strong>
          <span className={styles.graphCount}>{nodes.length} components</span>
        </div>
        <div className={styles.toolbarGroup}>
          <button type="button" className={styles.iconButton} onClick={() => zoomBy(0.86)} aria-label="Zoom out"><Minus size={14} /></button>
          <button type="button" className={styles.iconButton} onClick={() => zoomBy(1.16)} aria-label="Zoom in"><Plus size={14} /></button>
          <button type="button" className={styles.iconButton} onClick={fit} aria-label="Fit diagram"><RotateCcw size={14} /></button>
          <button type="button" className={styles.secondaryButton} onClick={() => onExpandedChange(!expanded)}>
            {expanded ? <Minimize2 size={14} /> : <Maximize2 size={14} />}
            {expanded ? "Collapse block" : "Open block"}
          </button>
        </div>
      </div>
      <div
        ref={viewportRef}
        className={`${styles.graphViewport} ${dragging ? styles.graphDragging : ""}`}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
        onPointerCancel={onPointerUp}
      >
        <svg
          className={styles.graphSvg}
          width={graph.width}
          height={graph.height}
          viewBox={`0 0 ${graph.width} ${graph.height}`}
          style={{ transform: `translate(${offset.x}px, ${offset.y}px) scale(${scale})`, transformOrigin: "0 0" }}
          role="group"
          aria-label={`${arch.name} architecture dataflow. ${expanded ? `Layer ${activeLayer + 1} expanded.` : "Collapsed stack."}`}
        >
          <defs>
            <marker id="academy-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
              <path d="M 0 0 L 10 5 L 0 10 z" className={styles.arrowHead} />
            </marker>
            <linearGradient id="academy-edge" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="var(--ac-violet)" stopOpacity="0.3" />
              <stop offset="100%" stopColor="var(--ac-cyan)" stopOpacity="0.65" />
            </linearGradient>
          </defs>
          {graph.groups.map((group) => (
            <g key={group.id}>
              <rect x={112} y={group.y} width={436} height={group.height} rx={15} className={styles.groupRect} />
              <text x={128} y={group.y + 21} className={styles.groupTitle}>{group.title}</text>
              <text x={128} y={group.y + 36} className={styles.groupDetail}>{truncate(group.detail, 60)}</text>
              <text x={532} y={group.y + 21} className={styles.groupParams} textAnchor="end">{group.paramsExact ? formatParamCount(group.params) : "params incomplete"}</text>
            </g>
          ))}
          {graph.edges.map((edge) => {
            const from = nodeById.get(edge.from);
            const to = nodeById.get(edge.to);
            if (!from || !to) return null;
            const x1 = from.x + from.width / 2;
            const y1 = from.y + from.height;
            const x2 = to.x + to.width / 2;
            const y2 = to.y;
            const mid = y1 + (y2 - y1) / 2;
            const path = `M ${x1} ${y1} C ${x1} ${mid}, ${x2} ${mid}, ${x2} ${y2}`;
            return (
              <g key={edge.id}>
                <path d={path} className={styles.edge} markerEnd="url(#academy-arrow)" />
                <circle r={2.2} className={styles.flowDot}><animateMotion dur="3.2s" repeatCount="indefinite" path={path} /></circle>
              </g>
            );
          })}
          {nodes.map((node) => (
            <g
              key={node.id}
              data-graph-node
              transform={`translate(${node.x}, ${node.y})`}
              className={`${styles.node} ${styles[`node_${node.kind}`]} ${selectedId === node.id ? styles.nodeSelected : ""}`}
              role="button"
              tabIndex={0}
              aria-label={`${node.label}, ${formatParamCount(node.params)} parameters. ${node.description}`}
              onClick={() => onSelect(node.id)}
              onKeyDown={(event) => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); onSelect(node.id); } }}
            >
              <rect width={node.width} height={node.height} rx={10} className={styles.nodeRect} />
              <rect width={4} height={node.height} rx={2} className={styles.nodeStripe} />
              <text x={16} y={node.height > 60 ? 24 : 22} className={styles.nodeLabel}>{truncate(node.label, 44)}</text>
              <text x={16} y={node.height > 60 ? 44 : 39} className={styles.nodeSub}>{truncate(node.subLabel, 52)}</text>
              {node.paramsExact === false && <text x={node.width - 12} y={node.height - 10} textAnchor="end" className={styles.nodeWarn}>partial</text>}
              <title>{`${node.label}\n${node.shape}\n${node.description}`}</title>
            </g>
          ))}
        </svg>
        <div className={styles.graphHint}>drag to pan · ctrl + scroll to zoom</div>
      </div>
      <div className={styles.layerNav}>
        <div className={styles.layerNavLabel}>
          <span>Layer</span>
          <strong>{Math.min(activeLayer + 1, arch.nLayers)}</strong>
          <span>of {arch.nLayers}</span>
          {arch.layers[activeLayer]?.customModule && <span className={styles.layerCustom}>custom module</span>}
        </div>
        <div className={styles.layerControls}>
          <button type="button" className={styles.iconButton} onClick={() => onLayerChange(Math.max(0, activeLayer - 1))} disabled={activeLayer <= 0} aria-label="Previous layer"><ChevronLeft size={15} /></button>
          <input className={styles.layerSlider} type="range" min={0} max={Math.max(0, arch.nLayers - 1)} value={Math.min(activeLayer, arch.nLayers - 1)} onChange={(event) => onLayerChange(Number(event.target.value))} aria-label="Inspect layer" />
          <button type="button" className={styles.iconButton} onClick={() => onLayerChange(Math.min(arch.nLayers - 1, activeLayer + 1))} disabled={activeLayer >= arch.nLayers - 1} aria-label="Next layer"><ChevronRight size={15} /></button>
        </div>
        <button type="button" className={styles.ghostButton} onClick={() => onExpandedChange(!expanded)}>
          {expanded ? <ChevronUp size={13} /> : <ChevronDown size={13} />}{expanded ? "Hide interior" : "Show interior"}
        </button>
      </div>
    </div>
  );
}

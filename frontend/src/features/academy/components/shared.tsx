import { useEffect, useRef, useState, type ReactNode } from "react";
import { Info } from "lucide-react";
import styles from "../academy.module.css";
import {
  formatParamCount,
  type NormalizedArchitecture,
  type ParamBreakdown,
} from "../architecture";

export function Badge({ children, tone = "neutral", dot = false }: { children: ReactNode; tone?: string; dot?: boolean }) {
  return <span className={`${styles.badge} ${styles[`badge_${tone}`] || ""}`}>{dot && <span className={styles.badgeDot} aria-hidden="true" />}{children}</span>;
}

export function ModeBadge({ arch }: { arch: NormalizedArchitecture }) {
  if (arch.attentionMode === "none") return <Badge tone="neutral">no attention</Badge>;
  const label = arch.attentionMode === "mha" ? "MHA" : arch.attentionMode === "gqa" ? "GQA" : "MQA";
  return <Badge tone={arch.attentionMode === "gqa" ? "cyan" : arch.attentionMode === "mqa" ? "amber" : "violet"}>{label} {arch.nQ}:{arch.nKv}</Badge>;
}

export function SectionHeader({ kicker, title, description, aside }: { kicker: string; title: string; description?: string; aside?: ReactNode }) {
  return (
    <div className={styles.sectionHeader}>
      <div>
        <div className={styles.kicker}>{kicker}</div>
        <h2 className={styles.sectionTitle}>{title}</h2>
        {description && <p className={styles.sectionDescription}>{description}</p>}
      </div>
      {aside && <div className={styles.sectionAside}>{aside}</div>}
    </div>
  );
}

export function Stat({ label, value, detail, tone = "violet" }: { label: string; value: ReactNode; detail?: ReactNode; tone?: string }) {
  return (
    <div className={styles.stat}>
      <div className={`${styles.statRule} ${styles[`rule_${tone}`] || ""}`} />
      <div className={styles.statLabel}>{label}</div>
      <div className={styles.statValue}>{value}</div>
      {detail && <div className={styles.statDetail}>{detail}</div>}
    </div>
  );
}

export function GlossaryTip({ label, children }: { label: string; children: ReactNode }) {
  return (
    <span className={styles.glossary}>
      <button type="button" className={styles.glossaryButton} aria-label={`What is ${label}?`}>
        <Info size={13} aria-hidden="true" />
        <span className={styles.glossaryText}>{label}</span>
      </button>
      <span role="tooltip" className={styles.tooltip}>{children}</span>
    </span>
  );
}

export function Formula({ children }: { children: ReactNode }) {
  return <code className={styles.formula}>{children}</code>;
}

export function AnimatedNumber({ value, format, className }: { value: number; format: (value: number) => string; className?: string }) {
  const [display, setDisplay] = useState(value);
  const previous = useRef(value);
  useEffect(() => {
    const from = previous.current;
    previous.current = value;
    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (reduce || !Number.isFinite(from) || !Number.isFinite(value)) {
      setDisplay(value);
      return;
    }
    let frame = 0;
    const start = performance.now();
    const tick = (now: number) => {
      const progress = Math.min(1, (now - start) / 420);
      const eased = 1 - Math.pow(1 - progress, 3);
      setDisplay(from + (value - from) * eased);
      if (progress < 1) frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [value]);
  return <span className={className}>{format(display)}</span>;
}

const breakdownOrder: { key: keyof Omit<ParamBreakdown, "total">; label: string; tone: string }[] = [
  { key: "embedding", label: "Embedding", tone: "violet" },
  { key: "position", label: "Position", tone: "blue" },
  { key: "attention", label: "Attention", tone: "cyan" },
  { key: "conv", label: "Convolutions", tone: "pink" },
  { key: "ffn", label: "Feed-forward", tone: "amber" },
  { key: "norm", label: "Normalization", tone: "green" },
  { key: "head", label: "Output head", tone: "coral" },
];

export function ParamBar({ breakdown, compact = false }: { breakdown: ParamBreakdown; compact?: boolean }) {
  const total = breakdown.total || 1;
  const parts = breakdownOrder.filter((part) => breakdown[part.key] > 0);
  return (
    <div className={compact ? styles.paramBarCompact : styles.paramBarWrap}>
      <div className={styles.paramBar} role="img" aria-label={parts.map((part) => `${part.label}: ${formatParamCount(breakdown[part.key])}`).join(", ")}>
        {parts.map((part) => (
          <span key={part.key} className={`${styles.paramSegment} ${styles[`segment_${part.tone}`]}`} style={{ width: `${(breakdown[part.key] / total) * 100}%` }} title={`${part.label}: ${formatParamCount(breakdown[part.key])}`} />
        ))}
      </div>
      {!compact && (
        <div className={styles.paramLegend}>
          {parts.map((part) => (
            <span key={part.key} className={styles.legendItem}><span className={`${styles.legendSwatch} ${styles[`segment_${part.tone}`]}`} />{part.label} <strong>{formatParamCount(breakdown[part.key])}</strong></span>
          ))}
        </div>
      )}
    </div>
  );
}

export function ArchitectureFingerprint({ arch, size = 220 }: { arch: NormalizedArchitecture; size?: number }) {
  const layers = arch.layers.slice(0, 16);
  const max = Math.max(...layers.map((layer) => layer.params), 1);
  const width = size;
  const height = Math.max(54, Math.min(92, size * 0.34));
  const gap = 4;
  const barWidth = Math.max(4, (width - gap * (layers.length - 1) - 16) / Math.max(1, layers.length));
  const hasAttention = arch.attentionMode !== "none";
  return (
    <svg className={styles.fingerprint} width={width} height={height} viewBox={`0 0 ${width} ${height}`} aria-hidden="true">
      <defs>
        <linearGradient id={`fp-${arch.id.replace(/[^a-z0-9]/gi, "")}`} x1="0" y1="1" x2="0" y2="0">
          <stop offset="0%" stopColor={hasAttention ? "var(--ac-cyan)" : "var(--ac-amber)"} stopOpacity="0.35" />
          <stop offset="100%" stopColor={hasAttention ? "var(--ac-violet)" : "var(--ac-amber)"} stopOpacity="0.95" />
        </linearGradient>
      </defs>
      {layers.map((layer, index) => {
        const barHeight = 8 + (layer.params / max) * (height - 20);
        return <rect key={layer.index} x={8 + index * (barWidth + gap)} y={height - barHeight - 4} width={barWidth} height={barHeight} rx={2} fill={`url(#fp-${arch.id.replace(/[^a-z0-9]/gi, "")})`} opacity={0.35 + 0.65 * (index + 1) / layers.length} />;
      })}
      <line x1="8" y1={height - 2} x2={width - 8} y2={height - 2} stroke="var(--ac-line)" strokeWidth="1" />
    </svg>
  );
}

export function HeadTopology({ nQ, nKv, compact = false }: { nQ: number; nKv: number; compact?: boolean }) {
  const q = Math.min(nQ, compact ? 8 : 12);
  const kv = Math.min(nKv, q);
  const group = q / kv;
  const width = compact ? 190 : 280;
  const rowHeight = compact ? 18 : 24;
  const height = q * rowHeight + 16;
  const qx = 18;
  const kx = width - 44;
  return (
    <svg className={styles.topology} width="100%" height={height} viewBox={`0 0 ${width} ${height}`} role="img" aria-label={`${nQ} query heads connected to ${nKv} KV heads`}>
      <text x={qx - 6} y={9} className={styles.svgLabel} textAnchor="start">Q</text>
      <text x={kx + 30} y={9} className={styles.svgLabel} textAnchor="end">KV</text>
      {Array.from({ length: q }, (_, index) => {
        const kvIndex = Math.min(kv - 1, Math.floor(index / group));
        const y = 18 + index * rowHeight;
        return (
          <g key={index}>
            <line x1={qx + 8} y1={y} x2={kx} y2={18 + kvIndex * (q / kv) * rowHeight + ((q / kv) * rowHeight) / 2 - rowHeight / 2} stroke="var(--ac-cyan)" strokeWidth="1" opacity="0.25" />
            <circle cx={qx + 4} cy={y} r={compact ? 3 : 4} className={styles.queryDot} />
          </g>
        );
      })}
      {Array.from({ length: kv }, (_, index) => {
        const groupHeight = (q / kv) * rowHeight;
        const y = 18 + index * groupHeight;
        return <g key={index}><rect x={kx + 8} y={y - rowHeight / 2} width={compact ? 18 : 24} height={groupHeight - 3} rx={3} className={styles.kvBlock} /><text x={kx + (compact ? 17 : 20)} y={y + groupHeight / 2 - 5} className={styles.kvText}>{index}</text></g>;
      })}
    </svg>
  );
}

export function MiniStack({ arch, maxLayers = 12 }: { arch: NormalizedArchitecture; maxLayers?: number }) {
  const shown = arch.layers.slice(0, maxLayers);
  return (
    <div className={styles.miniStack} aria-label={`${arch.nLayers} layer stack`}>
      {shown.map((layer) => (
        <div key={layer.index} className={styles.miniLayer}>
          <span className={styles.miniLayerNumber}>{layer.index + 1}</span>
          <span className={styles.miniLayerTrack}>
            {layer.customModule ? <span className={`${styles.miniBlock} ${styles.miniCustom}`} style={{ width: "100%" }}>custom</span> : (
              <>
                {arch.attentionMode !== "none" && <span className={`${styles.miniBlock} ${styles.miniAttn}`} style={{ flex: 1 }} />}
                <span className={`${styles.miniBlock} ${styles.miniFfn}`} style={{ flex: arch.family === "cnn" ? 1 : 1.7 }} />
                {layer.useLocalConv && <span className={`${styles.miniBlock} ${styles.miniConv}`} style={{ flex: 0.45 }} />}
              </>
            )}
          </span>
        </div>
      ))}
      {arch.nLayers > maxLayers && <div className={styles.miniMore}>+ {arch.nLayers - maxLayers} more layers</div>}
    </div>
  );
}

export function EmptyState({ icon, title, children, action }: { icon?: ReactNode; title: string; children?: ReactNode; action?: ReactNode }) {
  return (
    <div className={styles.empty}>
      {icon && <div className={styles.emptyIcon}>{icon}</div>}
      <h3>{title}</h3>
      {children && <p>{children}</p>}
      {action && <div className={styles.emptyAction}>{action}</div>}
    </div>
  );
}

export function Segmented<T extends string>({ value, options, onChange, label }: { value: T; options: { value: T; label: string }[]; onChange: (value: T) => void; label: string }) {
  return (
    <div className={styles.segmented} role="group" aria-label={label}>
      {options.map((option) => (
        <button key={option.value} type="button" className={value === option.value ? styles.segmentActive : styles.segment} aria-pressed={value === option.value} onClick={() => onChange(option.value)}>{option.label}</button>
      ))}
    </div>
  );
}

export function Spinner({ label = "Loading" }: { label?: string }) {
  return <span className={styles.spinner} role="status" aria-label={label} />;
}

"use client";

import React, { useMemo } from "react";
import Link from "next/link";
import { Activity, AlertTriangle, CircleHelp, Gauge, RefreshCw } from "lucide-react";
import type { PlaybookAnalysis, PlaybookCatalog, PlaybookRecommendation, PlaybookSeriesPoint } from "@/types/api";
import { EmptyState } from "@/components/ui/EmptyState";
import { InlineAlert } from "@/components/ui/InlineAlert";
import { LoadingState } from "@/components/ui/LoadingState";
import { RecommendationCard } from "./RecommendationCard";
import { isActiveRunStatus } from "./playbookApply";

function fmt(value: number | null | undefined, digits = 4): string {
  if (value === null || value === undefined || !Number.isFinite(Number(value))) return "—";
  const number = Number(value);
  if (Math.abs(number) >= 1000) return number.toLocaleString(undefined, { maximumFractionDigits: 0 });
  return number.toFixed(digits);
}

function pathFor(points: PlaybookSeriesPoint[], key: "train_loss" | "val_loss", width: number, height: number, min: number, max: number): string {
  const usable = points.filter((point) => typeof point[key] === "number");
  if (usable.length < 2) return "";
  const stepMin = points[0]?.step ?? 0;
  const stepMax = points[points.length - 1]?.step ?? 1;
  const span = Math.max(1, stepMax - stepMin);
  const valueSpan = Math.max(1e-9, max - min);
  return usable
    .map((point, index) => {
      const x = ((point.step - stepMin) / span) * width;
      const y = height - ((Number(point[key]) - min) / valueSpan) * height;
      return (index === 0 ? "M" : "L") + x.toFixed(1) + " " + y.toFixed(1);
    })
    .join(" ");
}

function LossChart({ series }: { series: PlaybookSeriesPoint[] }) {
  const values = series.flatMap((point) => [point.train_loss, point.val_loss]).filter((value): value is number => typeof value === "number");
  if (values.length < 2) return null;
  const min = Math.min(...values);
  const max = Math.max(...values);
  const width = 640;
  const height = 130;
  const train = pathFor(series, "train_loss", width, height, min, max);
  const val = pathFor(series, "val_loss", width, height, min, max);
  return (
    <div className="panel p-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Activity className="h-3.5 w-3.5 text-[#A3A3A3]" />
          <h3 className="text-[11px] font-medium text-[#F2F2F2]">Loss</h3>
        </div>
        <div className="flex items-center gap-3 font-mono text-[8px] uppercase tracking-wider text-[#737373]">
          <span className="flex items-center gap-1"><span className="h-0.5 w-4 bg-[#D4D4D4]" /> train</span>
          <span className="flex items-center gap-1"><span className="h-0.5 w-4 bg-[#737373]" /> validation</span>
        </div>
      </div>
      <svg viewBox={"0 0 " + width + " " + height} className="mt-2 h-36 w-full" role="img" aria-label="Training and validation loss by step">
        {[0.25, 0.5, 0.75].map((ratio) => (
          <line key={ratio} x1="0" x2={width} y1={height * ratio} y2={height * ratio} stroke="#2c2c2c" strokeWidth="1" />
        ))}
        {train && <path d={train} fill="none" stroke="#D4D4D4" strokeWidth="1.5" vectorEffect="non-scaling-stroke" />}
        {val && <path d={val} fill="none" stroke="#737373" strokeWidth="1.5" strokeDasharray="4 3" vectorEffect="non-scaling-stroke" />}
      </svg>
      <div className="mt-1 flex justify-between font-mono text-[8px] text-[#5f5f5f]">
        <span>step {series[0]?.step ?? 0}</span>
        <span>{min.toFixed(4)} – {max.toFixed(4)}</span>
        <span>step {series[series.length - 1]?.step ?? 0}</span>
      </div>
    </div>
  );
}

interface DuringTrainingProps {
  analysis: PlaybookAnalysis | null;
  catalog: PlaybookCatalog | null;
  loading: boolean;
  error: string | null;
  onRefresh: () => void;
  runName?: string | null;
  runStatus?: string | null;
  hasRun: boolean;
  onOpenArticle: (id: string) => void;
  onApply: (card: PlaybookRecommendation) => void;
  applyBlockedReason: string | null;
}

export function DuringTraining({
  analysis,
  catalog,
  loading,
  error,
  onRefresh,
  runName,
  runStatus,
  hasRun,
  onOpenArticle,
  onApply,
  applyBlockedReason,
}: DuringTrainingProps) {
  const knowledge = useMemo(
    () => Object.fromEntries((catalog?.knowledge || []).map((article) => [article.id, article])),
    [catalog]
  );

  if (!hasRun) {
    return (
      <EmptyState
        icon={<Activity className="h-5 w-5" />}
        title="No run selected"
        description="Choose a saved run above, start a run in Training, or open a run from Experiments. Live diagnostics read the values the worker actually recorded."
        action={<Link href="/training" className="btn btn-primary btn-sm">Open Training</Link>}
      />
    );
  }
  if (!analysis && loading) return <LoadingState message="Reading recorded metrics…" hint="The engine uses stored step metrics and never estimates missing values." />;
  if (!analysis && error) {
    return <InlineAlert tone="error" title="Could not analyze this run" message={error} action={<button type="button" className="btn btn-secondary btn-sm" onClick={onRefresh}>Retry</button>} />;
  }
  if (!analysis) return null;

  const metrics = analysis.metrics;
  const active = isActiveRunStatus(runStatus);
  const live = analysis.scope === "live" && active;
  const liveCards = analysis.recommendations.filter((card) => card.scope === "live");
  const configCards = analysis.recommendations.filter((card) => card.scope === "preflight");

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div>
          <p className="font-mono text-[9px] uppercase tracking-[0.22em] text-[#737373]">During training</p>
          <div className="mt-1 flex flex-wrap items-center gap-2">
            <h2 className="text-lg font-semibold tracking-tight text-[#F2F2F2]">{runName || analysis.context.run_name || "Selected run"}</h2>
            <span className={"rounded border px-1.5 py-0.5 font-mono text-[8px] uppercase tracking-wider " + (live ? "border-[rgba(74,222,128,0.3)] bg-[rgba(74,222,128,0.07)] text-[#4ade80]" : "border-[#404040] bg-[#262626] text-[#A3A3A3]")}>
              {live ? "live" : "recorded"}
            </span>
            {runStatus && <span className="font-mono text-[9px] text-[#737373]">{runStatus}</span>}
          </div>
          <p className="mt-1 max-w-2xl text-[11px] leading-relaxed text-[#A3A3A3]">
            {metrics && metrics.points > 0
              ? analysis.headline
              : "No step metrics have been recorded for this run, so there are no live convergence signals to judge."}
          </p>
        </div>
        <button type="button" className="btn btn-secondary btn-sm" onClick={onRefresh} disabled={loading}>
          <RefreshCw className={"h-3.5 w-3.5 " + (loading ? "animate-spin" : "")} /> Refresh
        </button>
      </div>

      {error && <InlineAlert tone="error" title="Analysis refresh failed" message={error} />}
      {!metrics || metrics.points === 0 ? (
        <InlineAlert tone="info" title="No step metrics recorded" message="The run exists but has not logged a metric row yet. Diagnostics will stay empty instead of inventing values." />
      ) : (
        <>
          <div className="grid grid-cols-2 gap-2 lg:grid-cols-4">
            <div className="panel p-3">
              <p className="font-mono text-[8px] uppercase tracking-wider text-[#737373]">Step</p>
              <p className="mt-1 text-lg font-semibold text-[#F2F2F2]">{metrics.last_step?.toLocaleString() ?? "—"}</p>
              <p className="mt-0.5 text-[8px] text-[#737373]">{metrics.points.toLocaleString()} rows</p>
            </div>
            <div className="panel p-3">
              <p className="font-mono text-[8px] uppercase tracking-wider text-[#737373]">Train loss</p>
              <p className="mt-1 text-lg font-semibold text-[#F2F2F2]">{fmt(metrics.last_train_loss)}</p>
              <p className="mt-0.5 text-[8px] text-[#737373]">best {fmt(metrics.best_train_loss)}</p>
            </div>
            <div className="panel p-3">
              <p className="font-mono text-[8px] uppercase tracking-wider text-[#737373]">Validation loss</p>
              <p className="mt-1 text-lg font-semibold text-[#F2F2F2]">{fmt(metrics.last_val_loss)}</p>
              <p className="mt-0.5 text-[8px] text-[#737373]">{metrics.last_val_step ? "step " + metrics.last_val_step.toLocaleString() : "not reported"}</p>
            </div>
            <div className="panel p-3">
              <p className="font-mono text-[8px] uppercase tracking-wider text-[#737373]">Gradient norm</p>
              <p className="mt-1 text-lg font-semibold text-[#F2F2F2]">{fmt(metrics.max_grad_norm, 3)}</p>
              <p className="mt-0.5 text-[8px] text-[#737373]">max observed</p>
            </div>
          </div>

          <div className="grid grid-cols-3 gap-2">
            <div className="panel px-3 py-2">
              <p className="font-mono text-[8px] uppercase tracking-wider text-[#737373]">VRAM peak</p>
              <p className="mt-0.5 text-[11px] text-[#D4D4D4]">{metrics.peak_vram_gb == null ? "not reported" : fmt(metrics.peak_vram_gb, 2) + " GB"}</p>
            </div>
            <div className="panel px-3 py-2">
              <p className="font-mono text-[8px] uppercase tracking-wider text-[#737373]">Throughput</p>
              <p className="mt-0.5 text-[11px] text-[#D4D4D4]">{metrics.tok_per_sec == null ? "not reported" : Math.round(metrics.tok_per_sec).toLocaleString() + " tok/s"}</p>
            </div>
            <div className="panel px-3 py-2">
              <p className="font-mono text-[8px] uppercase tracking-wider text-[#737373]">Progress</p>
              <p className="mt-0.5 text-[11px] text-[#D4D4D4]">
                {metrics.current_epoch != null
                  ? "epoch " + fmt(metrics.current_epoch, 2) + (metrics.target_epochs ? " / " + fmt(metrics.target_epochs, 0) : "")
                  : metrics.last_step != null
                    ? "step " + metrics.last_step.toLocaleString()
                    : "not reported"}
              </p>
            </div>
          </div>

          <LossChart series={analysis.series} />
        </>
      )}

      {metrics && metrics.points > 0 && (liveCards.length === 0 ? (
        <div className="panel flex items-start gap-2 p-3">
          <Gauge className="mt-0.5 h-4 w-4 text-[#4ade80]" />
          <div>
            <p className="text-[11px] text-[#D4D4D4]">No live rule fired on the recorded metrics.</p>
            <p className="mt-0.5 text-[9px] leading-relaxed text-[#737373]">This is not a guarantee of convergence. Keep watching validation loss and the generalization gap.</p>
          </div>
        </div>
      ) : (
        <div className="space-y-2">
          <div className="flex items-center gap-2">
            {liveCards.some((card) => card.severity === "critical") ? <AlertTriangle className="h-3.5 w-3.5 text-[#f87171]" /> : <CircleHelp className="h-3.5 w-3.5 text-[#A3A3A3]" />}
            <h3 className="text-[11px] font-medium text-[#F2F2F2]">Live findings</h3>
            <span className="font-mono text-[9px] text-[#737373]">{liveCards.length}</span>
          </div>
          {liveCards.map((card) => (
            <RecommendationCard key={card.id} card={card} knowledge={knowledge} onOpenArticle={onOpenArticle} onApply={onApply} applyBlockedReason={applyBlockedReason} />
          ))}
        </div>
      ))}

      {configCards.length > 0 && (
        <details className="panel p-3">
          <summary className="cursor-pointer text-[10px] font-medium text-[#A3A3A3]">
            Configuration findings from the saved run ({configCards.length})
          </summary>
          <p className="mt-1 text-[9px] leading-relaxed text-[#737373]">
            These come from the stored run configuration, not from live metrics. They remain useful after a run stops.
          </p>
          <div className="mt-2 space-y-2">
            {configCards.map((card) => (
              <RecommendationCard key={card.id} card={card} knowledge={knowledge} onOpenArticle={onOpenArticle} onApply={onApply} applyBlockedReason={applyBlockedReason} />
            ))}
          </div>
        </details>
      )}

      {analysis.limitations.length > 0 && (
        <details className="panel p-3">
          <summary className="cursor-pointer text-[10px] font-medium text-[#A3A3A3]">Evidence limitations ({analysis.limitations.length})</summary>
          <ul className="mt-2 space-y-1">
            {analysis.limitations.map((item) => (
              <li key={item} className="text-[9px] leading-relaxed text-[#737373]">— {item}</li>
            ))}
          </ul>
        </details>
      )}
    </div>
  );
}

"use client";

import { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import { api } from "@/services/api";
import type { PipelineItem } from "@/types/api";
import {
  clearFifoQueue,
  fetchFifoQueue,
  removeStageFromFifoQueue,
} from "./fifoQueue";
import {
  ArrowRight,
  CheckCircle2,
  GitBranch,
  Play,
  Square,
  Trash2,
  X,
} from "lucide-react";

interface PipelinePanelProps {
  /** Compact variant used inside Overview; full variant used in Training. */
  showOverviewLink?: boolean;
  onQueueStarted?: () => void;
  refreshTrigger?: number;
}

export function PipelinePanel({
  showOverviewLink = false,
  onQueueStarted,
  refreshTrigger = 0,
}: PipelinePanelProps) {
  const [queue, setQueue] = useState<PipelineItem | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const refresh = useCallback(async () => {
    try {
      const next = await fetchFifoQueue();
      setQueue(next);
      setError(null);
    } catch (e: any) {
      setError(e?.message || "Could not load training queue");
    }
  }, []);

  useEffect(() => {
    refresh();
    const timer = window.setInterval(refresh, 3000);
    return () => window.clearInterval(timer);
  }, [refresh, refreshTrigger]);

  const handleStart = async () => {
    if (!queue || busy) return;
    setBusy(true);
    setError(null);
    try {
      const res = await api.startPipeline(queue.id);
      if (res && res.success === false) {
        setError(res.error || "Could not start queue");
      } else {
        onQueueStarted?.();
      }
      await refresh();
    } catch (e: any) {
      setError(e?.message || "Could not start queue");
    } finally {
      setBusy(false);
    }
  };

  const handleStop = async () => {
    if (!queue || busy) return;
    setBusy(true);
    setError(null);
    try {
      await api.stopPipeline(queue.id);
      await refresh();
    } catch (e: any) {
      setError(e?.message || "Could not stop queue");
    } finally {
      setBusy(false);
    }
  };

  const handleRemoveStage = async (idx: number) => {
    if (!queue || queue.status === "RUNNING" || busy) return;
    setBusy(true);
    setError(null);
    try {
      const updated = await removeStageFromFifoQueue(queue, idx);
      setQueue(updated);
    } catch (e: any) {
      setError(e?.message || "Could not remove stage");
    } finally {
      setBusy(false);
    }
  };

  const handleClear = async () => {
    if (!queue || queue.status === "RUNNING" || busy) return;
    setBusy(true);
    setError(null);
    try {
      await clearFifoQueue(queue);
      setQueue(null);
    } catch (e: any) {
      setError(e?.message || "Could not clear queue");
    } finally {
      setBusy(false);
    }
  };

  if (!queue || queue.phases.length === 0) {
    return (
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-dashed border-[#333333] bg-[#161616] px-3 py-2.5">
        <div className="flex items-center gap-2 text-xs text-[#A3A3A3]">
          <GitBranch className="w-3.5 h-3.5 text-[#737373]" />
          <span>
            FIFO queue is empty. Configure any stage in{" "}
            <span className="text-[#E5E5E5] font-medium">Training</span> and click{" "}
            <span className="text-[#E5E5E5] font-medium">Add to Queue</span>.
          </span>
        </div>
        {!showOverviewLink ? (
          <Link
            href="/training"
            className="text-[11px] font-mono text-[#D4D4D4] hover:text-white underline underline-offset-2"
          >
            Configure stage →
          </Link>
        ) : null}
      </div>
    );
  }

  const activeIdx = queue.current_phase_index ?? queue.current_phase_idx ?? 0;
  const isRunning = queue.status === "RUNNING";
  const isCompleted = queue.status === "COMPLETED";

  return (
    <div className="rounded-lg border border-[#333333] bg-[#1A1A1A] p-3 space-y-2.5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <GitBranch className="w-3.5 h-3.5 text-[#A3A3A3]" />
          <span className="text-xs font-semibold text-[#F2F2F2]">
            Training Queue (FIFO)
          </span>
          <span className="rounded border border-[#333333] bg-[#121212] px-1.5 py-0.5 text-[10px] font-mono uppercase text-[#D4D4D4]">
            {queue.status}
          </span>
          <span className="text-[11px] font-mono text-[#737373]">
            {queue.phases.length} {queue.phases.length === 1 ? "stage" : "stages"} · runs in order #1 → #{queue.phases.length}
          </span>
        </div>

        <div className="flex items-center gap-1.5">
          {showOverviewLink ? (
            <Link
              href="/"
              className="inline-flex items-center gap-1 rounded border border-[#333333] bg-[#141414] px-2.5 py-1 text-[11px] text-[#D4D4D4] hover:border-[#525252] hover:text-white"
            >
              Overview <ArrowRight className="w-3 h-3" />
            </Link>
          ) : null}

          {isRunning ? (
            <button
              type="button"
              onClick={handleStop}
              disabled={busy}
              className="inline-flex items-center gap-1 rounded border border-red-500/40 bg-red-950/30 px-2.5 py-1 text-[11px] text-red-200 hover:bg-red-950/50 disabled:opacity-50"
            >
              <Square className="w-3 h-3" /> Stop Queue
            </button>
          ) : !isCompleted ? (
            <button
              type="button"
              onClick={handleStart}
              disabled={busy}
              className="inline-flex items-center gap-1 rounded border border-[#525252] bg-[#E5E5E5] px-2.5 py-1 text-[11px] font-medium text-[#111111] hover:bg-white disabled:opacity-50"
            >
              <Play className="w-3 h-3 fill-current" />{" "}
              {activeIdx > 0 ? "Resume Queue" : "Start Queue"}
            </button>
          ) : null}

          {!isRunning ? (
            <button
              type="button"
              onClick={handleClear}
              disabled={busy}
              title="Clear queue"
              className="inline-flex items-center gap-1 rounded border border-[#333333] bg-[#141414] px-2 py-1 text-[11px] text-[#A3A3A3] hover:text-red-300 disabled:opacity-40"
            >
              <Trash2 className="w-3 h-3" /> Clear
            </button>
          ) : null}
        </div>
      </div>

      {error ? (
        <div className="rounded border border-red-500/40 bg-red-950/30 px-2.5 py-1.5 text-[11px] text-red-200">
          {error}
        </div>
      ) : null}

      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-2">
        {queue.phases.map((stage, idx) => {
          const done = isCompleted || idx < activeIdx;
          const active = !isCompleted && idx === activeIdx;
          const payload = stage.run_payload || {};
          const archLabel = stage.network_name || stage.network_id || "Causal LM";
          const dsLabel = stage.dataset_name || stage.dataset_source;
          const lrLabel = payload.peak_lr ?? stage.learning_rate;
          const precLabel = payload.precision || "auto";

          return (
            <div
              key={idx}
              className={`rounded-md border px-2.5 py-2 flex flex-col justify-between gap-1.5 ${
                done
                  ? "border-emerald-500/30 bg-emerald-950/15"
                  : active
                    ? "border-[#737373] bg-[#242424]"
                    : "border-[#2D2D2D] bg-[#141414]"
              }`}
            >
              <div className="flex items-start justify-between gap-2">
                <div className="flex items-center gap-1.5 min-w-0">
                  <span className="inline-flex items-center justify-center rounded bg-[#101010] border border-[#333333] px-1.5 py-0.5 text-[10px] font-mono text-[#D4D4D4]">
                    #{idx + 1}
                  </span>
                  {done ? (
                    <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
                  ) : null}
                  <span className="text-xs font-medium text-[#F2F2F2] truncate">
                    {stage.name}
                  </span>
                </div>
                {!isRunning && !done ? (
                  <button
                    type="button"
                    onClick={() => handleRemoveStage(idx)}
                    aria-label={`Remove stage ${idx + 1}`}
                    className="text-[#737373] hover:text-red-300 p-0.5"
                  >
                    <X className="w-3 h-3" />
                  </button>
                ) : null}
              </div>

              <div className="flex flex-wrap gap-x-2.5 gap-y-0.5 text-[10px] font-mono text-[#A3A3A3]">
                <span>{archLabel}</span>
                <span>·</span>
                <span className="truncate max-w-[140px]">{dsLabel}</span>
                <span>·</span>
                <span>{stage.target_steps} steps</span>
                <span>·</span>
                <span>LR {lrLabel}</span>
                <span>·</span>
                <span>{precLabel}</span>
              </div>
            </div>
          );
        })}
      </div>

      {queue.state?.last_checkpoint ? (
        <div className="text-[10px] font-mono text-[#737373] truncate">
          Checkpoint handoff: {queue.state.last_checkpoint}
        </div>
      ) : null}
    </div>
  );
}

"use client";

import React, { useState, useEffect, useMemo, useRef } from "react";
import { useRouter } from "next/navigation";
import { api } from "@/services/api";
import { RunItem, CheckpointItem, MetricPoint } from "@/types/api";
import { DataTable, Column } from "@/components/ui/DataTable";
import { ChartPanel } from "@/components/ui/ChartPanel";
import { StatusIndicator } from "@/components/ui/StatusIndicator";
import { ConfirmDialog } from "@/components/ui/ConfirmDialog";
import { Button } from "@/components/ui/Button";
import { formatCompactNumber, formatNumber, formatDateTime } from "@/lib/utils";
import {
  History,
  Bookmark,
  Trash2,
  LineChart,
  RefreshCw,
  ExternalLink,
  Layers,
  Play,
  TrendingDown,
  HardDrive,
  Activity,
  CheckCircle2,
  Clock,
  Sparkles,
  BarChart2,
  Terminal,
  Save,
  NotebookPen,
} from "lucide-react";
import { cn } from "@/lib/utils";
import { LogsView } from "@/features/logs/LogsView";

export type RunManagementTab = "experiments" | "checkpoints" | "analytics" | "logs" | "all";

export interface RunsViewProps {
  initialTab?: RunManagementTab | string;
}

const checkpointKey = (checkpoint: CheckpointItem): string =>
  checkpoint.id || checkpoint.filename;

export const RunsView: React.FC<RunsViewProps> = ({ initialTab = "experiments" }) => {
  const router = useRouter();
  const [activeTab, setActiveTab] = useState<RunManagementTab>(() => {
    if (initialTab === "checkpoints" || initialTab === "analytics" || initialTab === "logs" || initialTab === "all") {
      return initialTab;
    }
    return "experiments";
  });

  const [runs, setRuns] = useState<RunItem[]>([]);
  const [checkpoints, setCheckpoints] = useState<CheckpointItem[]>([]);
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null);
  const [runMetrics, setRunMetrics] = useState<MetricPoint[]>([]);
  const [isRefreshing, setIsRefreshing] = useState(false);

  // Delete checkpoint state
  const [deleteTargets, setDeleteTargets] = useState<string[]>([]);
  const [selectedCheckpointIds, setSelectedCheckpointIds] = useState<Set<string>>(new Set());
  const [isDeletingCheckpoints, setIsDeletingCheckpoints] = useState(false);
  // Save checkpoint as model package state
  const [saveModelTarget, setSaveModelTarget] = useState<CheckpointItem | null>(null);
  const [saveModelName, setSaveModelName] = useState("");
  const [isSavingModel, setIsSavingModel] = useState(false);

  // Multi-run comparison
  const [showRunCompare, setShowRunCompare] = useState(false);
  const [compareRunIds, setCompareRunIds] = useState<string[]>([]);
  const [compareRunMetrics, setCompareRunMetrics] = useState<Record<string, MetricPoint[]>>({});
  const [isComparingRuns, setIsComparingRuns] = useState(false);
  const [compareError, setCompareError] = useState<string | null>(null);
  const compareResultsRef = useRef<HTMLDivElement>(null);

  const selectTab = (tab: RunManagementTab) => {
    setActiveTab(tab);
    const routes: Record<RunManagementTab, string> = {
      experiments: "/runs",
      checkpoints: "/checkpoints",
      analytics: "/analytics",
      logs: "/logs",
      all: "/runs?tab=all",
    };
    router.replace(routes[tab], { scroll: false });
  };

  // Preserve the combined view when the URL is opened directly.
  useEffect(() => {
    const tab = new URLSearchParams(window.location.search).get("tab");
    if (tab === "all") setActiveTab("all");
  }, []);

  // Sync tab if prop changes (e.g. navigation across sidebar routes)
  useEffect(() => {
    if (initialTab && (initialTab === "checkpoints" || initialTab === "analytics" || initialTab === "logs" || initialTab === "all" || initialTab === "experiments")) {
      setActiveTab(initialTab as RunManagementTab);
    }
  }, [initialTab]);

  const fetchHistory = async () => {
    setIsRefreshing(true);
    try {
      const [r, c] = await Promise.all([api.listRuns(100), api.listCheckpoints()]);
      setRuns(r);
      setCheckpoints(c);
      setSelectedCheckpointIds((prev) => {
        const available = new Set(c.map(checkpointKey));
        const next = new Set(Array.from(prev).filter((id) => available.has(id)));
        return next.size === prev.size ? prev : next;
      });
      if (r.length > 0 && !selectedRunId) {
        setSelectedRunId(r[0].id);
      }
    } catch (e: any) {
      console.error(e);
    } finally {
      setIsRefreshing(false);
    }
  };

  useEffect(() => {
    fetchHistory();
  }, []);

  // Fetch metrics for selected historical run
  useEffect(() => {
    if (!selectedRunId) return;
    api
      .getRunMetrics(selectedRunId, 0, 3000)
      .then((m) => {
        setRunMetrics(m);
      })
      .catch(console.error);
  }, [selectedRunId]);

  const toggleCheckpointSelection = (id: string) => {
    setSelectedCheckpointIds((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  };

  const toggleAllCheckpoints = () => {
    setSelectedCheckpointIds((prev) =>
      prev.size === checkpoints.length
        ? new Set()
        : new Set(checkpoints.map(checkpointKey))
    );
  };

  const handleDeleteCheckpoint = async () => {
    if (deleteTargets.length === 0) return;
    setIsDeletingCheckpoints(true);
    try {
      const { deleted, failed } = await api.deleteCheckpoints(deleteTargets);
      const deletedSet = new Set(deleted);
      if (deleted.length > 0) {
        setCheckpoints((prev) =>
          prev.filter((checkpoint) => !deletedSet.has(checkpointKey(checkpoint)))
        );
        setSelectedCheckpointIds((prev) => {
          const next = new Set(prev);
          deleted.forEach((id) => next.delete(id));
          return next;
        });
      }
      setDeleteTargets([]);
      if (failed.length > 0) {
        alert(
          `Deleted ${deleted.length} checkpoint(s). ${failed.length} could not be deleted:\n` +
            failed.map((failure) => `${failure.id}: ${failure.error}`).join("\n")
        );
      }
    } catch (e: any) {
      alert(`Delete error: ${e.message}`);
    } finally {
      setIsDeletingCheckpoints(false);
    }
  };

  const handleSaveCheckpointModel = async () => {
    if (!saveModelTarget) return;
    const name = saveModelName.trim();
    if (!name) return;
    setIsSavingModel(true);
    try {
      await api.saveCheckpointModel(saveModelTarget.path || saveModelTarget.filename, name);
      setSaveModelTarget(null);
      alert(`Saved model '${name}'. It is listed under Models.`);
    } catch (e) {
      alert(`Save model error: ${e instanceof Error ? e.message : String(e)}`);
    } finally {
      setIsSavingModel(false);
    }
  };

  const handleCompareRuns = async () => {
    if (compareRunIds.length === 0) return;
    setIsComparingRuns(true);
    setCompareError(null);
    try {
      const entries = await Promise.all(
        compareRunIds.map(async (id) => {
          const metrics = await api.getRunMetrics(id, 0, 3000);
          return [id, metrics] as const;
        })
      );
      setCompareRunMetrics(Object.fromEntries(entries));
      window.requestAnimationFrame(() => {
        compareResultsRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
      });
    } catch (e: any) {
      setCompareError(e?.message || "Run comparison failed.");
    } finally {
      setIsComparingRuns(false);
    }
  };

  const compareSteps = useMemo(() => {
    const steps = new Set<number>();
    Object.values(compareRunMetrics).forEach((points) => points.forEach((point) => steps.add(point.step)));
    return Array.from(steps).sort((a, b) => a - b);
  }, [compareRunMetrics]);

  const compareSeries = useMemo(() => {
    const palette = ["#F2F2F2", "#4ade80", "#60a5fa", "#facc15", "#f472b6", "#a78bfa"];
    return compareRunIds.map((id, index) => {
      const points = compareRunMetrics[id] || [];
      const byStep = new Map(points.map((point) => [point.step, point.train_loss ?? point.loss]));
      return {
        label: runs.find((run) => run.id === id)?.name || id,
        data: compareSteps.map((step) => byStep.get(step) ?? null),
        borderColor: palette[index % palette.length],
        backgroundColor: "transparent",
        spanGaps: true,
      };
    });
  }, [compareRunIds, compareRunMetrics, compareSteps, runs]);

  // Metrics summary calculations
  const totalTokensProcessed = useMemo(() => {
    return runs.reduce((acc, r) => acc + (r.total_tokens || 0), 0);
  }, [runs]);

  const bestOverallValLoss = useMemo(() => {
    const valid = checkpoints
      .map((c) => c.val_loss)
      .filter((v): v is number => typeof v === "number" && !isNaN(v) && v > 0);
    return valid.length > 0 ? Math.min(...valid) : null;
  }, [checkpoints]);

  const totalDiskUsageMb = useMemo(() => {
    return checkpoints.reduce((acc, c) => acc + (c.size_mb || 0), 0);
  }, [checkpoints]);

  const selectedRun = useMemo(() => {
    return runs.find((r) => r.id === selectedRunId) || runs[0] || null;
  }, [runs, selectedRunId]);

  // Columns definition
  const runColumns: Column<RunItem>[] = [
    {
      header: "RUN ID",
      accessorKey: "id",
      sortable: true,
      cell: (item) => (
        <button
          onClick={() => {
            setSelectedRunId(item.id);
            if (activeTab === "experiments") {
              setActiveTab("analytics");
            }
          }}
          className={cn(
            "text-left font-medium transition-colors flex items-center gap-1.5 group",
            selectedRunId === item.id ? "text-[#F2F2F2] font-semibold" : "text-[#A3A3A3] hover:text-[#F2F2F2]"
          )}
          title="Click to view analytics"
        >
          <History className="w-3.5 h-3.5 text-[#737373] group-hover:text-[#F2F2F2]" />
          <span className="truncate max-w-[160px] font-mono underline decoration-dotted decoration-[#525252]">
            {item.id}
          </span>
        </button>
      ),
    },
    {
      header: "NAME / TASK",
      accessorKey: "name",
      cell: (item) => (
        <div className="flex flex-col">
          <span className="font-medium text-[#F2F2F2] truncate max-w-[180px]">{item.name || item.id}</span>
          <span className="text-[10px] text-[#737373]">
            {item.config?.task || (item as any).current_phase || "causal_lm"}
          </span>
        </div>
      ),
    },
    {
      header: "STATUS",
      accessorKey: "status",
      cell: (item) => (
        <div className="flex flex-col gap-1 max-w-[220px]">
          <StatusIndicator state={item.status} size="sm" />
          {item.error_message && (
            <span
              className={cn(
                "text-[9px] leading-tight break-words",
                item.status === "FAILED" ? "text-red-400" : "text-amber-400"
              )}
              title={item.error_message}
            >
              {item.error_message}
            </span>
          )}
        </div>
      ),
    },
    {
      header: "TOTAL STEPS",
      accessorKey: "total_steps",
      sortable: true,
      cell: (item) => (
        <span className="font-mono-num font-medium text-[#F2F2F2]">
          {item.total_steps?.toLocaleString() || 0}
        </span>
      ),
    },
    {
      header: "TOKENS SEEN",
      accessorKey: "total_tokens",
      sortable: true,
      cell: (item) => (
        <span className="font-mono-num text-[#A3A3A3]">
          {formatCompactNumber(item.total_tokens || 0)}
        </span>
      ),
    },
    {
      header: "BEST VAL LOSS",
      accessorKey: "best_val_loss",
      sortable: true,
      cell: (item) => (
        <span className="font-mono-num font-medium text-[#4ade80]">
          {item.best_val_loss ? formatNumber(item.best_val_loss, 4) : "—"}
        </span>
      ),
    },
    {
      header: "STARTED AT",
      accessorKey: "started_at",
      cell: (item) => (
        <span className="text-[10px] text-[#737373]">
          {formatDateTime(item.started_at ?? item.created_at)}
        </span>
      ),
    },
    {
      header: "ACTIONS",
      cell: (item) => (
        <div className="flex items-center gap-1.5">
          <button
            onClick={() => {
              setSelectedRunId(item.id);
              setActiveTab("analytics");
            }}
            className="px-2 py-1 rounded bg-[#262626] border border-[#333333] hover:border-[#525252] text-[#A3A3A3] hover:text-[#F2F2F2] transition-colors flex items-center gap-1 text-[10px]"
            title="Inspect Analytics"
          >
            <LineChart className="w-3 h-3 text-[#A3A3A3]" />
            <span>Analytics</span>
          </button>
          {["COMPLETED", "FAILED", "STOPPED"].includes(String(item.status).toUpperCase()) && (
            <button
              onClick={() => router.push("/playbook?from_run=" + encodeURIComponent(item.id))}
              className="px-2 py-1 rounded bg-[#262626] border border-[#333333] hover:border-[#525252] text-[#A3A3A3] hover:text-[#F2F2F2] transition-colors flex items-center gap-1 text-[10px]"
              title="Capture this run as a lesson learned"
            >
              <NotebookPen className="w-3 h-3 text-[#A3A3A3]" />
              <span>Lesson</span>
            </button>
          )}
        </div>
      ),
    },
  ];

  const checkpointColumns: Column<CheckpointItem>[] = [
    {
      header: "SELECT",
      className: "w-10",
      cell: (item) => {
        const id = checkpointKey(item);
        return (
          <input
            type="checkbox"
            checked={selectedCheckpointIds.has(id)}
            onChange={() => toggleCheckpointSelection(id)}
            aria-label={`Select checkpoint ${item.filename}`}
            className="h-3.5 w-3.5 cursor-pointer accent-[#D4D4D4]"
          />
        );
      },
    },
    {
      header: "CHECKPOINT FILE",
      accessorKey: "filename",
      sortable: true,
      cell: (item) => (
        <div className="flex items-center gap-2">
          <Bookmark className="w-3.5 h-3.5 text-[#A3A3A3] shrink-0" />
          <div className="flex flex-col">
            <div className="flex items-center gap-1.5">
              <span className="font-medium text-[#F2F2F2]">{item.model_name || item.filename}</span>
              {item.filename !== item.model_name && (
                <span className="text-[10px] text-[#737373] font-mono">({item.filename})</span>
              )}
              {item.run_id && (
                <span className="text-[9px] px-1.5 py-0.2 rounded bg-[#262626] text-[#A3A3A3] border border-[#333333] font-mono">
                  {item.run_id}
                </span>
              )}
            </div>
            <span className="text-[10px] text-[#737373] truncate max-w-xs">{item.path}</span>
          </div>
        </div>
      ),
    },
    {
      header: "STEP",
      accessorKey: "step",
      sortable: true,
      cell: (item) => (
        <span className="font-mono-num font-medium text-[#F2F2F2]">
          Step {item.step?.toLocaleString() || 0}
        </span>
      ),
    },
    {
      header: "VAL LOSS",
      accessorKey: "val_loss",
      sortable: true,
      cell: (item) => (
        <span className="font-mono-num text-[#4ade80] font-medium">
          {item.val_loss ? formatNumber(item.val_loss, 4) : "—"}
        </span>
      ),
    },
    {
      header: "SIZE (MB)",
      accessorKey: "size_mb",
      sortable: true,
      cell: (item) => (
        <span className="font-mono-num text-[#A3A3A3]">
          {item.size_mb ? `${item.size_mb.toFixed(1)} MB` : "—"}
        </span>
      ),
    },
    {
      header: "ACTIONS",
      cell: (item) => (
        <div className="flex items-center gap-1.5">
          <a
            href={`/evaluation?checkpoint=${encodeURIComponent(item.id || item.filename)}`}
            className="px-2 py-1 rounded bg-[#262626] border border-[#333333] hover:border-[#525252] text-[#A3A3A3] hover:text-[#F2F2F2] transition-colors flex items-center gap-1 text-[10px]"
            title="Load in Evaluation Lab"
          >
            <ExternalLink className="w-3 h-3" />
            <span>Eval</span>
          </a>
          <a
            href={`/training?resume_checkpoint=${encodeURIComponent(item.path || item.filename)}&auto_resume=1`}
            className="px-2 py-1 rounded bg-[#262626] border border-[#333333] hover:border-[#525252] text-[#A3A3A3] hover:text-[#F2F2F2] transition-colors flex items-center gap-1 text-[10px]"
            title="Resume Training from this checkpoint"
          >
            <Play className="w-3 h-3 text-[#4ade80]" />
            <span>Resume</span>
          </a>
          <button
            onClick={() => {
              setSaveModelName(item.filename.replace(/\.pt$/, ""));
              setSaveModelTarget(item);
            }}
            className="px-2 py-1 rounded bg-[#262626] border border-[#333333] hover:border-[#525252] text-[#A3A3A3] hover:text-[#F2F2F2] transition-colors flex items-center gap-1 text-[10px]"
            title="Save this checkpoint as a model"
          >
            <Save className="w-3 h-3" />
            <span>Save model</span>
          </button>
          <button
            onClick={() => setDeleteTargets([checkpointKey(item)])}
            className="p-1.5 rounded bg-[#262626] border border-[#333333] hover:border-[#f87171]/50 hover:text-[#f87171] text-[#737373] transition-colors"
            title="Delete Checkpoint"
          >
            <Trash2 className="w-3 h-3" />
          </button>
        </div>
      ),
    },
  ];

  const chartSteps = runMetrics.map((m) => m.step);
  const lossSeries = runMetrics.map((m) => (m.loss !== undefined ? m.loss : (m as any).train_loss ?? 0));
  const valLossSeries = runMetrics.map((m) =>
    m.val_loss !== null && m.val_loss !== undefined ? Number(m.val_loss) : null
  );
  const hasValLoss = runMetrics.some((m) => m.val_loss !== null && m.val_loss !== undefined);
  const lrSeries = runMetrics.map((m) => (m.learning_rate !== undefined ? m.learning_rate : (m as any).lr ?? (m as any).muon_lr ?? 0));

  return (
    <div className="space-y-4 font-mono text-xs">
      {/* Top Header & Tab Switcher */}
      <div className="panel p-3.5 bg-[#202020] border-[#333333] flex flex-col sm:flex-row items-start sm:items-center justify-between gap-3">
        <div className="flex items-center gap-2.5">
          {activeTab === "experiments" && <Layers className="w-4 h-4 text-[#A3A3A3]" />}
          {activeTab === "checkpoints" && <Bookmark className="w-4 h-4 text-[#A3A3A3]" />}
          {activeTab === "analytics" && <LineChart className="w-4 h-4 text-[#A3A3A3]" />}
          {activeTab === "logs" && <Terminal className="w-4 h-4 text-[#A3A3A3]" />}
          {activeTab === "all" && <History className="w-4 h-4 text-[#A3A3A3]" />}
          <div>
            <h3 className="font-semibold text-[#F2F2F2] uppercase tracking-wider text-xs">
              {activeTab === "experiments" && "EXPERIMENTS & RUNS REPOSITORY"}
              {activeTab === "checkpoints" && "CHECKPOINT STORAGE & WEIGHT MANAGER"}
              {activeTab === "analytics" && "TRAINING RUN ANALYTICS & DYNAMICS"}
              {activeTab === "logs" && "SYSTEM & TRAINING EXECUTION LOGS"}
              {activeTab === "all" && "MANAGEMENT OVERVIEW (RUNS, CHECKPOINTS & ANALYTICS)"}
            </h3>
            <p className="text-[11px] text-[#737373]">
              {activeTab === "experiments" && "Track training run lifecycles, execution status, and token throughput milestones"}
              {activeTab === "checkpoints" && "Inspect saved model weights, safe deserialization (weights_only=True), and export options"}
              {activeTab === "analytics" && "Examine train vs validation loss convergence and adaptive learning rate curves"}
              {activeTab === "logs" && "Filter and inspect worker stdout/stderr, supervisor diagnostics, and CUDA runtime traces"}
              {activeTab === "all" && "Consolidated view of all experiments, stored checkpoints, and telemetry"}
            </p>
          </div>
        </div>

        {/* View Switcher Controls */}
        <div className="flex items-center gap-2 self-stretch sm:self-auto justify-between sm:justify-end">
          <div className="flex items-center gap-1 bg-[#1A1A1A] p-1 rounded-md border border-[#333333]">
            <button
              onClick={() => selectTab("experiments")}
              className={cn(
                "px-2.5 py-1 rounded text-[11px] font-medium transition-colors flex items-center gap-1.5",
                activeTab === "experiments"
                  ? "bg-[#2A2A2A] text-[#F2F2F2] shadow-sm border border-[#404040]"
                  : "text-[#737373] hover:text-[#A3A3A3]"
              )}
            >
              <Layers className="w-3 h-3" />
              <span>Experiments ({runs.length})</span>
            </button>
            <button
              onClick={() => selectTab("checkpoints")}
              className={cn(
                "px-2.5 py-1 rounded text-[11px] font-medium transition-colors flex items-center gap-1.5",
                activeTab === "checkpoints"
                  ? "bg-[#2A2A2A] text-[#F2F2F2] shadow-sm border border-[#404040]"
                  : "text-[#737373] hover:text-[#A3A3A3]"
              )}
            >
              <Bookmark className="w-3 h-3" />
              <span>Checkpoints ({checkpoints.length})</span>
            </button>
            <button
              onClick={() => selectTab("analytics")}
              className={cn(
                "px-2.5 py-1 rounded text-[11px] font-medium transition-colors flex items-center gap-1.5",
                activeTab === "analytics"
                  ? "bg-[#2A2A2A] text-[#F2F2F2] shadow-sm border border-[#404040]"
                  : "text-[#737373] hover:text-[#A3A3A3]"
              )}
            >
              <LineChart className="w-3 h-3" />
              <span>Analytics</span>
            </button>
            <button
              onClick={() => selectTab("logs")}
              className={cn(
                "px-2.5 py-1 rounded text-[11px] font-medium transition-colors flex items-center gap-1.5",
                activeTab === "logs"
                  ? "bg-[#2A2A2A] text-[#F2F2F2] shadow-sm border border-[#404040]"
                  : "text-[#737373] hover:text-[#A3A3A3]"
              )}
            >
              <Terminal className="w-3 h-3" />
              <span>Logs</span>
            </button>
            <button
              onClick={() => selectTab("all")}
              className={cn(
                "px-2 py-1 rounded text-[11px] font-medium transition-colors hidden md:flex items-center gap-1",
                activeTab === "all"
                  ? "bg-[#2A2A2A] text-[#F2F2F2] shadow-sm border border-[#404040]"
                  : "text-[#737373] hover:text-[#A3A3A3]"
              )}
            >
              <span>All</span>
            </button>
          </div>

          <Button
            variant="secondary"
            size="sm"
            onClick={fetchHistory}
            loading={isRefreshing}
            icon={<RefreshCw className="w-3 h-3" />}
          >
            Refresh
          </Button>
        </div>
      </div>

      {/* =========================================================================
          TAB 1: EXPERIMENTS (RUNS)
          ========================================================================= */}
      {(activeTab === "experiments" || activeTab === "all") && (
        <div className="space-y-4">
          {/* Quick Metrics Bar for Runs */}
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
            <div className="panel p-3 bg-[#1C1C1C] border-[#333333]">
              <span className="text-[10px] text-[#737373] uppercase tracking-wider block">Total Recorded Runs</span>
              <span className="text-lg font-bold text-[#F2F2F2] font-mono-num">{runs.length}</span>
            </div>
            <div className="panel p-3 bg-[#1C1C1C] border-[#333333]">
              <span className="text-[10px] text-[#737373] uppercase tracking-wider block">Active / Running</span>
              <span className="text-lg font-bold text-[#4ade80] font-mono-num">
                {runs.filter((r) => r.status === "RUNNING").length}
              </span>
            </div>
            <div className="panel p-3 bg-[#1C1C1C] border-[#333333]">
              <span className="text-[10px] text-[#737373] uppercase tracking-wider block">Completed Sessions</span>
              <span className="text-lg font-bold text-[#60a5fa] font-mono-num">
                {runs.filter((r) => r.status === "COMPLETED").length}
              </span>
            </div>
            <div className="panel p-3 bg-[#1C1C1C] border-[#333333]">
              <span className="text-[10px] text-[#737373] uppercase tracking-wider block">Cumulative Tokens</span>
              <span className="text-lg font-bold text-[#F2F2F2] font-mono-num">
                {formatCompactNumber(totalTokensProcessed)}
              </span>
            </div>
          </div>

          {/* Runs History Table */}
          <div className="space-y-2">
            <div className="flex items-center justify-between">
              <h3 className="text-xs font-semibold text-[#F2F2F2] uppercase tracking-wider flex items-center gap-1.5">
                <Layers className="w-3.5 h-3.5 text-[#A3A3A3]" /> EXPERIMENTS LIST ({runs.length})
              </h3>
              <span className="text-[11px] text-[#737373]">
                Click any Run ID to inspect historical loss curves & learning rate schedule
              </span>
            </div>
            <DataTable
              data={runs}
              columns={runColumns}
              keyExtractor={(r) => r.id}
              searchPlaceholder="Search runs by ID, name or task..."
            />
          </div>
        </div>
      )}

      {/* =========================================================================
          TAB 2: CHECKPOINTS
          ========================================================================= */}
      {(activeTab === "checkpoints" || activeTab === "all") && (
        <div className="space-y-4">
          {/* Quick Metrics Bar for Checkpoints */}
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
            <div className="panel p-3 bg-[#1C1C1C] border-[#333333]">
              <span className="text-[10px] text-[#737373] uppercase tracking-wider block">Saved Checkpoints</span>
              <span className="text-lg font-bold text-[#F2F2F2] font-mono-num">{checkpoints.length}</span>
            </div>
            <div className="panel p-3 bg-[#1C1C1C] border-[#333333]">
              <span className="text-[10px] text-[#737373] uppercase tracking-wider block">Best Val Loss</span>
              <span className="text-lg font-bold text-[#4ade80] font-mono-num">
                {bestOverallValLoss ? formatNumber(bestOverallValLoss, 4) : "—"}
              </span>
            </div>
            <div className="panel p-3 bg-[#1C1C1C] border-[#333333]">
              <span className="text-[10px] text-[#737373] uppercase tracking-wider block">Total Disk Storage</span>
              <span className="text-lg font-bold text-[#F2F2F2] font-mono-num">
                {totalDiskUsageMb > 1024
                  ? `${(totalDiskUsageMb / 1024).toFixed(2)} GB`
                  : `${totalDiskUsageMb.toFixed(1)} MB`}
              </span>
            </div>
            <div className="panel p-3 bg-[#1C1C1C] border-[#333333]">
              <span className="text-[10px] text-[#737373] uppercase tracking-wider block">Format Security</span>
              <span className="text-xs font-semibold text-[#a3e635] mt-1 block">
                weights_only=True
              </span>
            </div>
          </div>

          {/* Checkpoints Manager Table */}
          <div className="space-y-2">
            <div className="flex items-center justify-between">
              <h3 className="text-xs font-semibold text-[#F2F2F2] uppercase tracking-wider flex items-center gap-1.5">
                <Bookmark className="w-3.5 h-3.5 text-[#A3A3A3]" /> SAVED MODEL CHECKPOINTS ({checkpoints.length})
              </h3>
              <span className="text-[11px] text-[#737373]">
                Load into Evaluation lab or resume training directly from any checkpoint
              </span>
            </div>
            <div className="flex flex-wrap items-center justify-between gap-2 rounded border border-[#333333] bg-[#1B1B1B] px-3 py-2">
              <label className="flex cursor-pointer items-center gap-2 text-[10px] uppercase tracking-wider text-[#A3A3A3]">
                <input
                  type="checkbox"
                  checked={checkpoints.length > 0 && selectedCheckpointIds.size === checkpoints.length}
                  onChange={toggleAllCheckpoints}
                  disabled={checkpoints.length === 0}
                  aria-label="Select all checkpoints"
                  className="h-3.5 w-3.5 cursor-pointer accent-[#D4D4D4] disabled:cursor-not-allowed disabled:opacity-40"
                />
                Select all checkpoints
              </label>
              <div className="flex items-center gap-2">
                {selectedCheckpointIds.size > 0 && (
                  <span className="text-[10px] text-[#A3A3A3]">
                    {selectedCheckpointIds.size} selected
                  </span>
                )}
                {selectedCheckpointIds.size > 0 && (
                  <button
                    type="button"
                    onClick={() => setSelectedCheckpointIds(new Set())}
                    className="text-[10px] text-[#737373] transition-colors hover:text-[#F2F2F2]"
                  >
                    Clear
                  </button>
                )}
                <Button
                  variant="danger"
                  size="sm"
                  icon={<Trash2 className="w-3 h-3" />}
                  disabled={selectedCheckpointIds.size === 0}
                  onClick={() => setDeleteTargets(Array.from(selectedCheckpointIds))}
                >
                  Delete selected
                </Button>
              </div>
            </div>
            <DataTable
              data={checkpoints}
              columns={checkpointColumns}
              keyExtractor={checkpointKey}
              searchPlaceholder="Search checkpoints by name, step, or run ID..."
            />
          </div>
        </div>
      )}

      {/* =========================================================================
          TAB 3: ANALYTICS & DYNAMICS
          ========================================================================= */}
      {(activeTab === "analytics" || activeTab === "all") && (
        <div className="space-y-4">
          {/* Run Picker Bar */}
          <div className="panel p-3 bg-[#1C1C1C] border-[#333333] flex flex-col sm:flex-row items-start sm:items-center justify-between gap-3">
            <div className="flex items-center gap-2">
              <LineChart className="w-4 h-4 text-[#A3A3A3]" />
              <span className="font-semibold text-[#F2F2F2] uppercase text-xs">Active Analytics Target:</span>
              <select
                value={selectedRunId || ""}
                onChange={(e) => setSelectedRunId(e.target.value)}
                className="bg-[#262626] border border-[#404040] rounded px-2.5 py-1 text-xs text-[#F2F2F2] focus:outline-none focus:border-[#737373]"
              >
                {runs.map((r) => (
                  <option key={r.id} value={r.id}>
                    {r.id} {r.name ? `— ${r.name}` : ""} ({r.status})
                  </option>
                ))}
              </select>
            </div>

            <button
              onClick={() => setShowRunCompare((value) => !value)}
              className={cn(
                "px-2.5 py-1 rounded border text-[10px] flex items-center gap-1.5 transition-colors",
                showRunCompare
                  ? "bg-[#262626] border-[#D4D4D4] text-[#F2F2F2]"
                  : "bg-[#1B1B1B] border-[#333333] text-[#A3A3A3] hover:text-[#F2F2F2]"
              )}
            >
              <BarChart2 className="w-3 h-3" /> Compare runs
            </button>

            {selectedRun && (
              <div className="flex items-center gap-3 text-[11px] text-[#A3A3A3]">
                <div className="flex items-center gap-1.5">
                  <span>Status:</span>
                  <StatusIndicator state={selectedRun.status} size="sm" />
                </div>
                <span>Steps: <strong className="text-[#F2F2F2] font-mono-num">{selectedRun.total_steps || 0}</strong></span>
                <span>Tokens: <strong className="text-[#F2F2F2] font-mono-num">{formatCompactNumber(selectedRun.total_tokens || 0)}</strong></span>
                {selectedRun.best_val_loss && (
                  <span>Best Val: <strong className="text-[#4ade80] font-mono-num">{formatNumber(selectedRun.best_val_loss, 4)}</strong></span>
                )}
              </div>
            )}
          </div>

          {selectedRun?.error_message && (
            <div
              role={selectedRun.status === "FAILED" ? "alert" : "status"}
              className={cn(
                "mx-4 mb-3 p-2 rounded border text-[11px] font-mono",
                selectedRun.status === "FAILED"
                  ? "bg-red-950/30 border-red-800/60 text-red-200"
                  : "bg-amber-950/20 border-amber-800/50 text-amber-200"
              )}
            >
              <strong>{selectedRun.status === "FAILED" ? "Failure" : "Run note"}:</strong>{" "}
              {selectedRun.error_message}
            </div>
          )}

          {/* Charts Display */}
          {selectedRunId ? (
            <div className="space-y-3">
              <div className="grid grid-cols-1 md:grid-cols-2 gap-3.5">
                <ChartPanel
                  title="HISTORICAL LOSS CURVE (TRAIN VS VALIDATION)"
                  labels={chartSteps}
                  datasets={[
                    {
                      label: "Train Loss",
                      data: lossSeries,
                      borderColor: "#F2F2F2",
                      backgroundColor: "rgba(242, 242, 242, 0.05)",
                      fill: true,
                    },
                    ...(hasValLoss
                      ? [
                          {
                            label: "Validation Loss",
                            data: valLossSeries,
                            borderColor: "#4ade80",
                            borderDash: [4, 4],
                            pointRadius: 4,
                            spanGaps: true,
                          },
                        ]
                      : []),
                  ]}
                  yAxisLabel="Loss"
                  height={240}
                />

                <ChartPanel
                  title="LEARNING RATE DYNAMICS (WSD / COSINE)"
                  labels={chartSteps}
                  datasets={[
                    {
                      label: "Learning Rate",
                      data: lrSeries,
                      borderColor: "#D4D4D4",
                      backgroundColor: "rgba(212, 212, 212, 0.05)",
                      fill: true,
                    },
                  ]}
                  yAxisLabel="Effective LR"
                  height={240}
                />
              </div>

              {/* Data points count */}
              <div className="flex items-center justify-between text-[11px] text-[#737373] px-1">
                <span>Total telemetry points plotted: {runMetrics.length}</span>
                {runMetrics.length === 0 && (
                  <span className="text-[#facc15]">No metric history recorded yet for run {selectedRunId}.</span>
                )}
              </div>
            </div>
          ) : (
            <div className="panel p-8 text-center text-[#737373]">
              No runs recorded yet. Start training to generate real-time metrics telemetry.
            </div>
          )}

          {/* Multi-run comparison */}
          {showRunCompare && (
            <div className="panel p-3 bg-[#1C1C1C] border-[#333333] space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h3 className="text-xs font-semibold text-[#F2F2F2] uppercase tracking-wider flex items-center gap-1.5">
                  <BarChart2 className="w-3.5 h-3.5 text-[#A3A3A3]" /> Multi-run comparison
                </h3>
                <div className="flex items-center gap-2">
                  <button onClick={() => setCompareRunIds(runs.map((run) => run.id))} className="text-[10px] text-[#A3A3A3] hover:underline">All</button>
                  <button onClick={() => setCompareRunIds([])} className="text-[10px] text-[#A3A3A3] hover:underline">Clear</button>
                  <button
                    onClick={handleCompareRuns}
                    disabled={compareRunIds.length === 0 || isComparingRuns}
                    className="btn btn-primary btn-sm flex items-center gap-1"
                  >
                    {isComparingRuns ? <RefreshCw className="w-3 h-3 animate-spin" /> : <Play className="w-3 h-3" />}
                    Compare ({compareRunIds.length})
                  </button>
                </div>
              </div>
              <div className="grid grid-cols-2 md:grid-cols-4 gap-1.5 max-h-36 overflow-y-auto pr-1">
                {runs.map((run) => {
                  const checked = compareRunIds.includes(run.id);
                  return (
                    <label key={run.id} className={cn(
                      "flex items-center gap-1.5 px-2 py-1 rounded border text-[10px] cursor-pointer truncate",
                      checked ? "bg-[#262626] border-[#D4D4D4] text-[#F2F2F2]" : "bg-[#171717] border-[#262626] text-[#737373]"
                    )}>
                      <input type="checkbox" checked={checked} onChange={(e) => {
                        setCompareRunIds(e.target.checked ? [...compareRunIds, run.id] : compareRunIds.filter((id) => id !== run.id));
                      }} className="accent-[#D4D4D4]" />
                      <span className="truncate">{run.name || run.id}</span>
                    </label>
                  );
                })}
              </div>
              {compareError && (
                <div role="alert" className="p-2 rounded border border-red-800/60 bg-red-950/30 text-red-200 text-[10px] font-mono">
                  Run comparison failed: {compareError}
                </div>
              )}
              {compareSteps.length > 0 && (
                <div ref={compareResultsRef} className="space-y-3 scroll-mt-4">
                  <ChartPanel
                    title="TRAIN LOSS ACROSS RUNS"
                    labels={compareSteps}
                    datasets={compareSeries}
                    yAxisLabel="Loss"
                    height={260}
                  />
                  <div className="overflow-x-auto">
                    <table className="w-full text-[10px] font-mono">
                      <thead className="text-[#737373] uppercase">
                        <tr><th className="text-left py-1">Run</th><th className="text-right">Points</th><th className="text-right">Last train</th><th className="text-right">Best val</th></tr>
                      </thead>
                      <tbody>
                        {compareRunIds.map((id) => {
                          const points = compareRunMetrics[id] || [];
                          const validVals = points.map((p) => p.val_loss ?? p.latest_val_loss).filter((v): v is number => typeof v === "number");
                          return (
                            <tr key={id} className="border-t border-[#262626]">
                              <td className="py-1 text-[#F2F2F2]">{runs.find((run) => run.id === id)?.name || id}</td>
                              <td className="text-right text-[#A3A3A3]">{points.length}</td>
                              <td className="text-right text-[#A3A3A3]">{points.length ? Number(points[points.length - 1].train_loss ?? points[points.length - 1].loss).toFixed(4) : "—"}</td>
                              <td className="text-right text-[#4ade80]">{validVals.length ? Math.min(...validVals).toFixed(4) : "—"}</td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}
            </div>
          )}
        </div>
      )}

      {/* TAB 4: LOGS */}
      {activeTab === "logs" && (
        <LogsView />
      )}

      {saveModelTarget && (
        <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/60 backdrop-blur-sm font-mono">
          <div className="bg-[#202020] border border-[#333333] rounded-lg w-full max-w-md p-4 shadow-xl">
            <h3 className="text-sm font-medium text-[#F2F2F2] mb-1">Save Checkpoint as Model</h3>
            <p className="text-xs text-[#737373] mb-3">
              Packages <span className="text-[#A3A3A3]">{saveModelTarget.filename}</span> into a saved model with a resumable full file and a compact inference file.
            </p>
            <label htmlFor="save-model-name" className="block text-[10px] text-[#A3A3A3] mb-1">
              Model name
            </label>
            <input
              id="save-model-name"
              autoFocus
              value={saveModelName}
              onChange={(e) => setSaveModelName(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !isSavingModel) handleSaveCheckpointModel();
              }}
              className="w-full bg-[#171717] border border-[#333333] rounded px-2 py-1.5 text-xs text-[#F2F2F2] focus:outline-none focus:border-[#525252]"
            />
            <div className="flex justify-end gap-2 mt-4">
              <Button
                variant="ghost"
                size="sm"
                disabled={isSavingModel}
                onClick={() => setSaveModelTarget(null)}
              >
                Cancel
              </Button>
              <Button
                variant="primary"
                size="sm"
                icon={<Save className="w-3 h-3" />}
                loading={isSavingModel}
                disabled={!saveModelName.trim()}
                onClick={handleSaveCheckpointModel}
              >
                Save model
              </Button>
            </div>
          </div>
        </div>
      )}

      {/* Confirm Delete Dialog */}
      <ConfirmDialog
        isOpen={deleteTargets.length > 0}
        title={deleteTargets.length > 1 ? `Delete ${deleteTargets.length} Checkpoints` : "Delete Checkpoint"}
        message={
          deleteTargets.length > 1
            ? `Permanently delete ${deleteTargets.length} selected checkpoints? This removes their weight files and metadata and cannot be undone.`
            : `Are you sure you want to permanently delete checkpoint '${deleteTargets[0]}'? This action cannot be undone.`
        }
        confirmLabel={deleteTargets.length > 1 ? `Delete ${deleteTargets.length} Checkpoints` : "Delete Checkpoint"}
        cancelLabel="Cancel"
        variant="danger"
        loading={isDeletingCheckpoints}
        onConfirm={handleDeleteCheckpoint}
        onCancel={() => {
          if (!isDeletingCheckpoints) setDeleteTargets([]);
        }}
      />
    </div>
  );
};

"use client";

import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import Link from "next/link";
import { BookOpenCheck, ClipboardCheck, FlaskConical, Gauge, RefreshCw, ShieldCheck, Sparkles, Undo2 } from "lucide-react";
import { api } from "@/services/api";
import { useHardwareTelemetry } from "@/hooks/useHardwareTelemetry";
import type {
  DatasetItem,
  NetworkConfig,
  PlaybookAnalysis,
  PlaybookCatalog,
  PlaybookRecommendation,
  RunItem,
  SystemStatus,
} from "@/types/api";
import { InlineAlert } from "@/components/ui/InlineAlert";
import { BeforeTraining } from "./BeforeTraining";
import { DuringTraining } from "./DuringTraining";
import { Troubleshooting } from "./Troubleshooting";
import { PlaybookView } from "./PlaybookView";
import { ApplyPlanDialog } from "./ApplyPlanDialog";
import {
  applyPlanToDraft,
  buildApplyPlan,
  clearAppliedSnapshot,
  isActiveRunStatus,
  persistTrainingDraft,
  readAppliedSnapshot,
  readTrainingDraft,
  writeAppliedSnapshot,
  type ApplyPlan,
  type AppliedPlanSnapshot,
} from "./playbookApply";

type Tab = "before" | "during" | "troubleshooting" | "notes";

const TABS: Array<{ id: Tab; label: string; icon: React.ComponentType<{ className?: string }> }> = [
  { id: "before", label: "Before Training", icon: ClipboardCheck },
  { id: "during", label: "During Training", icon: Gauge },
  { id: "troubleshooting", label: "Troubleshooting", icon: ShieldCheck },
  { id: "notes", label: "Field Notes", icon: FlaskConical },
];

export function TrainingPlaybookView() {
  const [tab, setTab] = useState<Tab>("before");
  const [catalog, setCatalog] = useState<PlaybookCatalog | null>(null);
  const [catalogLoading, setCatalogLoading] = useState(true);
  const [catalogError, setCatalogError] = useState<string | null>(null);

  const [runs, setRuns] = useState<RunItem[]>([]);
  const [datasets, setDatasets] = useState<DatasetItem[]>([]);
  const [networks, setNetworks] = useState<NetworkConfig[]>([]);
  const [listsLoading, setListsLoading] = useState(true);
  const [listError, setListError] = useState<string | null>(null);

  const [datasetId, setDatasetId] = useState("");
  const [networkId, setNetworkId] = useState("");
  const [runId, setRunId] = useState("");
  const [runTouched, setRunTouched] = useState(false);
  const [status, setStatus] = useState<SystemStatus | null>(null);
  const statusRef = useRef<SystemStatus | null>(null);
  const { telemetry } = useHardwareTelemetry(10000);

  const [before, setBefore] = useState<PlaybookAnalysis | null>(null);
  const [beforeLoading, setBeforeLoading] = useState(false);
  const [beforeError, setBeforeError] = useState<string | null>(null);
  const [during, setDuring] = useState<PlaybookAnalysis | null>(null);
  const [duringLoading, setDuringLoading] = useState(false);
  const [duringError, setDuringError] = useState<string | null>(null);
  const [revision, setRevision] = useState(0);
  const [tick, setTick] = useState(0);

  const [pendingCard, setPendingCard] = useState<PlaybookRecommendation | null>(null);
  const [pendingPlan, setPendingPlan] = useState<ApplyPlan | null>(null);
  const [applyNotice, setApplyNotice] = useState<string | null>(null);
  const [applyError, setApplyError] = useState<string | null>(null);
  const [snapshot, setSnapshot] = useState<AppliedPlanSnapshot | null>(null);

  const [focusArticleId, setFocusArticleId] = useState<string | null>(null);

  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    if (params.get("tab") === "notes" || params.get("lesson") || params.get("from_run")) setTab("notes");
    else if (params.get("tab") === "during") setTab("during");
    else if (params.get("tab") === "troubleshooting") setTab("troubleshooting");
    setSnapshot(readAppliedSnapshot());
  }, []);

  const selectTab = useCallback((next: Tab) => {
    setTab(next);
    if (typeof window === "undefined") return;
    const url = new URL(window.location.href);
    url.searchParams.delete("lesson");
    url.searchParams.delete("from_run");
    if (next === "before") url.searchParams.delete("tab");
    else url.searchParams.set("tab", next);
    window.history.replaceState(null, "", url);
  }, []);

  const loadCatalog = useCallback(async () => {
    setCatalogLoading(true);
    try {
      const next = await api.getPlaybookCatalog();
      setCatalog(next);
      setCatalogError(null);
    } catch (err) {
      setCatalogError(err instanceof Error ? err.message : String(err));
    } finally {
      setCatalogLoading(false);
    }
  }, []);

  useEffect(() => {
    loadCatalog();
  }, [loadCatalog]);

  const loadLists = useCallback(async () => {
    setListsLoading(true);
    try {
      const [runList, datasetList, networkList] = await Promise.all([
        api.listRuns(50),
        api.listDatasets(),
        api.listNetworks(),
      ]);
      setRuns(runList || []);
      setDatasets(datasetList || []);
      setNetworks(networkList || []);
      setListError(null);
    } catch (err) {
      setListError(err instanceof Error ? err.message : String(err));
    } finally {
      setListsLoading(false);
    }
  }, []);

  useEffect(() => {
    loadLists();
  }, [loadLists]);

  useEffect(() => {
    let cancelled = false;
    const loadStatus = async () => {
      try {
        const next = await api.getSystemStatus();
        if (cancelled) return;
        statusRef.current = next;
        setStatus(next);
      } catch {
        // Status is optional; the page still works from saved run data.
      }
    };
    loadStatus();
    const timer = window.setInterval(loadStatus, 5000);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, []);

  useEffect(() => {
    const draft = readTrainingDraft();
    if (!datasetId) {
      const preferred = datasets.find((dataset) => dataset.id === draft.selectedDataset);
      if (preferred) setDatasetId(preferred.id);
      else if (datasets.length > 0) setDatasetId(datasets[0].id);
    }
    if (!networkId) {
      const preferred = networks.find((network) => network.id === draft.selectedNetwork);
      if (preferred) setNetworkId(preferred.id);
      else if (networks.length > 0) setNetworkId(networks[0].id);
    }
  }, [datasets, networks, datasetId, networkId]);

  useEffect(() => {
    if (runTouched) return;
    const active = status?.run_id ? runs.find((run) => run.id === status.run_id) : null;
    if (active) {
      if (runId !== active.id) setRunId(active.id);
      return;
    }
    if (!runId && runs.length > 0) setRunId(runs[0].id);
  }, [runs, status?.run_id, runId, runTouched]);

  useEffect(() => {
    if (tab !== "during") return;
    const timer = window.setInterval(() => setTick((value) => value + 1), 10000);
    return () => window.clearInterval(timer);
  }, [tab]);

  const loadBefore = useCallback(async () => {
    setBeforeLoading(true);
    try {
      const next = await api.analyzePlaybook({
        config: readTrainingDraft(),
        dataset_id: datasetId || null,
        network_id: networkId || null,
        include_live: false,
        hardware: telemetry as unknown as Record<string, unknown> | null,
      });
      setBefore(next);
      setBeforeError(null);
    } catch (err) {
      setBeforeError(err instanceof Error ? err.message : String(err));
    } finally {
      setBeforeLoading(false);
    }
  }, [datasetId, networkId, telemetry]);

  const loadDuring = useCallback(async () => {
    if (!runId) {
      setDuring(null);
      setDuringError(null);
      return;
    }
    setDuringLoading(true);
    const current = statusRef.current;
    const live = current?.run_id === runId && isActiveRunStatus(current?.state)
      ? (current.latest_metrics as unknown as Record<string, unknown> | null)
      : null;
    try {
      const next = await api.analyzePlaybook({
        config: {},
        run_id: runId,
        include_live: true,
        hardware: telemetry as unknown as Record<string, unknown> | null,
        live,
      });
      setDuring(next);
      setDuringError(null);
    } catch (err) {
      setDuringError(err instanceof Error ? err.message : String(err));
    } finally {
      setDuringLoading(false);
    }
  }, [runId, telemetry]);

  useEffect(() => {
    if (tab === "before") loadBefore();
  }, [tab, loadBefore, revision]);

  useEffect(() => {
    if (tab === "during") loadDuring();
  }, [tab, loadDuring, revision, tick]);

  const selectedRun = useMemo(() => runs.find((run) => run.id === runId) || null, [runs, runId]);
  const selectedRunStatus = selectedRun?.status || (status?.run_id === runId ? status?.state : null);
  const applyBlockedReason = tab === "during" && isActiveRunStatus(selectedRunStatus)
    ? "Stop the active run before staging a live change. This page never edits a running job."
    : null;

  const openArticle = useCallback((id: string) => {
    setFocusArticleId(id);
    selectTab("troubleshooting");
  }, [selectTab]);

  const handleApply = useCallback((card: PlaybookRecommendation) => {
    const plan = buildApplyPlan(card, readTrainingDraft());
    if (!plan) return;
    setApplyError(null);
    setApplyNotice(null);
    setPendingCard(card);
    setPendingPlan(plan);
  }, []);

  const cancelApply = useCallback(() => {
    setPendingCard(null);
    setPendingPlan(null);
  }, []);

  const confirmApply = useCallback(() => {
    if (!pendingCard || !pendingPlan) return;
    try {
      const before = readTrainingDraft();
      const after = applyPlanToDraft(before, pendingPlan);
      persistTrainingDraft(after);
      const next: AppliedPlanSnapshot = {
        before,
        after,
        cardId: pendingCard.id,
        cardTitle: pendingCard.title,
        at: Date.now(),
        target: "next-draft",
      };
      writeAppliedSnapshot(next);
      setSnapshot(next);
      setPendingCard(null);
      setPendingPlan(null);
      setApplyNotice("Saved to the next Training draft. The active or selected run was not changed.");
      setRevision((value) => value + 1);
    } catch (err) {
      setApplyError(err instanceof Error ? err.message : String(err));
    }
  }, [pendingCard, pendingPlan]);

  const undoApply = useCallback(() => {
    if (!snapshot) return;
    setApplyError(null);
    const current = readTrainingDraft();
    if (JSON.stringify(current) !== JSON.stringify(snapshot.after)) {
      setApplyError("The Training draft changed after this recommendation was applied. Undo would overwrite those edits, so restore the draft manually from the snapshot if needed.");
      return;
    }
    persistTrainingDraft(snapshot.before);
    clearAppliedSnapshot();
    setSnapshot(null);
    setApplyNotice("Restored the configuration that existed before the last applied recommendation.");
    setRevision((value) => value + 1);
  }, [snapshot]);

  return (
    <div className="space-y-4">
      <header className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <p className="font-mono text-[9px] uppercase tracking-[0.22em] text-[#737373]">Field manual</p>
          <h1 className="mt-1 text-xl font-semibold tracking-tight text-[#F2F2F2]">Training Playbook</h1>
          <p className="mt-1 max-w-2xl text-[11px] leading-relaxed text-[#A3A3A3]">
            Pre-flight checks, live diagnostics, troubleshooting, and experiment notes. Every recommendation comes
            from the app&apos;s own state through deterministic rules — no external model, no invented metrics.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="inline-flex items-center gap-1.5 rounded border border-[#333333] bg-[#202020] px-2 py-1 font-mono text-[8px] uppercase tracking-wider text-[#737373]">
            <Sparkles className="h-3 w-3" /> deterministic
          </span>
          <Link href="/training" className="btn btn-secondary btn-sm">
            Open Training
          </Link>
        </div>
      </header>

      <nav className="flex flex-wrap gap-1" aria-label="Training Playbook sections">
        {TABS.map((item) => {
          const Icon = item.icon;
          const active = tab === item.id;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => selectTab(item.id)}
              aria-current={active ? "page" : undefined}
              className={
                "inline-flex items-center gap-1.5 rounded border px-2.5 py-1.5 text-[10px] transition-colors " +
                (active
                  ? "border-[#525252] bg-[#2a2a2a] text-[#F2F2F2]"
                  : "border-[#333333] bg-[#202020] text-[#A3A3A3] hover:border-[#444444] hover:text-[#D4D4D4]")
              }
            >
              <Icon className="h-3.5 w-3.5" />
              {item.label}
            </button>
          );
        })}
      </nav>

      {applyNotice && <InlineAlert tone="success" message={applyNotice} onDismiss={() => setApplyNotice(null)} />}
      {applyError && <InlineAlert tone="error" title="Could not apply the change" message={applyError} onDismiss={() => setApplyError(null)} />}
      {snapshot && (
        <div className="flex flex-wrap items-center justify-between gap-2 rounded border border-[#333333] bg-[#202020] px-3 py-2">
          <p className="flex items-center gap-2 text-[10px] text-[#A3A3A3]">
            <BookOpenCheck className="h-3.5 w-3.5 text-[#D4D4D4]" />
            Last applied: <span className="text-[#D4D4D4]">{snapshot.cardTitle}</span>
            <span className="font-mono text-[8px] text-[#5f5f5f]">original config preserved</span>
          </p>
          <div className="flex items-center gap-1.5">
            <button type="button" onClick={undoApply} className="btn btn-ghost btn-sm">
              <Undo2 className="h-3.5 w-3.5" /> Undo
            </button>
            <Link href="/training" className="btn btn-secondary btn-sm">Review draft</Link>
          </div>
        </div>
      )}

      {tab === "before" && (
        <div className="space-y-3">
          <div className="panel space-y-2 p-3">
            <div className="flex flex-wrap items-end gap-3">
            <label className="min-w-[170px] flex-1">
              <span className="mb-1 block font-mono text-[8px] uppercase tracking-wider text-[#737373]">Dataset</span>
              <select className="input w-full text-[11px]" value={datasetId} onChange={(event) => setDatasetId(event.target.value)} disabled={listsLoading}>
                {datasets.length === 0 && <option value="">No datasets registered</option>}
                {datasets.map((dataset) => (
                  <option key={dataset.id} value={dataset.id}>{dataset.name || dataset.id}</option>
                ))}
              </select>
            </label>
            <label className="min-w-[170px] flex-1">
              <span className="mb-1 block font-mono text-[8px] uppercase tracking-wider text-[#737373]">Architecture</span>
              <select className="input w-full text-[11px]" value={networkId} onChange={(event) => setNetworkId(event.target.value)} disabled={listsLoading}>
                {networks.length === 0 && <option value="">No architectures registered</option>}
                {networks.map((network) => (
                  <option key={network.id} value={network.id}>{network.name || network.id}</option>
                ))}
              </select>
            </label>
            <button type="button" onClick={() => { loadBefore(); loadLists(); }} className="btn btn-secondary btn-sm" disabled={beforeLoading || listsLoading}>
              <RefreshCw className={"h-3.5 w-3.5 " + (beforeLoading ? "animate-spin" : "")} /> Analyze
            </button>
            </div>
            <p className="text-[9px] leading-relaxed text-[#737373]">
              Reads the current Training draft, the selected dataset registry entry, and the architecture&apos;s parameter count. Nothing is written until you confirm an apply diff.
            </p>
          </div>
          {listError && <InlineAlert tone="error" title="Some selectors could not load" message={listError} />}
          <BeforeTraining
            analysis={before}
            catalog={catalog}
            loading={beforeLoading}
            error={beforeError}
            onRefresh={loadBefore}
            onOpenArticle={openArticle}
            onApply={handleApply}
            applyBlockedReason={null}
          />
        </div>
      )}

      {tab === "during" && (
        <div className="space-y-3">
          <div className="panel flex flex-wrap items-end gap-3 p-3">
            <label className="min-w-[220px] flex-1">
              <span className="mb-1 block font-mono text-[8px] uppercase tracking-wider text-[#737373]">Run</span>
              <select
                className="input w-full text-[11px]"
                value={runId}
                onChange={(event) => { setRunTouched(true); setRunId(event.target.value); }}
                disabled={listsLoading}
              >
                <option value="">Select a run</option>
                {runs.map((run) => (
                  <option key={run.id} value={run.id}>{run.name || run.id} · {run.status}</option>
                ))}
              </select>
            </label>
            <div className="pb-0.5">
              <p className="font-mono text-[8px] uppercase tracking-wider text-[#737373]">Active worker</p>
              <p className="mt-1 text-[10px] text-[#D4D4D4]">{status?.state || "unknown"}{status?.run_id ? " · " + status.run_id : ""}</p>
            </div>
            <button type="button" onClick={() => { loadDuring(); loadLists(); }} className="btn btn-secondary btn-sm" disabled={duringLoading || !runId}>
              <RefreshCw className={"h-3.5 w-3.5 " + (duringLoading ? "animate-spin" : "")} /> Refresh
            </button>
          </div>
          {listError && <InlineAlert tone="error" title="Runs could not be refreshed" message={listError} />}
          <DuringTraining
            analysis={during}
            catalog={catalog}
            loading={duringLoading}
            error={duringError}
            onRefresh={loadDuring}
            runName={selectedRun?.name}
            runStatus={selectedRunStatus}
            hasRun={Boolean(runId)}
            onOpenArticle={openArticle}
            onApply={handleApply}
            applyBlockedReason={applyBlockedReason}
          />
        </div>
      )}

      {tab === "troubleshooting" && (
        <Troubleshooting
          catalog={catalog}
          loading={catalogLoading}
          error={catalogError}
          focusArticleId={focusArticleId}
          onFocusHandled={() => setFocusArticleId(null)}
          onRetry={loadCatalog}
        />
      )}

      {tab === "notes" && <PlaybookView embedded />}

      <ApplyPlanDialog
        open={Boolean(pendingCard && pendingPlan)}
        card={pendingCard}
        plan={pendingPlan}
        onConfirm={confirmApply}
        onCancel={cancelApply}
      />
    </div>
  );
}

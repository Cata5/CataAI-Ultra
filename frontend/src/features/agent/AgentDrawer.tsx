"use client";

import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Bot,
  X,
  Plus,
  History,
  Settings,
  Send,
  Download,
  Loader2,
  CheckCircle2,
  XCircle,
  AlertTriangle,
  Wrench,
  Trash2,
  Power,
  RefreshCw,
  Undo2,
  Play,
  Sparkles,
  Database,
} from "lucide-react";
import { cn } from "@/lib/utils";
import {
  agentApi,
  type AgentActionProgress,
  type AgentMessage,
  type AgentPendingAction,
  type AgentSettings,
  type AgentStatus,
  type AgentThread,
  type AgentToolCallRecord,
} from "./agentApi";
import { useAgentContext } from "./AgentContext";
import { MarkdownText } from "./MarkdownText";

const QUICK_PROMPTS_BY_ROUTE: Record<string, string[]> = {
  "/": [
    "Summarize my workspace and latest run status",
    "What should I check before training on 6 GB VRAM?",
  ],
  "/academy": [
    "Explain what I'm looking at in this Academy lesson",
    "Compare MHA, GQA, and Cross-Attention simply",
  ],
  "/studio": [
    "Inspect my networks and suggest a 6 GB VRAM architecture",
    "Add a SwiGLU block (hidden_size 1536) to my draft",
  ],
  "/training": [
    "Diagnose my latest training run using Playbook",
    "Set lr to 0.0003 and batch size to 4 in my draft form",
  ],
  "/datasets": [
    "Find a small dataset on Hugging Face, download it, clean and tokenize it",
    "Inspect my datasets and audit quality risks",
  ],
  "/playbook": [
    "Diagnose my latest run and save key findings as a lesson",
    "Why does validation loss rise while train loss falls?",
  ],
};

function formatBytes(n: number): string {
  if (!n || n <= 0) return "0 MB";
  if (n >= 1024 ** 3) return `${(n / 1024 ** 3).toFixed(2)} GB`;
  return `${(n / 1024 ** 2).toFixed(1)} MB`;
}

export const AgentDrawer: React.FC = () => {
  const { isOpen, setIsOpen, pathname, getPageContext, dispatchUiAction, lastToast, clearToast } =
    useAgentContext();

  const [status, setStatus] = useState<AgentStatus | null>(null);
  const [statusError, setStatusError] = useState<string | null>(null);
  const [threads, setThreads] = useState<AgentThread[]>([]);
  const [activeThreadId, setActiveThreadId] = useState<string | null>(null);
  const [messages, setMessages] = useState<AgentMessage[]>([]);
  const [input, setInput] = useState("");
  const [streaming, setStreaming] = useState(false);
  const [streamingText, setStreamingText] = useState("");
  const [streamingTools, setStreamingTools] = useState<AgentToolCallRecord[]>([]);
  const [streamingProposal, setStreamingProposal] = useState<AgentPendingAction | null>(null);
  const [chatError, setChatError] = useState<string | null>(null);

  const [panelView, setPanelView] = useState<"chat" | "history" | "settings">("chat");
  const [selectedPresetId, setSelectedPresetId] = useState<string>("qwen3.5-4b");
  const [customUrl, setCustomUrl] = useState("http://127.0.0.1:11434/v1");
  const [customModel, setCustomModel] = useState("");
  const [providerTab, setProviderTab] = useState<"builtin" | "custom">("builtin");
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [actionProgress, setActionProgress] = useState<Record<string, AgentActionProgress>>({});
  const [startingDownloadId, setStartingDownloadId] = useState<string | null>(null);

  const scrollRef = useRef<HTMLDivElement>(null);
  const abortRef = useRef<AbortController | null>(null);
  const hasInitialLoadedRef = useRef(false);

  const refreshStatus = useCallback(async () => {
    try {
      const st = await agentApi.getStatus();
      setStatus(st);
      setStatusError(null);
      setSelectedPresetId(st.settings.model_id || "qwen3.5-4b");
      setProviderTab(st.settings.provider || "builtin");
      setCustomUrl(st.settings.custom_base_url || "http://127.0.0.1:11434/v1");
      setCustomModel(st.settings.custom_model || "");
    } catch (err) {
      setStatusError(err instanceof Error ? err.message : "Could not query AI Assistant status.");
    }
  }, []);

  const refreshThreads = useCallback(async (autoSelectFirst = false) => {
    try {
      const list = await agentApi.listThreads("default");
      setThreads(list);
      if (autoSelectFirst && !hasInitialLoadedRef.current && list.length > 0) {
        hasInitialLoadedRef.current = true;
        setActiveThreadId((curr) => curr ?? list[0].id);
      }
    } catch {
      // ignore initial list failure before runtime setup
    }
  }, []);

  useEffect(() => {
    if (!isOpen) return;
    refreshStatus();
    refreshThreads(true);
  }, [isOpen, refreshStatus, refreshThreads]);

  // Poll download progress while active or starting
  useEffect(() => {
    if (!isOpen || (!status?.download?.active && !startingDownloadId)) return;
    const timer = window.setInterval(() => {
      refreshStatus();
    }, 800);
    return () => window.clearInterval(timer);
  }, [isOpen, status?.download?.active, startingDownloadId, refreshStatus]);

  useEffect(() => {
    if (!startingDownloadId) return;
    if (status?.download?.active) {
      setStartingDownloadId(null);
    } else if (status?.download?.phase === "completed" || status?.download?.phase === "error" || status?.download?.phase === "cancelled") {
      setStartingDownloadId(null);
    }
  }, [startingDownloadId, status?.download?.active, status?.download?.phase]);

  useEffect(() => {
    if (!isOpen || !activeThreadId) {
      if (!activeThreadId) setMessages([]);
      return;
    }
    agentApi
      .getMessages(activeThreadId)
      .then(setMessages)
      .catch(() => {});
  }, [isOpen, activeThreadId]);

  useEffect(() => {
    if (scrollRef.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
    }
  }, [messages, streamingText, streamingTools, streamingProposal]);

  const handleStartDownload = async (modelId: string) => {
    if (status?.download?.active || startingDownloadId || busyAction !== null) return;
    setStartingDownloadId(modelId);
    setBusyAction("download");
    setChatError(null);
    setSelectedPresetId(modelId);
    try {
      await agentApi.saveSettings({ provider: "builtin", model_id: modelId });
      const prog = await agentApi.startDownload(modelId);
      setStatus((prev) => (prev ? { ...prev, download: prog } : prev));
      await refreshStatus();
    } catch (err) {
      setStartingDownloadId(null);
      setChatError(err instanceof Error ? err.message : "Download failed to start.");
    } finally {
      setBusyAction(null);
    }
  };

  const handleCancelDownload = async () => {
    setStartingDownloadId(null);
    await agentApi.cancelDownload().catch(() => {});
    await refreshStatus();
  };

  const handleSaveCustomEndpoint = async () => {
    setBusyAction("save-settings");
    setChatError(null);
    try {
      const res = await agentApi.saveSettings({
        provider: "custom",
        custom_base_url: customUrl.trim(),
        custom_model: customModel.trim(),
      });
      setStatus(res.status);
      setPanelView("chat");
    } catch (err) {
      setChatError(err instanceof Error ? err.message : "Could not save endpoint settings.");
    } finally {
      setBusyAction(null);
    }
  };

  const handleSwitchPreset = async (modelId: string) => {
    setSelectedPresetId(modelId);
    setBusyAction("switch-model");
    setChatError(null);
    try {
      const res = await agentApi.saveSettings({ provider: "builtin", model_id: modelId });
      setStatus(res.status);
    } catch (err) {
      setChatError(err instanceof Error ? err.message : "Could not switch preset.");
    } finally {
      setBusyAction(null);
    }
  };

  const handleLoadOrUnload = async (action: "load" | "unload") => {
    setBusyAction(action);
    setChatError(null);
    try {
      const st = action === "load" ? await agentApi.load(selectedPresetId) : await agentApi.unload();
      setStatus(st);
    } catch (err) {
      setChatError(err instanceof Error ? err.message : `Failed to ${action} assistant.`);
    } finally {
      setBusyAction(null);
    }
  };

  const handleNewThread = () => {
    if (abortRef.current) {
      abortRef.current.abort();
      abortRef.current = null;
      setStreaming(false);
    }
    hasInitialLoadedRef.current = true;
    setActiveThreadId(null);
    setMessages([]);
    setStreamingText("");
    setStreamingTools([]);
    setStreamingProposal(null);
    setChatError(null);
    setPanelView("chat");
  };

  const handleDeleteThread = async (tid: string) => {
    setBusyAction(`del:${tid}`);
    setChatError(null);
    try {
      await agentApi.deleteThread(tid);
      hasInitialLoadedRef.current = true;
      setThreads((prev) => prev.filter((t) => t.id !== tid));
      if (activeThreadId === tid) {
        setActiveThreadId(null);
        setMessages([]);
        setStreamingText("");
        setStreamingTools([]);
        setStreamingProposal(null);
      }
      await refreshThreads(false);
    } catch (err) {
      setChatError(err instanceof Error ? err.message : "Could not delete conversation.");
    } finally {
      setBusyAction(null);
    }
  };

  const handleSend = async (promptOverride?: string) => {
    const text = (promptOverride ?? input).trim();
    if (!text || streaming) return;

    setInput("");
    setChatError(null);
    setPanelView("chat");
    setStreaming(true);
    setStreamingText("");
    setStreamingTools([]);
    setStreamingProposal(null);

    const optimisticUser: AgentMessage = {
      id: `tmp_${Date.now()}`,
      thread_id: activeThreadId || "pending",
      role: "user",
      content: text,
      tool_calls: [],
      pending_action: null,
      created_at: Date.now() / 1000,
    };
    setMessages((prev) => [...prev, optimisticUser]);

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      let resolvedThreadId = activeThreadId;
      await agentApi.streamChat(
        {
          message: text,
          thread_id: activeThreadId,
          workspace_id: "default",
          page_context: getPageContext(),
        },
        (evt) => {
          if (evt.type === "thread") {
            resolvedThreadId = evt.thread.id;
            setActiveThreadId(evt.thread.id);
          } else if (evt.type === "delta") {
            setStreamingText((prev) => prev + evt.text);
          } else if (evt.type === "tool_start") {
            setStreamingTools((prev) => [...prev, { name: evt.name, args: evt.args, ok: true, status: "running" }]);
          } else if (evt.type === "tool_result") {
            setStreamingTools((prev) =>
              prev.map((t, idx) =>
                idx === prev.length - 1 && t.name === evt.name
                  ? { ...t, ok: evt.ok, status: evt.ok ? "ok" : "error" }
                  : t,
              ),
            );
          } else if (evt.type === "ui_action") {
            dispatchUiAction(evt.action);
          } else if (evt.type === "proposal") {
            setStreamingProposal(evt.proposal);
          } else if (evt.type === "done") {
            setMessages((prev) => {
              const filtered = prev.filter((m) => m.id !== optimisticUser.id);
              return [...filtered, { ...optimisticUser, thread_id: evt.thread_id }, evt.message];
            });
            setStreamingText("");
            setStreamingTools([]);
            setStreamingProposal(null);
          } else if (evt.type === "error") {
            setChatError(evt.error);
          }
        },
        controller.signal,
      );

      if (resolvedThreadId) {
        refreshThreads(false);
      }
      refreshStatus();
    } catch (err) {
      if ((err as Error)?.name !== "AbortError") {
        setChatError(err instanceof Error ? err.message : "Assistant request failed.");
      }
    } finally {
      setStreaming(false);
      abortRef.current = null;
    }
  };

  const handleResolveProposal = async (proposalId: string, decision: "confirm" | "reject") => {
    setBusyAction(`prop:${proposalId}`);
    if (decision === "confirm") {
      setActionProgress((prev) => ({
        ...prev,
        [proposalId]: {
          proposal_id: proposalId,
          phase: "starting",
          pct: 3,
          message: "Starting action…",
        },
      }));
    }
    try {
      if (decision === "confirm") {
        const res = await agentApi.confirmAction(proposalId, "default", (prog) => {
          setActionProgress((prev) => ({ ...prev, [proposalId]: prog }));
        });
        setMessages((prev) =>
          prev.map((m) =>
            m.pending_action?.id === proposalId ? { ...m, pending_action: res.proposal } : m,
          ),
        );
        if (res.ui_action) {
          dispatchUiAction(res.ui_action);
        }
        // Automatically resume the assistant on BOTH success and failure with a concise summary
        // (never dumping raw JSON into the chat bubble).
        if (res.proposal.status === "confirmed") {
          setBusyAction(null);
          const resumeMsg = buildCleanActionResumeMessage(res.proposal.action, res.result);
          await handleSend(resumeMsg);
          return;
        }
        if (res.proposal.status === "failed") {
          setBusyAction(null);
          const errMsg = res.error || String((res.proposal.result as any)?.error || "Unknown error");
          await handleSend(
            `Action '${res.proposal.action}' failed: ${errMsg}. Explain why and suggest a working alternative.`,
          );
          return;
        }
      } else {
        const res = await agentApi.rejectAction(proposalId);
        setMessages((prev) =>
          prev.map((m) =>
            m.pending_action?.id === proposalId ? { ...m, pending_action: res.proposal } : m,
          ),
        );
      }
    } catch (err) {
      setChatError(err instanceof Error ? err.message : "Could not resolve action.");
    } finally {
      setActionProgress((prev) => {
        if (!(proposalId in prev)) return prev;
        const next = { ...prev };
        delete next[proposalId];
        return next;
      });
      setBusyAction(null);
    }
  };

  const quickPrompts = useMemo(
    () => QUICK_PROMPTS_BY_ROUTE[pathname] || QUICK_PROMPTS_BY_ROUTE["/"],
    [pathname],
  );

  if (!isOpen) return null;

  const isSetupNeeded =
    status !== null &&
    status.provider === "builtin" &&
    (!status.runtime_installed || !status.model_installed);

  const isSuspended = status?.state === "suspended_for_training" && status.provider === "builtin";
  const isDownloadingAny = Boolean(status?.download?.active || startingDownloadId);
  const activeDownloadModelId = status?.download?.active ? status.download.model_id : startingDownloadId;
  const activePreset = status?.presets.find((p) => p.id === (status?.model_id || selectedPresetId));

  const statusBadge = (() => {
    if (!status) return { label: "Connecting…", dot: "bg-[var(--text-muted)]" };
    if (status.provider === "custom") return { label: `Custom · ${status.settings.custom_model || "Local"}`, dot: "bg-[var(--accent)]" };
    if (isSuspended) return { label: "Paused for Training", dot: "bg-amber-400" };
    if (status.download.active) return { label: `Downloading ${status.download.pct.toFixed(0)}%`, dot: "bg-sky-400 animate-pulse" };
    if (status.state === "ready") return { label: `Ready · ${activePreset?.name.split(" (")[0] || status.model_id}`, dot: "bg-[var(--accent)]" };
    if (status.state === "loading") return { label: "Loading on GPU…", dot: "bg-sky-400 animate-pulse" };
    if (isSetupNeeded) return { label: "Setup Required", dot: "bg-amber-400" };
    return { label: "Standby (Loads on chat)", dot: "bg-[var(--text-muted)]" };
  })();

  return (
    <aside
      aria-label="NeuralFoundry AI Assistant"
      className="h-screen w-[390px] xl:w-[430px] shrink-0 flex flex-col bg-[var(--bg-sidebar)] border-l border-[var(--border-default)] z-30 shadow-2xl"
    >
      {/* Header */}
      <div className="h-14 px-4 flex items-center justify-between border-b border-[var(--border-subtle)] shrink-0">
        <div className="flex items-center gap-2.5 min-w-0">
          <div className="w-8 h-8 rounded-lg bg-[var(--accent-subtle)] border border-[var(--border-default)] flex items-center justify-center shrink-0">
            <Bot className="w-4 h-4 text-[var(--accent)]" />
          </div>
          <div className="min-w-0">
            <div className="text-[13.5px] font-semibold text-[var(--text-primary)] leading-tight truncate">
              AI Assistant
            </div>
            <div className="flex items-center gap-1.5 text-[11px] text-[var(--text-muted)] truncate">
              <span className={cn("w-1.5 h-1.5 rounded-full shrink-0", statusBadge.dot)} />
              <span className="truncate">{statusBadge.label}</span>
            </div>
          </div>
        </div>

        <div className="flex items-center gap-1 shrink-0">
          <button
            type="button"
            onClick={handleNewThread}
            className="p-1.5 rounded-lg text-[var(--text-muted)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-hover)] transition-colors"
            title="New conversation"
            aria-label="New conversation"
          >
            <Plus className="w-4 h-4" />
          </button>
          {activeThreadId && (
            <button
              type="button"
              disabled={streaming || busyAction !== null}
              onClick={() => handleDeleteThread(activeThreadId)}
              className="p-1.5 rounded-lg text-[var(--text-muted)] hover:text-red-400 hover:bg-[var(--bg-hover)] transition-colors disabled:opacity-40"
              title="Delete current conversation"
              aria-label="Delete current conversation"
            >
              <Trash2 className="w-4 h-4" />
            </button>
          )}
          <button
            type="button"
            onClick={() => setPanelView(panelView === "history" ? "chat" : "history")}
            className={cn(
              "p-1.5 rounded-lg transition-colors",
              panelView === "history"
                ? "bg-[var(--bg-elevated)] text-[var(--text-primary)]"
                : "text-[var(--text-muted)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-hover)]",
            )}
            title="Conversation history"
            aria-label="Conversation history"
          >
            <History className="w-4 h-4" />
          </button>
          <button
            type="button"
            onClick={() => setPanelView(panelView === "settings" ? "chat" : "settings")}
            className={cn(
              "p-1.5 rounded-lg transition-colors",
              panelView === "settings"
                ? "bg-[var(--bg-elevated)] text-[var(--text-primary)]"
                : "text-[var(--text-muted)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-hover)]",
            )}
            title="Model & runtime settings"
            aria-label="Model & runtime settings"
          >
            <Settings className="w-4 h-4" />
          </button>
          <button
            type="button"
            onClick={() => setIsOpen(false)}
            className="p-1.5 rounded-lg text-[var(--text-muted)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-hover)] transition-colors"
            title="Close Assistant (Ctrl+I)"
            aria-label="Close Assistant"
          >
            <X className="w-4 h-4" />
          </button>
        </div>
      </div>

      {/* Live Toast (e.g. Undo studio draft edit / training draft fill) */}
      {lastToast && (
        <div className="px-3.5 py-2 bg-[var(--bg-elevated)] border-b border-[var(--border-default)] flex items-center justify-between gap-2 text-[12px]">
          <span className="text-[var(--text-primary)] truncate">{lastToast.message}</span>
          <div className="flex items-center gap-1.5 shrink-0">
            {lastToast.undo && (
              <button
                type="button"
                onClick={() => {
                  lastToast.undo?.();
                  clearToast();
                }}
                className="px-2 py-0.5 rounded bg-[var(--bg-secondary)] border border-[var(--border-default)] text-[var(--text-primary)] hover:border-[var(--border-strong)] flex items-center gap-1 text-[11px]"
              >
                <Undo2 className="w-3 h-3" />
                Undo
              </button>
            )}
            <button type="button" onClick={clearToast} className="text-[var(--text-muted)] hover:text-[var(--text-primary)]">
              <X className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>
      )}

      {/* Training GPU Yield Banner */}
      {isSuspended && (
        <div className="px-3.5 py-2.5 bg-amber-500/10 border-b border-amber-500/30 flex items-center justify-between gap-2 text-[12px]">
          <div className="flex items-center gap-2 text-amber-500 min-w-0">
            <AlertTriangle className="w-4 h-4 shrink-0" />
            <span className="truncate">Paused while training uses your GPU.</span>
          </div>
          <button
            type="button"
            onClick={refreshStatus}
            className="text-[11px] px-2 py-0.5 rounded border border-amber-500/40 text-amber-500 hover:bg-amber-500/10 shrink-0"
          >
            Check
          </button>
        </div>
      )}

      {/* History View */}
      {panelView === "history" && (
        <div className="flex-1 overflow-y-auto p-3.5 space-y-2">
          <div className="flex items-center justify-between pb-1">
            <span className="text-[11px] font-medium uppercase tracking-wider text-[var(--text-muted)]">
              Saved Threads ({threads.length})
            </span>
            <button
              type="button"
              onClick={handleNewThread}
              className="text-[11.5px] text-[var(--accent)] hover:underline"
            >
              + New chat
            </button>
          </div>
          {threads.length === 0 ? (
            <p className="text-[12.5px] text-[var(--text-muted)] py-6 text-center">
              No saved conversations in this workspace yet.
            </p>
          ) : (
            threads.map((t) => (
              <div
                key={t.id}
                className={cn(
                  "group flex items-center justify-between gap-2 px-3 py-2 rounded-xl border cursor-pointer transition-colors",
                  activeThreadId === t.id
                    ? "bg-[var(--bg-elevated)] border-[var(--border-strong)]"
                    : "bg-[var(--bg-secondary)] border-[var(--border-subtle)] hover:border-[var(--border-default)]",
                )}
                onClick={() => {
                  setActiveThreadId(t.id);
                  setPanelView("chat");
                }}
              >
                <div className="min-w-0">
                  <div className="text-[12.5px] font-medium text-[var(--text-primary)] truncate">
                    {t.title}
                  </div>
                  <div className="text-[11px] text-[var(--text-muted)]">
                    {t.message_count ?? 0} messages
                  </div>
                </div>
                <button
                  type="button"
                  disabled={busyAction !== null}
                  onClick={(e) => {
                    e.stopPropagation();
                    handleDeleteThread(t.id);
                  }}
                  className="opacity-70 hover:opacity-100 p-1 text-[var(--text-muted)] hover:text-red-400 transition-opacity disabled:opacity-30"
                  title="Delete thread"
                  aria-label="Delete thread"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                </button>
              </div>
            ))
          )}
        </div>
      )}

      {/* Settings / Model Manager View */}
      {panelView === "settings" && (
        <div className="flex-1 overflow-y-auto p-3.5 space-y-4">
          <div className="flex items-center gap-1.5 p-1 rounded-xl bg-[var(--bg-secondary)] border border-[var(--border-default)]">
            {(["builtin", "custom"] as const).map((tab) => (
              <button
                key={tab}
                type="button"
                onClick={() => setProviderTab(tab)}
                className={cn(
                  "flex-1 py-1.5 rounded-lg text-[12px] font-medium transition-colors",
                  providerTab === tab
                    ? "bg-[var(--bg-elevated)] text-[var(--text-primary)] shadow-sm"
                    : "text-[var(--text-muted)] hover:text-[var(--text-primary)]",
                )}
              >
                {tab === "builtin" ? "Built-in (llama.cpp)" : "Custom Local Server"}
              </button>
            ))}
          </div>

          {providerTab === "builtin" ? (
            <div className="space-y-3">
              <div className="flex items-center justify-between">
                <span className="text-[11.5px] font-medium text-[var(--text-secondary)]">
                  6 GB VRAM Verified Presets (Apache 2.0)
                </span>
                {status?.state === "ready" ? (
                  <button
                    type="button"
                    disabled={busyAction !== null}
                    onClick={() => handleLoadOrUnload("unload")}
                    className="text-[11px] px-2 py-1 rounded-lg border border-[var(--border-default)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] flex items-center gap-1"
                  >
                    <Power className="w-3 h-3" />
                    Unload GPU
                  </button>
                ) : status?.ready_to_load ? (
                  <button
                    type="button"
                    disabled={busyAction !== null || isSuspended}
                    onClick={() => handleLoadOrUnload("load")}
                    className="text-[11px] px-2 py-1 rounded-lg bg-[var(--accent-subtle)] border border-[var(--border-default)] text-[var(--accent)] flex items-center gap-1"
                  >
                    <RefreshCw className={cn("w-3 h-3", busyAction === "load" && "animate-spin")} />
                    Preload GPU
                  </button>
                ) : null}
              </div>

              {(status?.presets || []).map((preset) => {
                const isSelected = preset.id === selectedPresetId;
                const isThisDownloading = isDownloadingAny && activeDownloadModelId === preset.id;
                const pct = isThisDownloading ? status?.download?.pct || 0 : 0;
                return (
                  <div
                    key={preset.id}
                    className={cn(
                      "p-3 rounded-xl border transition-colors space-y-1.5",
                      isSelected || isThisDownloading
                        ? "bg-[var(--bg-elevated)] border-[var(--accent)]"
                        : "bg-[var(--bg-secondary)] border-[var(--border-default)]",
                    )}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <div className="text-[12.5px] font-semibold text-[var(--text-primary)]">
                        {preset.name}
                      </div>
                      <span className="text-[10.5px] px-2 py-0.5 rounded-full bg-[var(--bg-base)] border border-[var(--border-subtle)] text-[var(--text-secondary)]">
                        {preset.badge}
                      </span>
                    </div>
                    <div className="text-[11px] font-mono text-[var(--text-muted)]">
                      {preset.architecture} · {preset.size_gb.toFixed(2)} GB · ~{preset.est_vram_gb} GB VRAM · ~{preset.measured_tg_tps} tok/s
                    </div>
                    <p className="text-[11.5px] text-[var(--text-secondary)] leading-snug">
                      {preset.description}
                    </p>
                    {isThisDownloading ? (
                      <div className="pt-1.5 space-y-1.5">
                        <div className="flex items-center justify-between gap-2 text-[11px]">
                          <span className="flex items-center gap-1.5 text-[var(--text-primary)] font-medium truncate">
                            <Loader2 className="w-3 h-3 animate-spin text-[var(--accent)] shrink-0" />
                            <span className="truncate">{status?.download?.message || "Starting download…"}</span>
                          </span>
                          <button
                            type="button"
                            onClick={handleCancelDownload}
                            className="text-[10.5px] text-[var(--text-muted)] hover:text-red-400 shrink-0"
                          >
                            Cancel
                          </button>
                        </div>
                        <div className="h-1.5 rounded-full bg-[var(--bg-base)] overflow-hidden">
                          <div
                            className="h-full bg-[var(--accent)] transition-all duration-300"
                            style={{ width: `${Math.min(100, Math.max(3, pct))}%` }}
                          />
                        </div>
                        <div className="flex justify-between text-[10.5px] font-mono text-[var(--text-muted)]">
                          <span>
                            {status?.download?.total_bytes
                              ? `${formatBytes(status.download.downloaded_bytes)} / ${formatBytes(status.download.total_bytes)}`
                              : "Preparing…"}
                          </span>
                          <span>{pct.toFixed(1)}%</span>
                        </div>
                      </div>
                    ) : (
                      <div className="pt-1 flex items-center justify-between">
                        {preset.installed ? (
                          <button
                            type="button"
                            disabled={busyAction !== null || isDownloadingAny}
                            onClick={() => handleSwitchPreset(preset.id)}
                            className={cn(
                              "text-[11.5px] px-2.5 py-1 rounded-lg font-medium transition-colors disabled:opacity-45 disabled:cursor-not-allowed",
                              isSelected
                                ? "bg-[var(--accent)] text-black"
                                : "bg-[var(--bg-base)] border border-[var(--border-default)] text-[var(--text-primary)] hover:border-[var(--border-strong)]",
                            )}
                          >
                            {isSelected ? "Active Preset" : "Use Preset"}
                          </button>
                        ) : (
                          <button
                            type="button"
                            disabled={isDownloadingAny || busyAction !== null}
                            onClick={() => handleStartDownload(preset.id)}
                            className="text-[11.5px] px-2.5 py-1 rounded-lg bg-[var(--bg-base)] border border-[var(--border-default)] text-[var(--text-primary)] hover:border-[var(--accent)] flex items-center gap-1.5 disabled:opacity-45 disabled:cursor-not-allowed"
                          >
                            <Download className="w-3.5 h-3.5 text-[var(--accent)]" />
                            Download ({preset.size_gb.toFixed(2)} GB)
                          </button>
                        )}
                        <span className="text-[10.5px] text-[var(--text-muted)]">
                          {preset.installed ? "Installed" : "Not downloaded"}
                        </span>
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          ) : (
            <div className="space-y-3 p-3 rounded-xl bg-[var(--bg-secondary)] border border-[var(--border-default)]">
              <p className="text-[12px] text-[var(--text-secondary)]">
                Connect any local OpenAI-compatible server (Ollama, LM Studio, vLLM). No built-in download required.
              </p>
              <div className="space-y-1">
                <label className="text-[11px] font-medium text-[var(--text-muted)]">Base URL</label>
                <input
                  type="text"
                  value={customUrl}
                  onChange={(e) => setCustomUrl(e.target.value)}
                  placeholder="http://127.0.0.1:11434/v1"
                  className="input w-full text-[12.5px]"
                />
              </div>
              <div className="space-y-1">
                <label className="text-[11px] font-medium text-[var(--text-muted)]">Model Name</label>
                <input
                  type="text"
                  value={customModel}
                  onChange={(e) => setCustomModel(e.target.value)}
                  placeholder="e.g. qwen3.5:4b or gemma4:e4b"
                  className="input w-full text-[12.5px]"
                />
              </div>
              <button
                type="button"
                disabled={busyAction !== null}
                onClick={handleSaveCustomEndpoint}
                className="btn btn-primary w-full text-[12.5px]"
              >
                {busyAction === "save-settings" ? "Saving…" : "Save & Use Custom Endpoint"}
              </button>
            </div>
          )}
        </div>
      )}

      {/* Global Download Progress Banner — visible across Settings, History, and Chat */}
      {isDownloadingAny && (
        <div className="px-3.5 py-2.5 bg-[var(--bg-elevated)] border-b border-[var(--border-default)] space-y-1.5 shrink-0">
          <div className="flex items-center justify-between gap-2 text-[12px]">
            <span className="font-medium text-[var(--text-primary)] flex items-center gap-1.5 truncate">
              <Loader2 className="w-3.5 h-3.5 animate-spin text-[var(--accent)] shrink-0" />
              <span className="truncate">{status?.download?.message || "Starting download…"}</span>
            </span>
            <button
              type="button"
              onClick={handleCancelDownload}
              className="text-[11px] px-2 py-0.5 rounded bg-[var(--bg-base)] border border-[var(--border-subtle)] text-[var(--text-muted)] hover:text-red-400 shrink-0"
            >
              Cancel
            </button>
          </div>
          <div className="h-2 rounded-full bg-[var(--bg-base)] overflow-hidden">
            <div
              className="h-full bg-[var(--accent)] transition-all duration-300"
              style={{ width: `${Math.min(100, Math.max(3, status?.download?.pct || 0))}%` }}
            />
          </div>
          <div className="flex justify-between text-[11px] font-mono text-[var(--text-muted)]">
            <span>
              {status?.download?.total_bytes
                ? `${formatBytes(status.download.downloaded_bytes)} / ${formatBytes(status.download.total_bytes)}`
                : "Connecting…"}
            </span>
            <span>{(status?.download?.pct || 0).toFixed(1)}%</span>
          </div>
        </div>
      )}

      {/* Main Chat View */}
      {panelView === "chat" && (
        <>
          <div ref={scrollRef} className="flex-1 overflow-y-auto p-3.5 space-y-3.5">
            {statusError && (
              <div className="p-3 rounded-xl bg-red-500/10 border border-red-500/30 text-[12px] text-red-400">
                {statusError}
              </div>
            )}

            {/* First-run Setup Card */}
            {isSetupNeeded && !isDownloadingAny && messages.length === 0 && (
              <div className="p-4 rounded-xl bg-[var(--bg-secondary)] border border-[var(--border-default)] space-y-3">
                <div className="space-y-1">
                  <h3 className="text-[13.5px] font-semibold text-[var(--text-primary)]">
                    Enable Local AI Assistant
                  </h3>
                  <p className="text-[12px] text-[var(--text-secondary)] leading-relaxed">
                    Runs 100% locally on your GPU via{" "}
                    {activePreset?.runtime_flavor === "prism"
                      ? "PrismML's Vulkan "
                      : "the 31 MB Vulkan "}
                    <code className="font-mono">llama-server</code> engine +{" "}
                    <strong>{activePreset?.name || "Qwen3.5 4B (Q4_K_M)"}</strong> ({activePreset?.size_gb.toFixed(2) || "2.55"} GB).
                    Coexists with Academy on 6 GB VRAM and pauses automatically during training.
                  </p>
                </div>
                <div className="flex flex-col gap-2">
                  <button
                    type="button"
                    disabled={busyAction !== null}
                    onClick={() => handleStartDownload(selectedPresetId)}
                    className="btn btn-primary w-full flex items-center justify-center gap-2 text-[12.5px]"
                  >
                    <Download className="w-4 h-4" />
                    Download Assistant ({activePreset?.size_gb.toFixed(2) || "2.55"} GB)
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      setProviderTab("custom");
                      setPanelView("settings");
                    }}
                    className="btn btn-secondary w-full text-[12px]"
                  >
                    Or connect Ollama / LM Studio / choose another preset
                  </button>
                </div>
              </div>
            )}

            {/* Empty Chat Starter Chips */}
            {!isSetupNeeded && messages.length === 0 && !streaming && (
              <div className="py-4 space-y-3">
                <div className="text-[12.5px] text-[var(--text-secondary)] leading-relaxed">
                  Ask anything about ML, diagnose training runs with Playbook evidence, or let me edit drafts and navigate NeuralFoundry.
                </div>
                <div className="space-y-1.5">
                  <div className="text-[10.5px] font-medium uppercase tracking-wider text-[var(--text-muted)]">
                    Context: {pathname === "/" ? "Overview" : pathname.slice(1)}
                  </div>
                  {quickPrompts.map((q) => (
                    <button
                      key={q}
                      type="button"
                      disabled={isSuspended}
                      onClick={() => handleSend(q)}
                      className="w-full text-left px-3 py-2 rounded-xl bg-[var(--bg-secondary)] border border-[var(--border-subtle)] hover:border-[var(--border-strong)] text-[12px] text-[var(--text-primary)] transition-colors"
                    >
                      {q}
                    </button>
                  ))}
                </div>
              </div>
            )}

            {/* Persisted Messages */}
            {messages.map((m) => {
              const actionNote = m.role === "user" ? parseSystemActionBubble(m.content) : null;
              return (
                <div
                  key={m.id}
                  className={cn(
                    "flex flex-col gap-1.5",
                    m.role === "user" ? "items-end" : "items-start",
                  )}
                >
                  {m.role === "assistant" && m.tool_calls.length > 0 && (
                    <div className="flex flex-wrap gap-1">
                      {m.tool_calls.map((tc, idx) => (
                        <span
                          key={`${m.id}-tc-${idx}`}
                          className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10.5px] font-mono bg-[var(--bg-secondary)] border border-[var(--border-subtle)] text-[var(--text-muted)]"
                        >
                          <Wrench className="w-2.5 h-2.5 text-[var(--accent)]" />
                          {tc.name}
                        </span>
                      ))}
                    </div>
                  )}

                  {actionNote ? (
                    <div
                      className={cn(
                        "w-full rounded-xl px-3 py-1.5 text-[11.5px] flex items-center gap-2 border",
                        actionNote.failed
                          ? "bg-red-500/[0.06] border-red-500/25 text-red-300"
                          : "bg-emerald-500/[0.06] border-emerald-500/25 text-[var(--text-secondary)]",
                      )}
                    >
                      {actionNote.failed ? (
                        <XCircle className="w-3.5 h-3.5 text-red-400 shrink-0" />
                      ) : (
                        <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
                      )}
                      <span className="font-medium text-[var(--text-primary)] shrink-0">
                        {actionNote.title}
                      </span>
                      {actionNote.detail && (
                        <span className="text-[11px] text-[var(--text-muted)] truncate">
                          {actionNote.detail}
                        </span>
                      )}
                    </div>
                  ) : (
                    <div
                      className={cn(
                        "max-w-[92%] rounded-2xl px-3.5 py-2.5 overflow-hidden",
                        m.role === "user"
                          ? "bg-[var(--bg-elevated)] border border-[var(--border-strong)] text-[13px] text-[var(--text-primary)]"
                          : "bg-[var(--bg-secondary)] border border-[var(--border-subtle)] w-full",
                      )}
                    >
                      {m.role === "user" ? (
                        <div className="whitespace-pre-wrap break-words">{m.content}</div>
                      ) : (
                        <MarkdownText text={m.content} />
                      )}
                    </div>
                  )}

                  {m.pending_action && (
                    <ProposalCard
                      proposal={m.pending_action}
                      busy={busyAction === `prop:${m.pending_action.id}`}
                      progress={actionProgress[m.pending_action.id]}
                      onConfirm={() => handleResolveProposal(m.pending_action!.id, "confirm")}
                      onReject={() => handleResolveProposal(m.pending_action!.id, "reject")}
                    />
                  )}
                </div>
              );
            })}

            {/* Live Streaming Bubble */}
            {streaming && (
              <div className="flex flex-col gap-1.5 items-start">
                {streamingTools.length > 0 && (
                  <div className="flex flex-wrap gap-1">
                    {streamingTools.map((tc, idx) => (
                      <span
                        key={`st-tc-${idx}`}
                        className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10.5px] font-mono bg-[var(--bg-secondary)] border border-[var(--border-subtle)] text-[var(--text-muted)]"
                      >
                        {tc.status === "running" ? (
                          <Loader2 className="w-2.5 h-2.5 animate-spin text-amber-400" />
                        ) : tc.status === "error" ? (
                          <XCircle className="w-2.5 h-2.5 text-red-400" />
                        ) : (
                          <Wrench className="w-2.5 h-2.5 text-[var(--accent)]" />
                        )}
                        {tc.name}
                      </span>
                    ))}
                  </div>
                )}
                <div className="w-full rounded-2xl px-3.5 py-2.5 bg-[var(--bg-secondary)] border border-[var(--border-default)]">
                  {streamingText ? (
                    <MarkdownText text={streamingText} />
                  ) : (
                    <div className="flex items-center gap-2 text-[12px] text-[var(--text-muted)]">
                      <Loader2 className="w-3.5 h-3.5 animate-spin text-[var(--accent)]" />
                      <span>
                        {streamingTools.some((t) => t.status === "running")
                          ? `Running ${streamingTools.find((t) => t.status === "running")?.name}…`
                          : "Thinking locally…"}
                      </span>
                    </div>
                  )}
                </div>
                {streamingProposal && (
                  <ProposalCard
                    proposal={streamingProposal}
                    busy={busyAction === `prop:${streamingProposal.id}`}
                    progress={actionProgress[streamingProposal.id]}
                    onConfirm={() => handleResolveProposal(streamingProposal.id, "confirm")}
                    onReject={() => handleResolveProposal(streamingProposal.id, "reject")}
                  />
                )}
              </div>
            )}

            {chatError && (
              <div className="p-3 rounded-xl bg-red-500/10 border border-red-500/30 text-[12px] text-red-400">
                {chatError}
              </div>
            )}
          </div>

          {/* Input Composer */}
          <div className="p-3 border-t border-[var(--border-subtle)] bg-[var(--bg-sidebar)] shrink-0">
            <form
              onSubmit={(e) => {
                e.preventDefault();
                handleSend();
              }}
              className="flex items-end gap-2"
            >
              <textarea
                rows={2}
                value={input}
                disabled={streaming || isSuspended || isSetupNeeded}
                onChange={(e) => setInput(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.shiftKey) {
                    e.preventDefault();
                    handleSend();
                  }
                }}
                placeholder={
                  isSuspended
                    ? "Paused while training uses GPU…"
                    : isSetupNeeded
                      ? "Download Assistant or connect a local server above…"
                      : "Ask about ML, your runs, or NeuralFoundry… (EN / RO)"
                }
                className="input flex-1 resize-none text-[12.5px] leading-snug py-2 min-h-[44px] max-h-28"
              />
              <button
                type="submit"
                disabled={streaming || !input.trim() || isSuspended || isSetupNeeded}
                className="h-10 w-10 rounded-xl bg-[var(--accent)] text-black flex items-center justify-center shrink-0 disabled:opacity-40 hover:opacity-90 transition-opacity"
                title="Send message"
                aria-label="Send message"
              >
                {streaming ? <Loader2 className="w-4 h-4 animate-spin" /> : <Send className="w-4 h-4" />}
              </button>
            </form>
          </div>
        </>
      )}
    </aside>
  );
};

const ACTION_META: Record<
  string,
  { title: string; acceptLabel: string; tone: "accent" | "danger" | "amber"; icon: "download" | "clean" | "tokenize" | "train" | "delete" | "default" }
> = {
  download_hf_dataset: { title: "Download Hugging Face Dataset", acceptLabel: "Download", tone: "accent", icon: "download" },
  clean_dataset: { title: "Clean Dataset", acceptLabel: "Run Cleaning", tone: "accent", icon: "clean" },
  tokenize_dataset: { title: "Tokenize Dataset", acceptLabel: "Run Tokenization", tone: "accent", icon: "tokenize" },
  start_training: { title: "Start Training Run", acceptLabel: "Start Training", tone: "accent", icon: "train" },
  stop_training: { title: "Stop Active Training", acceptLabel: "Stop Run", tone: "amber", icon: "train" },
  queue_pipeline: { title: "Queue Training Pipeline", acceptLabel: "Queue Pipeline", tone: "accent", icon: "train" },
  delete_run: { title: "Delete Training Run", acceptLabel: "Delete", tone: "danger", icon: "delete" },
  delete_dataset: { title: "Delete Dataset", acceptLabel: "Delete", tone: "danger", icon: "delete" },
  delete_model: { title: "Delete Saved Model", acceptLabel: "Delete", tone: "danger", icon: "delete" },
};

function formatParamLabel(key: string): string {
  const labels: Record<string, string> = {
    repo_id: "Repository",
    dataset_id: "Dataset",
    max_rows: "Rows",
    split: "Split",
    config: "Subset",
    run_id: "Run",
    network_id: "Model",
    lr: "Learning Rate",
    batch_size: "Batch Size",
    max_steps: "Max Steps",
  };
  return labels[key] || key.replace(/_/g, " ");
}

function buildCleanActionResumeMessage(action: string, result?: Record<string, unknown>): string {
  const parts: string[] = [];
  if (result && typeof result === "object") {
    if (result.dataset_id) parts.push(`dataset_id=${result.dataset_id}`);
    if (result.rows_downloaded) parts.push(`rows=${Number(result.rows_downloaded).toLocaleString()}`);
    if (result.records_out !== undefined) {
      parts.push(`records_out=${Number(result.records_out).toLocaleString()}`);
      if (result.retention_pct !== undefined) parts.push(`retained=${result.retention_pct}%`);
    }
    if (result.token_count) parts.push(`tokens=${Number(result.token_count).toLocaleString()}`);
    if (result.network_id) parts.push(`network_id=${result.network_id}`);
  }
  const detail = parts.length > 0 ? ` (${parts.join(", ")})` : "";
  return `Confirmed '${action}'${detail}. Proceed with any remaining steps from my previous request, or briefly confirm completion if done.`;
}

function parseSystemActionBubble(content: string): { title: string; detail: string; failed: boolean } | null {
  const trimmed = (content || "").trim();
  const okMatch = trimmed.match(/^(?:Accepted|Confirmed)\s+'([^']+)'\s*\(([^)]*(?:\{[\s\S]*\})?[^)]*)\)/);
  if (okMatch) {
    const actionKey = okMatch[1];
    const rawDetail = okMatch[2].trim();
    const title = ACTION_META[actionKey]?.title || actionKey.replace(/_/g, " ");
    if (rawDetail.startsWith("result:")) {
      try {
        const parsed = JSON.parse(rawDetail.slice("result:".length).trim()) as Record<string, unknown>;
        const summary: string[] = [];
        if (parsed.rows_downloaded) summary.push(`${Number(parsed.rows_downloaded).toLocaleString()} rows`);
        if (parsed.records_out !== undefined) summary.push(`${Number(parsed.records_out).toLocaleString()} kept`);
        if (parsed.token_count) summary.push(`${Number(parsed.token_count).toLocaleString()} tokens`);
        if (parsed.dataset_id) summary.push(String(parsed.dataset_id));
        return { title, detail: summary.join(" · "), failed: false };
      } catch {
        return { title, detail: "Completed", failed: false };
      }
    }
    return { title, detail: rawDetail.replace(/,\s*/g, " · "), failed: false };
  }
  const failMatch = trimmed.match(/^(?:The\s+)?(?:Action\s+)?'([^']+)'\s+(?:action\s+)?failed(?:\s+with\s+error)?:\s*([^.\n]+)/i);
  if (failMatch) {
    const actionKey = failMatch[1];
    const title = ACTION_META[actionKey]?.title || actionKey.replace(/_/g, " ");
    return { title: `${title} failed`, detail: failMatch[2].trim(), failed: true };
  }
  return null;
}

const ProposalCard: React.FC<{
  proposal: AgentPendingAction;
  busy: boolean;
  progress?: AgentActionProgress;
  onConfirm: () => void;
  onReject: () => void;
}> = ({ proposal, busy, progress, onConfirm, onReject }) => {
  const isPending = proposal.status === "pending";
  const isFailed = proposal.status === "failed";
  const isConfirmed = proposal.status === "confirmed";
  const meta = ACTION_META[proposal.action] || {
    title: proposal.action.replace(/_/g, " "),
    acceptLabel: "Accept",
    tone: "accent" as const,
    icon: "default" as const,
  };
  const errorText = isFailed
    ? String((proposal.result as Record<string, unknown> | null)?.error || "Action failed.")
    : null;
  const paramEntries = Object.entries(proposal.params || {}).filter(
    ([, v]) => v !== null && v !== undefined && v !== "",
  );

  const IconEl =
    meta.icon === "download"
      ? Download
      : meta.icon === "clean" || meta.icon === "tokenize"
        ? Sparkles
        : meta.icon === "train"
          ? Play
          : meta.icon === "delete"
            ? Trash2
            : Database;

  return (
    <div
      className={cn(
        "w-full rounded-2xl border overflow-hidden text-[12px] transition-colors",
        isFailed
          ? "bg-red-500/[0.06] border-red-500/35"
          : isConfirmed
            ? "bg-emerald-500/[0.05] border-emerald-500/30"
            : meta.tone === "danger"
              ? "bg-[var(--bg-elevated)] border-red-500/35"
              : "bg-[var(--bg-elevated)] border-[var(--border-strong)]",
      )}
    >
      <div className="px-3.5 py-2.5 flex items-center justify-between gap-2 border-b border-[var(--border-subtle)] bg-[var(--bg-secondary)]/60">
        <div className="flex items-center gap-2 min-w-0">
          <span
            className={cn(
              "w-6 h-6 rounded-lg flex items-center justify-center shrink-0",
              isFailed || meta.tone === "danger"
                ? "bg-red-500/15 text-red-400"
                : isConfirmed
                  ? "bg-emerald-500/15 text-emerald-400"
                  : "bg-[var(--accent-subtle)] text-[var(--accent)]",
            )}
          >
            <IconEl className="w-3.5 h-3.5" />
          </span>
          <span className="font-semibold text-[var(--text-primary)] truncate">{meta.title}</span>
        </div>

        {!isPending && (
          <span
            className={cn(
              "inline-flex items-center gap-1 text-[10.5px] px-2 py-0.5 rounded-full font-medium shrink-0",
              isConfirmed
                ? "bg-emerald-500/15 text-emerald-400"
                : isFailed
                  ? "bg-red-500/15 text-red-400"
                  : "bg-[var(--bg-secondary)] text-[var(--text-muted)]",
            )}
          >
            {isConfirmed ? (
              <CheckCircle2 className="w-3 h-3" />
            ) : (
              <XCircle className="w-3 h-3" />
            )}
            {isConfirmed ? "Done" : isFailed ? "Failed" : "Declined"}
          </span>
        )}
      </div>

      <div className="px-3.5 py-2.5 space-y-2.5">
        {proposal.reason && (
          <p className="text-[var(--text-secondary)] leading-relaxed">{proposal.reason}</p>
        )}

        {paramEntries.length > 0 && (
          <div className="rounded-xl bg-[var(--bg-base)]/80 border border-[var(--border-subtle)] divide-y divide-[var(--border-subtle)]">
            {paramEntries.map(([k, v]) => (
              <div key={k} className="px-2.5 py-1.5 flex items-center justify-between gap-3 text-[11.5px]">
                <span className="text-[var(--text-muted)] capitalize shrink-0">{formatParamLabel(k)}</span>
                <span className="font-mono text-[var(--text-primary)] truncate text-right" title={String(v)}>
                  {typeof v === "object" ? JSON.stringify(v) : String(v)}
                </span>
              </div>
            ))}
          </div>
        )}

        {errorText && (
          <div className="px-2.5 py-2 rounded-xl bg-red-500/10 border border-red-500/30 text-[11.5px] text-red-300 flex items-start gap-2">
            <AlertTriangle className="w-3.5 h-3.5 shrink-0 mt-0.5 text-red-400" />
            <span className="break-words">{errorText}</span>
          </div>
        )}

        {busy && progress && (
          <div className="rounded-xl bg-[var(--bg-base)]/90 border border-[var(--border-subtle)] px-2.5 py-2 space-y-1.5">
            <div className="flex items-center justify-between gap-2 text-[11px]">
              <span className="flex items-center gap-1.5 text-[var(--text-primary)] font-medium truncate">
                <Loader2 className="w-3 h-3 animate-spin text-[var(--accent)] shrink-0" />
                <span className="truncate">{progress.message || "Working…"}</span>
              </span>
              <span className="font-mono text-[10.5px] text-[var(--text-muted)] shrink-0">
                {Math.round(progress.pct || 0)}%
              </span>
            </div>
            <div className="h-1.5 rounded-full bg-[var(--bg-secondary)] overflow-hidden">
              <div
                className="h-full bg-[var(--accent)] transition-all duration-200"
                style={{ width: `${Math.min(100, Math.max(4, progress.pct || 4))}%` }}
              />
            </div>
          </div>
        )}

        {isPending && (
          <div className="flex items-center justify-end gap-2 pt-0.5">
            <button
              type="button"
              disabled={busy}
              onClick={onReject}
              className="px-3 py-1.5 rounded-xl border border-[var(--border-default)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-hover)] text-[11.5px] font-medium transition-colors disabled:opacity-45"
            >
              Decline
            </button>
            <button
              type="button"
              disabled={busy}
              onClick={onConfirm}
              className={cn(
                "px-3.5 py-1.5 rounded-xl font-semibold text-[11.5px] flex items-center gap-1.5 transition-opacity disabled:opacity-60",
                meta.tone === "danger"
                  ? "bg-red-500 text-white hover:bg-red-400"
                  : meta.tone === "amber"
                    ? "bg-amber-500 text-black hover:bg-amber-400"
                    : "bg-[var(--accent)] text-black hover:opacity-90",
              )}
            >
              {busy ? (
                <>
                  <Loader2 className="w-3.5 h-3.5 animate-spin" />
                  Running…
                </>
              ) : (
                <>
                  <CheckCircle2 className="w-3.5 h-3.5" />
                  {meta.acceptLabel}
                </>
              )}
            </button>
          </div>
        )}
      </div>
    </div>
  );
};

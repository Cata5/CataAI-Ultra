"use client";

import React, { useState, useEffect, useRef } from "react";
import { usePathname } from "next/navigation";
import {
  Search,
  Bell,
  Cpu,
  Briefcase,
  ChevronDown,
  Sun,
  Moon,
  Plus,
  X,
  Trash2,
  Bot,
} from "lucide-react";
import { useAgentContext } from "@/features/agent/AgentContext";
import { ConfirmDialog } from "@/components/ui/ConfirmDialog";
import { StatusIndicator } from "@/components/ui/StatusIndicator";
import { CommandPalette } from "@/components/ui/CommandPalette";
import { SetupWizardModal } from "@/components/onboarding/SetupWizardModal";
import { useWebSocket } from "@/hooks/useWebSocket";
import { useHardwareTelemetry } from "@/hooks/useHardwareTelemetry";
import { useSystemStatus } from "@/hooks/useSystemStatus";
import { useAlertsPreferences } from "@/components/system/AlertsProvider";
import { api } from "@/services/api";

const TITLES: Record<string, { section: string; title: string }> = {
  "/": { section: "Workspace", title: "Overview" },
  "/models": { section: "Workspace", title: "Models" },
  "/academy": { section: "Learn", title: "Academy" },
  "/playbook": { section: "Learn", title: "Training Playbook" },
  "/studio": { section: "Development", title: "Network Studio" },
  "/datasets": { section: "Development", title: "Datasets" },
  "/training": { section: "Development", title: "Training" },
  "/evaluation": { section: "Development", title: "Evaluation" },
  "/runs": { section: "Management", title: "Experiments" },
  "/checkpoints": { section: "Management", title: "Checkpoints" },
  "/analytics": { section: "Management", title: "Analytics" },
  "/logs": { section: "Management", title: "Logs" },
  "/hardware": { section: "System", title: "Hardware Telemetry" },
  "/settings": { section: "System", title: "Settings" },
};

export const Topbar: React.FC = () => {
  const pathname = usePathname();
  const [isCommandOpen, setIsCommandOpen] = useState(false);
  const [isWizardOpen, setIsWizardOpen] = useState(false);
  const [showAlertsDropdown, setShowAlertsDropdown] = useState(false);
  const [showWorkspaceDropdown, setShowWorkspaceDropdown] = useState(false);
  const [workspaces, setWorkspaces] = useState<any[]>([]);
  const [activeWorkspace, setActiveWorkspace] = useState<any>(null);
  const [theme, setTheme] = useState<"dark" | "light">("dark");
  const [showCreateWsModal, setShowCreateWsModal] = useState(false);
  const [newWsName, setNewWsName] = useState("");
  const [isCreatingWs, setIsCreatingWs] = useState(false);
  const [workspaceToDelete, setWorkspaceToDelete] = useState<{ id: string; name: string } | null>(null);
  const [isDeletingWs, setIsDeletingWs] = useState(false);
  const [persistedAlerts, setPersistedAlerts] = useState<any[]>([]);
  const alertsRef = useRef<HTMLDivElement>(null);
  const workspaceRef = useRef<HTMLDivElement>(null);

  const { isConnected, currentState, recentAlerts } = useWebSocket();
  const { muted: alertsMuted, setMuted: setAlertsMuted } = useAlertsPreferences();
  const { status } = useSystemStatus(4000);
  const { telemetry } = useHardwareTelemetry(3000);
  const { isOpen: isAgentOpen, toggleOpen: toggleAgentOpen } = useAgentContext();

  // The WebSocket only keeps alerts received while this page is open. Hydrate
  // the bell from SQLite so it agrees with Settings (which reads /api/alerts).
  useEffect(() => {
    let active = true;
    const loadAlerts = () => {
      api
        .getAlerts(undefined, 50)
        .then((alerts) => {
          if (active && Array.isArray(alerts)) setPersistedAlerts(alerts);
        })
        .catch(() => {});
    };
    loadAlerts();
    const timer = window.setInterval(loadAlerts, 15000);
    return () => {
      active = false;
      window.clearInterval(timer);
    };
  }, []);

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k") {
        event.preventDefault();
        setIsCommandOpen((open) => !open);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  useEffect(() => {
    if (!showAlertsDropdown && !showWorkspaceDropdown) return;
    const onPointerDown = (event: MouseEvent) => {
      const target = event.target as Node;
      if (showAlertsDropdown && !alertsRef.current?.contains(target)) {
        setShowAlertsDropdown(false);
      }
      if (showWorkspaceDropdown && !workspaceRef.current?.contains(target)) {
        setShowWorkspaceDropdown(false);
      }
    };
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        setShowAlertsDropdown(false);
        setShowWorkspaceDropdown(false);
      }
    };
    document.addEventListener("mousedown", onPointerDown);
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("mousedown", onPointerDown);
      document.removeEventListener("keydown", onKeyDown);
    };
  }, [showAlertsDropdown, showWorkspaceDropdown]);

  const mergedAlerts = React.useMemo(() => {
    const seen = new Set<string>();
    return [...recentAlerts, ...persistedAlerts].filter((alert) => {
      const key =
        alert.id !== undefined && alert.id !== null
          ? `id:${alert.id}`
          : `msg:${alert.timestamp ?? alert.created_at ?? ""}:${alert.message ?? ""}`;
      if (seen.has(key)) return false;
      seen.add(key);
      return true;
    });
  }, [recentAlerts, persistedAlerts]);

  useEffect(() => {
    const applySaved = () => {
      const saved = localStorage.getItem("llm_maker_theme") as "dark" | "light" | null;
      const resolved = saved === "light" ? "light" : "dark";
      setTheme(resolved);
      document.documentElement.setAttribute("data-theme", resolved);
    };
    applySaved();
    window.addEventListener("nf-theme-change", applySaved);
    return () => window.removeEventListener("nf-theme-change", applySaved);
  }, []);

  const toggleTheme = () => {
    const next = theme === "dark" ? "light" : "dark";
    setTheme(next);
    localStorage.setItem("llm_maker_theme", next);
    document.documentElement.setAttribute("data-theme", next);
    window.dispatchEvent(new Event("nf-theme-change"));
  };

  // Fetch workspaces
  const fetchWorkspaces = () => {
    api.listWorkspaces()
      .then((data) => {
        if (Array.isArray(data)) setWorkspaces(data);
      })
      .catch(() => {});
    api.getActiveWorkspace()
      .then((data) => {
        if (data && data.id) setActiveWorkspace(data);
      })
      .catch(() => {});
  };

  useEffect(() => {
    fetchWorkspaces();
  }, [isWizardOpen]);

  const handleSwitchWorkspace = async (id: string) => {
    try {
      await api.setActiveWorkspace(id);
      fetchWorkspaces();
      setShowWorkspaceDropdown(false);
      window.location.reload();
    } catch {}
  };

  const handleCreateWorkspace = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newWsName.trim() || isCreatingWs) return;
    setIsCreatingWs(true);
    try {
      const data = await api.createWorkspace(newWsName.trim());
      if (data && data.id) {
        await handleSwitchWorkspace(data.id);
        setShowCreateWsModal(false);
        setNewWsName("");
      }
    } catch (err: any) {
      alert(`Workspace creation failed: ${err.message}`);
    } finally {
      setIsCreatingWs(false);
    }
  };

  const handleDeleteWorkspace = async () => {
    if (!workspaceToDelete || isDeletingWs) return;
    setIsDeletingWs(true);
    try {
      await api.deleteWorkspace(workspaceToDelete.id);
      const wasActive = activeWorkspace?.id === workspaceToDelete.id;
      setWorkspaceToDelete(null);
      await fetchWorkspaces();
      if (wasActive) {
        window.location.reload();
      }
    } catch (err: any) {
      alert(`Workspace deletion failed: ${err.message}`);
    } finally {
      setIsDeletingWs(false);
    }
  };

  const navMeta = TITLES[pathname] || { section: "Workspace", title: "Overview" };
  const effectiveState = status?.state || currentState || "IDLE";
  const activeStep = status?.latest_metrics?.step ?? 0;
  const activeLoss = status?.latest_metrics?.loss;
  const isTrainingLive = effectiveState === "RUNNING" || effectiveState === "PAUSED";

  return (
    <>
      <header className="h-14 min-h-[56px] border-b border-[var(--border-default)] bg-[var(--bg-sidebar)] px-5 flex items-center justify-between gap-4 select-none z-20">
        {/* Left: Page Title */}
        <div className="flex items-center gap-2 min-w-0">
          <span className="hidden lg:inline text-[13px] text-[var(--text-muted)]">
            {navMeta.section}
          </span>
          <span className="hidden lg:inline text-[var(--border-strong)]">/</span>
          <h1 className="text-[15px] font-semibold text-[var(--text-primary)] tracking-tight truncate">
            {navMeta.title}
          </h1>
        </div>

        {/* Center: Search / Command Palette Trigger */}
        <button
          onClick={() => setIsCommandOpen(true)}
          className="hidden md:flex items-center gap-2.5 px-3.5 h-9 rounded-full bg-[var(--bg-secondary)] border border-[var(--border-default)] text-[var(--text-muted)] hover:border-[var(--border-strong)] hover:text-[var(--text-secondary)] transition-colors text-[13px] w-72 lg:w-80 justify-between"
        >
          <span className="flex items-center gap-2 truncate">
            <Search className="w-3.5 h-3.5 shrink-0" />
            <span className="truncate">Search commands, models...</span>
          </span>
          <kbd className="px-1.5 py-0.5 rounded-md bg-[var(--bg-elevated)] text-[11px] font-mono text-[var(--text-secondary)] border border-[var(--border-subtle)]">
            Ctrl+K
          </kbd>
        </button>

        {/* Right: Consolidated Live Run + Hardware Telemetry & Actions */}
        <div className="flex items-center gap-2">
          {/* Consolidated Run State + Step/Loss + GPU Pill (replaces bottom StatusBar) */}
          <div className="flex items-center gap-2.5 px-3 h-9 rounded-full bg-[var(--bg-secondary)] border border-[var(--border-default)] text-[12.5px]">
            <StatusIndicator state={effectiveState} size="sm" />
            {isTrainingLive && activeStep > 0 && (
              <>
                <span className="text-[var(--border-strong)]">·</span>
                <span className="font-mono text-[12px] text-[var(--text-primary)] tabular-nums">
                  Step {activeStep.toLocaleString()}
                  {activeLoss != null ? ` · ${Number(activeLoss).toFixed(3)}` : ""}
                </span>
              </>
            )}
            {telemetry && (
              <>
                <span className="hidden sm:inline text-[var(--border-strong)]">|</span>
                <span className="hidden sm:inline-flex items-center gap-1.5 font-mono text-[12px] text-[var(--text-secondary)] tabular-nums">
                  <Cpu className="w-3.5 h-3.5 text-[var(--text-muted)]" />
                  <span className="text-[var(--text-primary)] font-medium">
                    {telemetry.gpu_utilization_pct != null || telemetry.gpu_util_percent != null
                      ? `${Math.round(telemetry.gpu_utilization_pct ?? telemetry.gpu_util_percent ?? 0)}%`
                      : telemetry.cuda_available === false
                      ? `CPU${telemetry.cpu_threads ? ` ${telemetry.cpu_threads}T` : ""}`
                      : "—"}
                  </span>
                  {telemetry.total_vram_mb != null && (
                    <span className="text-[var(--text-muted)]">
                      {Math.round(telemetry.used_vram_mb ?? 0)}/{Math.round(telemetry.total_vram_mb)} MB
                    </span>
                  )}
                </span>
              </>
            )}
            <span
              className="w-2 h-2 rounded-full shrink-0"
              style={{ backgroundColor: isConnected ? "var(--status-success)" : "var(--status-error)" }}
              title={isConnected ? "Telemetry stream connected" : "Telemetry stream disconnected"}
            />
          </div>

          {/* Alerts Bell */}
          <div className="relative" ref={alertsRef}>
            <button
              type="button"
              onClick={() => {
                setShowAlertsDropdown((open) => !open);
                setShowWorkspaceDropdown(false);
              }}
              className="p-1 rounded bg-[#1B1B1B] border border-[#333333] hover:border-[#404040] text-[#A3A3A3] hover:text-[#F2F2F2] transition-colors relative"
              title="Recent Alerts"
              aria-label={`Recent alerts (${mergedAlerts.length})`}
              aria-expanded={showAlertsDropdown}
              aria-haspopup="dialog"
            >
              <Bell className="w-3.5 h-3.5" />
              {mergedAlerts.length > 0 && (
                <span className="absolute -top-0.5 -right-0.5 w-1.5 h-1.5 rounded-full bg-[#facc15]" />
              )}
            </button>

            {showAlertsDropdown && (
              <div
                role="dialog"
                aria-label="Recent alerts"
                className="absolute right-0 mt-1.5 w-72 bg-[#202020] border border-[#333333] rounded shadow-lg p-2.5 z-50"
              >
                <div className="flex justify-between items-center pb-1.5 border-b border-[#262626] text-xs font-mono">
                  <span className="font-medium text-[#F2F2F2]">ALERTS</span>
                  <span className="text-[#737373] text-[10px]">{mergedAlerts.length} events</span>
                </div>
                <div className="max-h-56 overflow-y-auto space-y-1 mt-1.5">
                  {mergedAlerts.length === 0 ? (
                    <div className="p-2 text-center text-xs text-[#737373]">
                      No system alerts.
                    </div>
                  ) : (
                    mergedAlerts.slice(0, 8).map((alert, idx) => (
                      <div
                        key={idx}
                        className="p-1.5 rounded bg-[#1B1B1B] border border-[#262626] text-[11px] font-mono flex flex-col gap-0.5"
                      >
                        <div className="flex justify-between items-center">
                          <span
                            className={
                              alert.level === "CRITICAL" || alert.level === "ERROR"
                                ? "text-[#f87171] font-semibold"
                                : alert.level === "WARNING"
                                ? "text-[#facc15] font-semibold"
                                : "text-[#A3A3A3] font-semibold"
                            }
                          >
                            [{alert.level}] {alert.category}
                          </span>
                          {alert.step !== undefined && (
                            <span className="text-[#737373] text-[10px]">
                              Step {alert.step}
                            </span>
                          )}
                        </div>
                        <span className="text-[#A3A3A3]">{alert.message}</span>
                      </div>
                    ))
                  )}
                </div>
                <div className="flex items-center justify-between border-t border-[#262626] mt-1.5 pt-1.5">
                  <span className="text-[10px] text-[#737373]">New warning sound</span>
                  <button
                    type="button"
                    onClick={() => setAlertsMuted(!alertsMuted)}
                    className="text-[10px] px-1.5 py-0.5 rounded border border-[#333333] text-[#A3A3A3] hover:text-[#F2F2F2]"
                  >
                    {alertsMuted ? "Muted" : "On"}
                  </button>
                </div>
              </div>
            )}
          </div>

          {/* Workspace Switcher */}
          <div className="relative hidden md:block" ref={workspaceRef}>
            <button
              onClick={() => {
                setShowWorkspaceDropdown((open) => !open);
                setShowAlertsDropdown(false);
              }}
              className="flex items-center gap-1.5 px-2 py-0.5 rounded bg-[#1B1B1B] border border-[#333333] hover:border-[#404040] text-[#A3A3A3] text-xs transition-colors"
              title="Active Workspace"
            >
              <Briefcase className="w-3 h-3 text-[#737373]" />
              <span className="max-w-[80px] truncate text-[#F2F2F2] font-medium">
                {activeWorkspace?.name || "Default"}
              </span>
              <ChevronDown className="w-3 h-3 text-[#737373]" />
            </button>

            {showWorkspaceDropdown && (
              <div className="absolute right-0 mt-1.5 w-48 bg-[#202020] border border-[#333333] rounded shadow-lg p-1.5 z-50">
                <div className="px-2 py-1 text-[10px] font-mono text-[#737373] border-b border-[#262626]">
                  WORKSPACES
                </div>
                <div className="max-h-48 overflow-y-auto space-y-0.5 mt-1 text-xs">
                  {workspaces.map((ws) => (
                    <div
                      key={ws.id}
                      className={`group w-full px-2 py-1 rounded flex items-center justify-between transition-colors ${
                        activeWorkspace?.id === ws.id
                          ? "bg-[#262626] text-[#F2F2F2] font-medium"
                          : "text-[#A3A3A3] hover:bg-[#262626] hover:text-[#F2F2F2]"
                      }`}
                    >
                      <button
                        type="button"
                        onClick={() => handleSwitchWorkspace(ws.id)}
                        className="truncate flex-1 text-left flex items-center gap-1.5"
                      >
                        <span className="truncate">{ws.name}</span>
                        {activeWorkspace?.id === ws.id && (
                          <span className="w-1.5 h-1.5 rounded-full bg-[#D4D4D4] shrink-0" />
                        )}
                      </button>
                      {ws.id !== "default" && (
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation();
                            setShowWorkspaceDropdown(false);
                            setWorkspaceToDelete({ id: ws.id, name: ws.name });
                          }}
                          className="opacity-0 group-hover:opacity-100 p-0.5 text-[#737373] hover:text-[#f87171] transition-all ml-1.5 shrink-0"
                          title={`Delete workspace ${ws.name}`}
                          aria-label={`Delete workspace ${ws.name}`}
                        >
                          <Trash2 className="w-3 h-3" />
                        </button>
                      )}
                    </div>
                  ))}
                </div>

                <button
                  type="button"
                  onClick={() => {
                    setShowWorkspaceDropdown(false);
                    setShowCreateWsModal(true);
                  }}
                  className="w-full mt-1.5 pt-1.5 border-t border-[#262626] text-left px-2 py-1 rounded flex items-center gap-1.5 text-xs text-[#A3A3A3] hover:bg-[#262626] hover:text-[#F2F2F2] transition-colors"
                >
                  <Plus className="w-3.5 h-3.5 text-[#D4D4D4]" />
                  <span>New Workspace...</span>
                </button>
              </div>
            )}
          </div>

          {/* AI Assistant Drawer Toggle */}
          <button
            type="button"
            onClick={toggleAgentOpen}
            className={`h-9 px-3 flex items-center gap-1.5 rounded-full border text-[12.5px] font-medium transition-colors ${
              isAgentOpen
                ? "bg-[var(--bg-elevated)] border-[var(--accent)] text-[var(--text-primary)]"
                : "bg-[var(--bg-secondary)] border-[var(--border-default)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:border-[var(--border-strong)]"
            }`}
            title="Toggle Local AI Assistant (Ctrl+I)"
            aria-label="Toggle AI Assistant"
          >
            <Bot className="w-4 h-4 text-[var(--accent)]" />
            <span className="hidden sm:inline">Assistant</span>
          </button>

          {/* White / Dark Theme Switch */}
          <button
            type="button"
            onClick={toggleTheme}
            className="h-9 w-9 flex items-center justify-center rounded-full bg-[var(--bg-secondary)] border border-[var(--border-default)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:border-[var(--border-strong)] transition-colors"
            title={theme === "dark" ? "Switch to Clean White Theme" : "Switch to Dark Graphite Theme"}
            aria-label="Toggle theme"
          >
            {theme === "dark" ? (
              <Sun className="w-4 h-4" />
            ) : (
              <Moon className="w-4 h-4" />
            )}
          </button>
        </div>
      </header>

      {/* Create Workspace Modal */}
      {showCreateWsModal && (
        <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/60 backdrop-blur-sm font-mono text-xs">
          <div
            role="dialog"
            aria-modal="true"
            aria-labelledby="create-workspace-title"
            className="bg-[#202020] border border-[#333333] rounded-lg w-full max-w-sm p-4 shadow-xl"
          >
            <div className="flex items-center justify-between pb-2 mb-3 border-b border-[#262626]">
              <div id="create-workspace-title" className="flex items-center gap-1.5 font-semibold text-[#F2F2F2] uppercase">
                <Briefcase className="w-4 h-4 text-[#A3A3A3]" />
                <span>Create Isolated Workspace</span>
              </div>
              <button
                type="button"
                onClick={() => setShowCreateWsModal(false)}
                aria-label="Close create workspace dialog"
                className="text-[#737373] hover:text-[#F2F2F2]"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <form onSubmit={handleCreateWorkspace} className="space-y-3">
              <div>
                <label htmlFor="new-workspace-name" className="text-[10px] text-[#737373] uppercase font-medium block mb-1">
                  Workspace Name
                </label>
                <input
                  id="new-workspace-name"
                  type="text"
                  required
                  autoFocus
                  placeholder="e.g. Experiment_A, Romanian_SFT"
                  value={newWsName}
                  onChange={(e) => setNewWsName(e.target.value)}
                  className="input w-full"
                />
                <span className="text-[10px] text-[#737373] mt-1 block">
                  Isolated environment with zero shared datasets or custom models.
                </span>
              </div>

              <div className="flex justify-end gap-2 pt-2 border-t border-[#262626]">
                <button
                  type="button"
                  onClick={() => setShowCreateWsModal(false)}
                  className="btn btn-secondary btn-sm"
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  disabled={!newWsName.trim() || isCreatingWs}
                  className="btn btn-primary btn-sm flex items-center gap-1"
                >
                  <Plus className="w-3 h-3" />
                  <span>{isCreatingWs ? "Creating..." : "Create & Switch"}</span>
                </button>
              </div>
            </form>
          </div>
        </div>
      )}

      {/* Confirm Delete Workspace Dialog */}
      <ConfirmDialog
        isOpen={workspaceToDelete !== null}
        title={`Delete workspace "${workspaceToDelete?.name}"?`}
        message={`This will permanently remove workspace "${workspaceToDelete?.name}" along with all of its isolated runs, datasets, models, and checkpoints. This action cannot be undone.`}
        confirmLabel="Delete workspace"
        cancelLabel="Cancel"
        variant="danger"
        loading={isDeletingWs}
        onConfirm={handleDeleteWorkspace}
        onCancel={() => setWorkspaceToDelete(null)}
      />

      <CommandPalette isOpen={isCommandOpen} onClose={() => setIsCommandOpen(false)} />
      <SetupWizardModal isOpen={isWizardOpen} onClose={() => setIsWizardOpen(false)} />
    </>
  );
};

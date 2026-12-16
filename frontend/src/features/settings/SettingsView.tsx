"use client";

import React, { useState, useEffect } from "react";
import { api, isTauri } from "@/services/api";
import { StorageInfo } from "@/types/api";
import { Button } from "@/components/ui/Button";
import { InlineAlert } from "@/components/ui/InlineAlert";
import { NumberField } from "@/components/ui/NumberField";
import {
  Settings,
  Cpu,
  Save,
  CheckCircle2,
  Shield,
  HardDrive,
  FolderOpen,
  Send,
  Radio,
  Check,
  AlertCircle,
  Download,
  Upload,
  RefreshCw,
  RotateCcw,
} from "lucide-react";
import {
  checkForUpdate,
  downloadPendingUpdate,
  getAppVersion,
  installPendingUpdate,
  updateErrorMessage,
  type AvailableUpdate,
  type UpdateDownloadProgress,
} from "@/services/updater";

type UpdatePhase =
  | "idle"
  | "checking"
  | "current"
  | "available"
  | "downloading"
  | "ready"
  | "installing"
  | "error";

const ACTIVE_RUN_STATES = new Set(["STARTING", "RUNNING", "PAUSED", "STOPPING"]);

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function formatReleaseDate(value?: string): string | null {
  if (!value) return null;
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return null;
  return date.toLocaleDateString(undefined, { year: "numeric", month: "short", day: "numeric" });
}

export const SettingsView: React.FC = () => {
  const [settings, setSettings] = useState<Record<string, any>>({
    theme: "minimal-dark-grayscale",
    density: "compact",
    gpu_poll_interval_ms: 2000,
    vram_ceiling_mb: 5000,
    temp_threshold_c: 80,
    max_checkpoints_kept: 4,
    default_micro_batch_size: 4,
    default_seq_len: 256,
    checkpoints_dir: "",
  });

  const [storage, setStorage] = useState<StorageInfo | null>(null);
  const [secretDrafts, setSecretDrafts] = useState({
    discord_webhook_url: "",
    telegram_bot_token: "",
  });
  const [secretsConfigured, setSecretsConfigured] = useState({
    discord_webhook_url: false,
    telegram_bot_token: false,
  });
  const [activeWorkspaceId, setActiveWorkspaceId] = useState("default");
  const [isExporting, setIsExporting] = useState(false);
  const [isImporting, setIsImporting] = useState(false);
  const [isSaving, setIsSaving] = useState(false);
  const [feedback, setFeedback] = useState<string | null>(null);
  const [feedbackError, setFeedbackError] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [isTestingWebhook, setIsTestingWebhook] = useState(false);
  const [testResult, setTestResult] = useState<{
    discord: boolean;
    telegram: boolean;
    errors: string[];
  } | null>(null);
  const [appVersion, setAppVersion] = useState<string>("");
  const [updateInfo, setUpdateInfo] = useState<AvailableUpdate | null>(null);
  const [updatePhase, setUpdatePhase] = useState<UpdatePhase>("idle");
  const [updateError, setUpdateError] = useState<string | null>(null);
  const [downloadProgress, setDownloadProgress] = useState<UpdateDownloadProgress | null>(null);

  const fetchSettingsAndAlerts = async () => {
    try {
      const [s, ws, storageInfo] = await Promise.all([
        api.getSettings(),
        api.getActiveWorkspace().catch(() => null),
        api.getStorageInfo().catch(() => null),
      ]);
      setStorage(storageInfo);
      if (ws?.id) setActiveWorkspaceId(ws.id);
      if (s && Object.keys(s).length > 0) {
        setSecretsConfigured({
          discord_webhook_url: Boolean(s.discord_webhook_url_configured),
          telegram_bot_token: Boolean(s.telegram_bot_token_configured),
        });
        const { discord_webhook_url, telegram_bot_token, ...safeSettings } = s;
        setSettings((prev) => ({ ...prev, ...safeSettings }));
      }
      setLoadError(null);
    } catch (e: any) {
      console.error(e);
      setLoadError(e?.message || String(e));
    }
  };

  useEffect(() => {
    fetchSettingsAndAlerts();
  }, []);

  useEffect(() => {
    if (!isTauri()) return;
    let cancelled = false;
    getAppVersion()
      .then((version) => {
        if (!cancelled && version) setAppVersion(version);
      })
      .catch(() => undefined);
    return () => {
      cancelled = true;
    };
  }, []);

  const secretPayload = () => {
    const payload: Record<string, string> = {};
    if (secretDrafts.discord_webhook_url) {
      payload.discord_webhook_url = secretDrafts.discord_webhook_url;
    }
    if (secretDrafts.telegram_bot_token) {
      payload.telegram_bot_token = secretDrafts.telegram_bot_token;
    }
    return payload;
  };

  const handleClearSecret = async (field: "discord_webhook_url" | "telegram_bot_token") => {
    try {
      await api.saveSettings({ [field]: "" });
      setSecretsConfigured((prev) => ({ ...prev, [field]: false }));
      setSecretDrafts((prev) => ({ ...prev, [field]: "" }));
      setFeedbackError(false);
      setFeedback("Stored credential removed.");
    } catch (e: any) {
      setFeedbackError(true);
      setFeedback(`Could not clear credential: ${e.message}`);
    }
  };

  const handleOpenFolder = async (path?: string) => {
    if (!path) return;
    try {
      await api.openDirectory(path);
    } catch (e: any) {
      setFeedbackError(true);
      setFeedback(`Could not open folder: ${e?.message || e}`);
    }
  };

  const handleExportWorkspace = async () => {
    setIsExporting(true);
    try {
      const blob = await api.exportWorkspaceArchive(activeWorkspaceId);
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = `${activeWorkspaceId}-workspace.zip`;
      document.body.appendChild(link);
      link.click();
      link.remove();
      URL.revokeObjectURL(url);
      setFeedbackError(false);
      setFeedback("Workspace archive downloaded (manifest + checksums included).");
    } catch (e: any) {
      setFeedbackError(true);
      setFeedback(`Export failed: ${e.message}`);
    } finally {
      setIsExporting(false);
    }
  };

  const handleImportWorkspace = async (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file) return;
    setIsImporting(true);
    try {
      const res = await api.importWorkspaceArchive(file);
      setFeedbackError(false);
      setFeedback(
        `Imported workspace '${res.workspace?.name}' with ${res.runs_imported} runs and ${res.files_imported} files.`,
      );
    } catch (e: any) {
      setFeedbackError(true);
      setFeedback(`Import failed: ${e.message}`);
    } finally {
      setIsImporting(false);
    }
  };

  const handleTestNotification = async () => {
    setIsTestingWebhook(true);
    setTestResult(null);
    try {
      await api.saveSettings({ ...settings, ...secretPayload() });
      setSecretsConfigured((prev) => ({
        discord_webhook_url: prev.discord_webhook_url || Boolean(secretDrafts.discord_webhook_url),
        telegram_bot_token: prev.telegram_bot_token || Boolean(secretDrafts.telegram_bot_token),
      }));
      setFeedback("Settings saved to database.");
      setTimeout(() => setFeedback(null), 3000);

      const res = await api.testNotification({
        ...secretPayload(),
        discord_mention: settings.discord_mention,
        telegram_chat_id: settings.telegram_chat_id,
      });
      setTestResult(res);
    } catch (e: any) {
      setTestResult({
        discord: false,
        telegram: false,
        errors: [e?.message || "Test dispatch failed"],
      });
    } finally {
      setIsTestingWebhook(false);
    }
  };

  const handleCheckForUpdates = async () => {
  setUpdateError(null);
  setUpdateInfo(null);
  setDownloadProgress(null);
  setUpdatePhase("checking");
  try {
    const info = await checkForUpdate();
    if (info) {
      setUpdateInfo(info);
      setUpdatePhase("available");
    } else {
      setUpdatePhase("current");
    }
  } catch (error) {
    setUpdateError(updateErrorMessage(error));
    setUpdatePhase("error");
  }
};

const handleDownloadUpdate = async () => {
  if (!updateInfo) return;
  setUpdateError(null);
  setDownloadProgress({ downloaded: 0, total: null, percent: null, finished: false });
  setUpdatePhase("downloading");
  try {
    await downloadPendingUpdate(setDownloadProgress);
    setUpdatePhase("ready");
  } catch (error) {
    setUpdateError(updateErrorMessage(error));
    setUpdatePhase("error");
  }
};

const handleInstallUpdate = async () => {
  if (!updateInfo || updatePhase !== "ready") return;
  setUpdateError(null);
  setUpdatePhase("installing");
  try {
    const status = await api.getSystemStatus();
    if (ACTIVE_RUN_STATES.has(status.state)) {
      setUpdatePhase("ready");
      setUpdateError("Stop the active training run before installing an update. The installer will replace the worker and restart the app.");
      return;
    }
  } catch {
    setUpdatePhase("ready");
    setUpdateError("Could not verify that training is stopped. Stop any active run and try again.");
    return;
  }

  try {
    await installPendingUpdate();
  } catch (error) {
    setUpdateError(updateErrorMessage(error));
    setUpdatePhase("error");
  }
};

const releaseDate = formatReleaseDate(updateInfo?.date);
const isBusy = updatePhase === "checking" || updatePhase === "downloading" || updatePhase === "installing";

const handleSave = async () => {
    setIsSaving(true);
    try {
      await api.saveSettings({ ...settings, ...secretPayload() });
      setSecretsConfigured((prev) => ({
        discord_webhook_url: prev.discord_webhook_url || Boolean(secretDrafts.discord_webhook_url),
        telegram_bot_token: prev.telegram_bot_token || Boolean(secretDrafts.telegram_bot_token),
      }));
      setSecretDrafts({ discord_webhook_url: "", telegram_bot_token: "" });
      setFeedbackError(false);
      setFeedback("Settings successfully persisted to SQLite database.");
      setTimeout(() => setFeedback(null), 4000);
    } catch (e: any) {
      setFeedbackError(true);
      setFeedback(`Save failed: ${e.message}`);
    } finally {
      setIsSaving(false);
    }
  };

  const [uiTheme, setUiTheme] = useState<"dark" | "light">("dark");

  useEffect(() => {
    const syncTheme = () => {
      const saved = localStorage.getItem("llm_maker_theme");
      setUiTheme(saved === "light" ? "light" : "dark");
    };
    syncTheme();
    window.addEventListener("nf-theme-change", syncTheme);
    return () => window.removeEventListener("nf-theme-change", syncTheme);
  }, []);

  const applyUiTheme = (next: "dark" | "light") => {
    setUiTheme(next);
    localStorage.setItem("llm_maker_theme", next);
    document.documentElement.setAttribute("data-theme", next);
    window.dispatchEvent(new Event("nf-theme-change"));
  };

  return (
    <div className="space-y-5 max-w-[1440px] mx-auto text-[13px]">
      {/* Appearance Theme Switcher */}
      <section className="panel p-5">
        <div className="panel-header">
          <h3 className="panel-title">Appearance</h3>
          <span className="tech-badge">{uiTheme === "light" ? "Clean White" : "Dark Graphite"}</span>
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
          <button
            type="button"
            onClick={() => applyUiTheme("dark")}
            className={`p-4 rounded-[12px] border text-left transition-all flex items-center justify-between ${
              uiTheme === "dark"
                ? "border-[var(--accent)] bg-[var(--bg-elevated)]"
                : "border-[var(--border-default)] bg-[var(--bg-secondary)] hover:border-[var(--border-strong)]"
            }`}
          >
            <div>
              <div className="text-[14px] font-semibold text-[var(--text-primary)]">Dark Graphite</div>
              <div className="text-[12.5px] text-[var(--text-secondary)] mt-0.5">
                Low-glare warm charcoal workstation
              </div>
            </div>
            <span className="w-8 h-8 rounded-lg bg-[#141619] border border-white/15 shrink-0" />
          </button>

          <button
            type="button"
            onClick={() => applyUiTheme("light")}
            className={`p-4 rounded-[12px] border text-left transition-all flex items-center justify-between ${
              uiTheme === "light"
                ? "border-[var(--accent)] bg-[var(--bg-elevated)]"
                : "border-[var(--border-default)] bg-[var(--bg-secondary)] hover:border-[var(--border-strong)]"
            }`}
          >
            <div>
              <div className="text-[14px] font-semibold text-[var(--text-primary)]">Clean White</div>
              <div className="text-[12.5px] text-[var(--text-secondary)] mt-0.5">
                Warm stone canvas with crisp white cards
              </div>
            </div>
            <span className="w-8 h-8 rounded-lg bg-[#FFFFFF] border border-[#D4D1C7] shrink-0" />
          </button>
        </div>
      </section>

      {/* Header */}
      <div className="panel p-4 flex items-center justify-between">
        <div className="flex items-center gap-3">
          <Settings className="w-4 h-4 text-[var(--text-secondary)]" />
          <div>
            <h3 className="font-semibold text-[var(--text-primary)] text-[14px]">
              SYSTEM SETTINGS & HARDWARE MONITORING POLICY
            </h3>
            <p className="text-[11px] text-[#737373]">
              Configure VRAM limits, NVML polling frequency, checkpoint policies and workstation preferences
            </p>
          </div>
        </div>

        <Button
          variant="primary"
          size="sm"
          onClick={handleSave}
          loading={isSaving}
          icon={<Save className="w-3.5 h-3.5" />}
        >
          Save Settings
        </Button>
      </div>

      {loadError && (
        <InlineAlert
          tone="error"
          title="Could not load settings"
          message={`${loadError}. Stored credentials are never returned; resolve the error before saving.`}
          onDismiss={() => setLoadError(null)}
        />
      )}

      {feedback && (
        <InlineAlert
          tone={feedbackError ? "error" : "success"}
          title={feedbackError ? "Action failed" : "Configuration updated"}
          message={feedback}
          onDismiss={() => setFeedback(null)}
        />
      )}

      {/* Settings Grid */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        {/* Hardware & GPU Safety Policy */}
        <div className="panel p-4 bg-[#202020] border-[#333333] space-y-3">
          <h4 className="text-xs font-semibold text-[#F2F2F2] uppercase tracking-wider pb-2 border-b border-[#333333] flex items-center gap-1.5">
            <Cpu className="w-3.5 h-3.5 text-[#A3A3A3]" /> GPU SAFETY & NVML POLICIES
          </h4>

          <div>
            <label className="text-[10px] text-[#A3A3A3] uppercase font-medium block mb-1">
              VRAM Hard Ceiling (MB)
            </label>
            <NumberField
              value={settings.vram_ceiling_mb}
              min={512}
              max={262144}
              fallback={5000}
              onValueChange={(vram_ceiling_mb) => setSettings({ ...settings, vram_ceiling_mb })}
              className="w-full"
            />
            <span className="text-[10px] text-[#737373] mt-1 block">
              Dynamic accelerator safe allocation ceiling. Triggers protective checkpoint or throttle alert if breached.
            </span>
          </div>

          <div>
            <label className="text-[10px] text-[#A3A3A3] uppercase font-medium block mb-1">
              Thermal Alarm Threshold (°C)
            </label>
            <NumberField
              value={settings.temp_threshold_c}
              min={40}
              max={110}
              fallback={80}
              onValueChange={(temp_threshold_c) => setSettings({ ...settings, temp_threshold_c })}
              className="w-full"
            />
          </div>

          <div>
            <label className="text-[10px] text-[#A3A3A3] uppercase font-medium block mb-1">
              NVML Telemetry Polling Rate (ms)
            </label>
            <NumberField
              value={settings.gpu_poll_interval_ms}
              min={250}
              max={60000}
              fallback={2000}
              onValueChange={(gpu_poll_interval_ms) => setSettings({ ...settings, gpu_poll_interval_ms })}
              className="w-full"
            />
          </div>
        </div>

        {/* Checkpoint & Retention Policies */}
        <div className="panel p-4 bg-[#202020] border-[#333333] space-y-3">
          <h4 className="text-xs font-semibold text-[#F2F2F2] uppercase tracking-wider pb-2 border-b border-[#333333] flex items-center gap-1.5">
            <Shield className="w-3.5 h-3.5 text-[#A3A3A3]" /> CHECKPOINT & PERSISTENCE
          </h4>

          <div>
            <label className="text-[10px] text-[#A3A3A3] uppercase font-medium block mb-1">
              Max Checkpoints Retained
            </label>
            <NumberField
              value={settings.max_checkpoints_kept}
              min={1}
              max={999}
              fallback={4}
              onValueChange={(max_checkpoints_kept) => setSettings({ ...settings, max_checkpoints_kept })}
              className="w-full"
            />
            <span className="text-[10px] text-[#737373] mt-1 block">
              Keeps a rolling window of recent step checkpoints plus the best validation checkpoint. One checkpoint from each completed phase is also kept, so the pretrain base survives SFT.
            </span>
          </div>

          <div>
            <label className="text-[10px] text-[#A3A3A3] uppercase font-medium block mb-1">
              Default Micro-Batch Size
            </label>
            <NumberField
              value={settings.default_micro_batch_size}
              min={1}
              max={4096}
              fallback={4}
              onValueChange={(default_micro_batch_size) => setSettings({ ...settings, default_micro_batch_size })}
              className="w-full"
            />
          </div>

          <div>
            <label className="text-[10px] text-[#A3A3A3] uppercase font-medium block mb-1">
              Default Sequence Length
            </label>
            <NumberField
              value={settings.default_seq_len}
              min={16}
              max={32768}
              fallback={256}
              onValueChange={(default_seq_len) => setSettings({ ...settings, default_seq_len })}
              className="w-full"
            />
          </div>
        </div>
      </div>

      {/* Application updates */}
<div className="panel p-4 bg-[#202020] border-[#333333] space-y-3">
  <div className="flex flex-wrap items-center justify-between gap-2 pb-2 border-b border-[#333333]">
    <h4 className="text-xs font-semibold text-[#F2F2F2] uppercase tracking-wider flex items-center gap-1.5">
      <RefreshCw className="w-3.5 h-3.5 text-[#A3A3A3]" /> APPLICATION UPDATES
    </h4>
    <span className="px-2 py-0.5 rounded bg-[#141414] text-[#A3A3A3] border border-[#333333] text-[10px] font-mono">
      v{appVersion || "—"} · DESKTOP
    </span>
  </div>

  <div className="grid grid-cols-1 lg:grid-cols-[minmax(0,1fr)_auto] gap-4 items-start">
    <div className="space-y-2 min-w-0">
      <p className="text-[11px] text-[#A3A3A3] leading-relaxed">
        Signed releases are fetched from GitHub only when you ask. NeuralFoundry never checks for updates on startup, and no update data is sent to a telemetry service.
      </p>

      {updatePhase === "current" && (
        <p className="flex items-center gap-1.5 text-[11px] text-[#10B981]">
          <CheckCircle2 className="w-3.5 h-3.5 shrink-0" /> You are on the latest available version.
        </p>
      )}

      {updateInfo && updatePhase !== "checking" && (
        <div className="rounded border border-[#333333] bg-[#181818] p-3 space-y-1.5">
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[11px]">
            <span className="text-[#F2F2F2] font-semibold">NeuralFoundry {updateInfo.version}</span>
            {releaseDate && <span className="text-[#737373]">Released {releaseDate}</span>}
          </div>
          {updateInfo.body && (
            <div className="max-h-32 overflow-y-auto whitespace-pre-wrap break-words text-[10px] leading-relaxed text-[#A3A3A3]">
              {updateInfo.body}
            </div>
          )}
        </div>
      )}

      {(updatePhase === "downloading" || updatePhase === "ready") && downloadProgress && (
        <div className="space-y-1" role="status" aria-live="polite">
          <div className="flex items-center justify-between gap-2 text-[10px] text-[#A3A3A3]">
            <span>{updatePhase === "ready" ? "Download complete. Ready to install." : "Downloading signed installer…"}</span>
            <span className="font-mono text-[#737373]">
              {downloadProgress.percent !== null ? `${downloadProgress.percent}%` : formatBytes(downloadProgress.downloaded)}
            </span>
          </div>
          <div className="h-1.5 overflow-hidden rounded-full bg-[#141414] border border-[#333333]">
            <div
              className="h-full bg-[#10B981] transition-[width] duration-300"
              style={{ width: `${downloadProgress.percent ?? (updatePhase === "ready" ? 100 : 0)}%` }}
            />
          </div>
          {downloadProgress.total && (
            <p className="text-[10px] text-[#737373] font-mono">
              {formatBytes(downloadProgress.downloaded)} / {formatBytes(downloadProgress.total)}
            </p>
          )}
        </div>
      )}

      {updatePhase === "installing" && (
        <p className="text-[11px] text-[#A3A3A3]" role="status" aria-live="polite">
          Installer launched. NeuralFoundry will close and reopen when the update finishes.
        </p>
      )}

      {updateError && (
        <div className="flex items-start gap-2 rounded border border-[#EF4444]/30 bg-[#EF4444]/10 px-2.5 py-2 text-[11px] text-[#F2F2F2]" role="alert">
          <AlertCircle className="w-3.5 h-3.5 shrink-0 text-[#EF4444] mt-0.5" />
          <p className="min-w-0 flex-1 leading-relaxed">{updateError}</p>
          <button
            type="button"
            onClick={() => setUpdateError(null)}
            className="text-[10px] text-[#A3A3A3] hover:text-[#F2F2F2] underline shrink-0"
          >
            Dismiss
          </button>
        </div>
      )}

      <p className="text-[10px] text-[#737373] leading-relaxed">
        Installers are cryptographically signed and verified before execution. Stop active training before installing. Updates replace the app in place; keep the previous installer if you need a manual rollback.
      </p>
    </div>

    <div className="flex min-w-[180px] flex-col gap-2">
      <Button
        variant="secondary"
        size="sm"
        onClick={handleCheckForUpdates}
        loading={updatePhase === "checking"}
        disabled={!isTauri() || isBusy}
        icon={<RefreshCw className="w-3.5 h-3.5" />}
      >
        {updatePhase === "checking" ? "Checking…" : "Check for updates"}
      </Button>

      {updateInfo && updatePhase === "available" && (
        <Button variant="primary" size="sm" onClick={handleDownloadUpdate} icon={<Download className="w-3.5 h-3.5" />}>
          Download {updateInfo.version}
        </Button>
      )}

      {updateInfo && updatePhase === "ready" && (
        <Button
          variant="primary"
          size="sm"
          onClick={handleInstallUpdate}
          icon={<RotateCcw className="w-3.5 h-3.5" />}
        >
          Install and restart
        </Button>
      )}

      {!isTauri() && (
        <span className="text-[10px] text-[#737373]">Open the desktop app to update.</span>
      )}
    </div>
  </div>
</div>

{/* Storage locations */}
      <div className="panel p-4 bg-[#202020] border-[#333333] space-y-3">
        <div className="flex items-center justify-between pb-2 border-b border-[#333333]">
          <h4 className="text-xs font-semibold text-[#F2F2F2] uppercase tracking-wider flex items-center gap-1.5">
            <HardDrive className="w-3.5 h-3.5 text-[#A3A3A3]" /> STORAGE LOCATIONS
          </h4>
          {storage && (
            <span
              className={
                storage.portable
                  ? "px-2 py-0.5 rounded bg-[#10B981]/10 text-[#10B981] border border-[#10B981]/30 text-[10px]"
                  : "px-2 py-0.5 rounded bg-[#facc15]/10 text-[#facc15] border border-[#facc15]/30 text-[10px]"
              }
            >
              {storage.portable ? "Portable — beside the app" : "Fallback: per-user folder"}
            </span>
          )}
        </div>

        {!storage ? (
          <p className="text-[11px] text-[#737373]">
            Storage paths are available in the desktop app. Browser mode uses the API server&apos;s project folder.
          </p>
        ) : (
          <div className="space-y-3">
            <div>
              <div className="flex items-center justify-between gap-2">
                <label className="text-[10px] text-[#A3A3A3] uppercase font-medium">
                  App data (database, datasets, models, logs)
                </label>
                <Button
                  variant="secondary"
                  size="sm"
                  onClick={() => handleOpenFolder(storage.data_dir)}
                  icon={<FolderOpen className="w-3.5 h-3.5" />}
                >
                  Open
                </Button>
              </div>
              <code className="block mt-1 bg-[#1B1B1B] border border-[#333333] rounded px-2.5 py-1.5 text-[10px] text-[#D4D4D4] break-all">
                {storage.data_dir}
              </code>
              {storage.data_writable === false && (
                <span className="mt-1 block text-[10px] text-[#f87171]">
                  This folder is not writable. Move the app to a writable disk or set LLMMAKER_DATA_DIR.
                </span>
              )}
            </div>

            <div>
              <label className="text-[10px] text-[#A3A3A3] uppercase font-medium block mb-1">
                Checkpoint folder
              </label>
              <div className="flex items-center gap-2">
                <input
                  type="text"
                  value={settings.checkpoints_dir || ""}
                  placeholder={storage.checkpoints_dir}
                  onChange={(e) => setSettings({ ...settings, checkpoints_dir: e.target.value })}
                  className="w-full bg-[#1B1B1B] border border-[#333333] rounded px-2.5 py-1.5 text-[#F2F2F2] placeholder-[#525252] focus:outline-none focus:border-[#525252]"
                />
                <Button
                  variant="secondary"
                  size="sm"
                  onClick={() => handleOpenFolder(storage.checkpoints_dir)}
                  icon={<FolderOpen className="w-3.5 h-3.5" />}
                >
                  Open
                </Button>
              </div>
              <span className="text-[10px] text-[#737373] mt-1 block">
                Leave empty for the default <code className="text-[#A3A3A3]">{storage.default_checkpoints_dir}</code>.
                Best and final checkpoints are kept per phase; older step checkpoints follow the retention limit above.
              </span>
              {storage.checkpoints_writable === false && (
                <span className="mt-1 block text-[10px] text-[#f87171]">
                  The current checkpoint folder is not writable. Training will refuse to start until this is fixed.
                </span>
              )}
            </div>
          </div>
        )}
      </div>

      {/* Recovery & Diagnostics */}
      <div className="panel p-4 bg-[#202020] border-[#333333] space-y-3">
        <h4 className="text-xs font-semibold text-[#F2F2F2] uppercase tracking-wider pb-2 border-b border-[#333333] flex items-center gap-1.5">
          <Shield className="w-3.5 h-3.5 text-[#A3A3A3]" /> RECOVERY & DIAGNOSTICS
        </h4>
        <div className="border-t border-[#333333] pt-3 space-y-2">
          <span className="text-[11px] text-[#F2F2F2] block">Workspace backup</span>
          <p className="text-[10px] text-[#737373]">
            Export a ZIP with the workspace, runs, metrics, checkpoints, datasets, a versioned
            manifest and SHA-256 checksums. Import always creates a new workspace; it never
            overwrites an existing one.
          </p>
          <div className="flex flex-wrap items-center gap-2">
            <Button
              variant="secondary"
              size="sm"
              onClick={handleExportWorkspace}
              loading={isExporting}
              icon={<Download className="w-3.5 h-3.5" />}
            >
              Export workspace
            </Button>
            <label className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded border border-[#333333] bg-[#1B1B1B] text-[11px] text-[#F2F2F2] hover:border-[#525252] cursor-pointer">
              <Upload className="w-3.5 h-3.5" />
              {isImporting ? "Importing…" : "Import archive"}
              <input
                type="file"
                accept=".zip,application/zip"
                onChange={handleImportWorkspace}
                disabled={isImporting}
                className="sr-only"
              />
            </label>
            <span className="text-[10px] text-[#737373]">Active: {activeWorkspaceId}</span>
          </div>
        </div>
      </div>

      {/* Real-Time Webhook Notifications (Discord & Telegram) */}
      <div className="panel p-4 bg-[#202020] border-[#333333] space-y-4">
        <div className="flex items-center justify-between pb-2 border-b border-[#333333]">
          <h4 className="text-xs font-semibold text-[#F2F2F2] uppercase tracking-wider flex items-center gap-1.5">
            <Radio className="w-3.5 h-3.5 text-[#A3A3A3]" /> DISCORD & TELEGRAM REAL-TIME NOTIFICATIONS
          </h4>
          <label className="flex items-center gap-2 cursor-pointer text-xs text-[#A3A3A3]">
            <input
              type="checkbox"
              checked={settings.enable_webhooks !== false}
              onChange={(e) =>
                setSettings({ ...settings, enable_webhooks: e.target.checked })
              }
              className="rounded bg-[#1B1B1B] border-[#333333] text-[#F2F2F2]"
            />
            <span>Enable Webhook Alerts</span>
          </label>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          {/* Discord Configuration */}
          <div className="space-y-3 p-3 bg-[#1B1B1B] rounded border border-[#2B2B2B]">
            <div className="flex items-center justify-between">
              <span className="text-[11px] font-semibold text-[#F2F2F2] uppercase tracking-wider">
                Discord Webhook Integration
              </span>
              <span className="text-[9px] text-[#737373] font-mono">Real-time embeds</span>
            </div>

            <div>
              <label className="text-[10px] text-[#A3A3A3] uppercase font-medium block mb-1">
                Discord Webhook URL
              </label>
              <div className="flex items-center gap-2">
                <input
                  type="password"
                  placeholder={secretsConfigured.discord_webhook_url ? "Saved encrypted — enter a new URL to replace" : "https://discord.com/api/webhooks/..."}
                  value={secretDrafts.discord_webhook_url}
                  onChange={(e) =>
                    setSecretDrafts({ ...secretDrafts, discord_webhook_url: e.target.value })
                  }
                  className="w-full bg-[#141414] border border-[#333333] rounded px-2.5 py-1.5 text-[#F2F2F2] placeholder-[#525252] focus:outline-none focus:border-[#525252]"
                />
                {secretsConfigured.discord_webhook_url && (
                  <button
                    type="button"
                    onClick={() => handleClearSecret("discord_webhook_url")}
                    className="text-[10px] text-[#A3A3A3] hover:text-[#F2F2F2] underline shrink-0"
                  >
                    Clear
                  </button>
                )}
              </div>
              <span className="text-[10px] text-[#737373] mt-1 block">
                Stored with AES-256-GCM, key protected by Windows DPAPI. Never returned by the API.
              </span>
            </div>

            <div>
              <label className="text-[10px] text-[#A3A3A3] uppercase font-medium block mb-1">
                Discord Mention / Ping Target
              </label>
              <input
                type="text"
                placeholder="e.g. @everyone, @here, <@123456789>, or <@&987654321>"
                value={settings.discord_mention || ""}
                onChange={(e) =>
                  setSettings({ ...settings, discord_mention: e.target.value })
                }
                className="w-full bg-[#141414] border border-[#333333] rounded px-2.5 py-1.5 text-[#F2F2F2] placeholder-[#525252] focus:outline-none focus:border-[#525252]"
              />
              <span className="text-[10px] text-[#737373] mt-1 block">
                Who to ping on alert: <code className="text-[#A3A3A3]">@everyone</code>, <code className="text-[#A3A3A3]">@here</code>, user ID <code className="text-[#A3A3A3]">&lt;@USER_ID&gt;</code>, or role ID <code className="text-[#A3A3A3]">&lt;@&amp;ROLE_ID&gt;</code>.
              </span>
            </div>
          </div>

          {/* Telegram Configuration */}
          <div className="space-y-3 p-3 bg-[#1B1B1B] rounded border border-[#2B2B2B]">
            <div className="flex items-center justify-between">
              <span className="text-[11px] font-semibold text-[#F2F2F2] uppercase tracking-wider">
                Telegram Bot Integration
              </span>
              <span className="text-[9px] text-[#737373] font-mono">Bot API messages</span>
            </div>

            <div>
              <label className="text-[10px] text-[#A3A3A3] uppercase font-medium block mb-1">
                Telegram Bot Token
              </label>
              <div className="flex items-center gap-2">
                <input
                  type="password"
                  placeholder={secretsConfigured.telegram_bot_token ? "Saved encrypted — enter a new token to replace" : "123456789:ABCdefGhIJKlmNoPQRsTUVwxyZ"}
                  value={secretDrafts.telegram_bot_token}
                  onChange={(e) =>
                    setSecretDrafts({ ...secretDrafts, telegram_bot_token: e.target.value })
                  }
                  className="w-full bg-[#141414] border border-[#333333] rounded px-2.5 py-1.5 text-[#F2F2F2] placeholder-[#525252] focus:outline-none focus:border-[#525252]"
                />
                {secretsConfigured.telegram_bot_token && (
                  <button
                    type="button"
                    onClick={() => handleClearSecret("telegram_bot_token")}
                    className="text-[10px] text-[#A3A3A3] hover:text-[#F2F2F2] underline shrink-0"
                  >
                    Clear
                  </button>
                )}
              </div>
              <span className="text-[10px] text-[#737373] mt-1 block">
                Created via @BotFather. Stored encrypted and never echoed back.
              </span>
            </div>

            <div>
              <label className="text-[10px] text-[#A3A3A3] uppercase font-medium block mb-1">
                Telegram Chat / Group ID
              </label>
              <input
                type="text"
                placeholder="e.g. 123456789 or -100123456789"
                value={settings.telegram_chat_id || ""}
                onChange={(e) =>
                  setSettings({ ...settings, telegram_chat_id: e.target.value })
                }
                className="w-full bg-[#141414] border border-[#333333] rounded px-2.5 py-1.5 text-[#F2F2F2] placeholder-[#525252] focus:outline-none focus:border-[#525252]"
              />
              <span className="text-[10px] text-[#737373] mt-1 block">
                Your personal User ID or group Chat ID.
              </span>
            </div>
          </div>
        </div>

        {/* Test Ping Dispatcher */}
        <div className="pt-2 flex flex-wrap items-center justify-between gap-3 border-t border-[#2B2B2B]">
          <div className="flex items-center gap-2">
            <Button
              variant="secondary"
              size="sm"
              onClick={handleTestNotification}
              loading={isTestingWebhook}
              icon={<Send className="w-3.5 h-3.5" />}
            >
              Test Notification Ping
            </Button>
            <span className="text-[10px] text-[#737373]">
              Dispatches a test payload with your mention configuration to configured channels.
            </span>
          </div>

          {testResult && (
            <div className="flex items-center gap-2 text-xs">
              {testResult.discord && (
                <span className="px-2 py-0.5 rounded bg-[#10B981]/10 text-[#10B981] border border-[#10B981]/30 flex items-center gap-1 font-mono text-[10px]">
                  <Check className="w-3 h-3" /> Discord OK
                </span>
              )}
              {testResult.telegram && (
                <span className="px-2 py-0.5 rounded bg-[#10B981]/10 text-[#10B981] border border-[#10B981]/30 flex items-center gap-1 font-mono text-[10px]">
                  <Check className="w-3 h-3" /> Telegram OK
                </span>
              )}
              {testResult.errors.length > 0 && (
                <span className="px-2 py-0.5 rounded bg-[#EF4444]/10 text-[#EF4444] border border-[#EF4444]/30 flex items-center gap-1 font-mono text-[10px]">
                  <AlertCircle className="w-3 h-3" /> {testResult.errors.join("; ")}
                </span>
              )}
            </div>
          )}
        </div>
      </div>

    </div>
  );
};

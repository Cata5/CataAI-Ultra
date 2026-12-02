import { isTauri } from "@/services/api";
import type { Update } from "@tauri-apps/plugin-updater";

export interface AvailableUpdate {
  version: string;
  currentVersion: string;
  date?: string;
  body?: string;
}

export interface UpdateDownloadProgress {
  downloaded: number;
  total: number | null;
  percent: number | null;
  finished: boolean;
}

let pendingUpdate: Update | null = null;

function assertDesktop(): void {
  if (!isTauri()) {
    throw new Error("Updates are only available in the NeuralFoundry desktop app.");
  }
}

/** The version bundled with the running desktop executable. */
export async function getAppVersion(): Promise<string | null> {
  if (!isTauri()) return null;
  const { getVersion } = await import("@tauri-apps/api/app");
  return getVersion();
}

/** Release the native update resource held by a previous check. */
export async function clearPendingUpdate(): Promise<void> {
  const update = pendingUpdate;
  pendingUpdate = null;
  if (update) {
    await update.close().catch(() => undefined);
  }
}

/**
 * Query the configured GitHub Releases endpoint. This is deliberately manual:
 * NeuralFoundry never contacts the network at startup just to look for updates.
 */
export async function checkForUpdate(): Promise<AvailableUpdate | null> {
  assertDesktop();
  await clearPendingUpdate();

  const { check } = await import("@tauri-apps/plugin-updater");
  const update = await check({ timeout: 20_000 });
  if (!update) return null;

  pendingUpdate = update;
  return {
    version: update.version,
    currentVersion: update.currentVersion,
    date: update.date,
    body: update.body,
  };
}

/** Download the pending installer without closing the running app. */
export async function downloadPendingUpdate(
  onProgress: (progress: UpdateDownloadProgress) => void
): Promise<void> {
  if (!pendingUpdate) {
    throw new Error("No update is pending. Check for updates again.");
  }

  let downloaded = 0;
  let total: number | null = null;

  await pendingUpdate.download((event) => {
    if (event.event === "Started") {
      total = event.data.contentLength ?? null;
      onProgress({ downloaded, total, percent: total ? 0 : null, finished: false });
      return;
    }
    if (event.event === "Progress") {
      downloaded += event.data.chunkLength;
      const percent = total && total > 0 ? Math.min(100, Math.round((downloaded / total) * 100)) : null;
      onProgress({ downloaded, total, percent, finished: false });
      return;
    }
    onProgress({ downloaded, total, percent: 100, finished: true });
  }, { timeout: 10 * 60_000 });
}

/**
 * Launch the signed installer and let NSIS restart the app. On Windows the
 * plugin exits this process after the installer starts, so there is no
 * in-process relaunch to perform.
 */
export async function installPendingUpdate(): Promise<void> {
  if (!pendingUpdate) {
    throw new Error("No downloaded update is pending. Check for updates again.");
  }
  await pendingUpdate.install({ restartAfterInstall: true });
}

export function updateErrorMessage(error: unknown): string {
  const message = error instanceof Error ? error.message : String(error);
  if (/404|not found|valid release JSON|release JSON from the remote/i.test(message)) {
    return "No published update manifest is available yet. Try again after the next GitHub release.";
  }
  if (/timed? ?out|timeout/i.test(message)) {
    return "The update service did not respond in time. Check your connection and try again.";
  }
  return message;
}

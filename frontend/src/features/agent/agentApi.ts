import { isTauri } from "@/services/api";

export interface AgentPreset {
  id: string;
  name: string;
  badge: string;
  architecture: string;
  description: string;
  repo_id: string;
  filename: string;
  size_gb: number;
  est_vram_gb: number;
  measured_tg_tps: number;
  license: string;
  runtime_flavor?: "upstream" | "prism";
  installed: boolean;
}

export interface AgentSettings {
  provider: "builtin" | "custom";
  model_id: string;
  ctx_size: number;
  custom_base_url: string;
  custom_model: string;
  custom_api_key: string;
  temperature: number;
  max_tokens: number;
}

export interface AgentDownloadProgress {
  active: boolean;
  phase: string;
  model_id: string;
  downloaded_bytes: number;
  total_bytes: number;
  pct: number;
  message: string;
  error: string | null;
}

export interface AgentStatus {
  state: "unloaded" | "loading" | "ready" | "suspended_for_training" | "error";
  provider: "builtin" | "custom";
  model_id: string;
  loaded_model_id: string | null;
  runtime_installed: boolean;
  model_installed: boolean;
  ready_to_load: boolean;
  training_active: boolean;
  reload_available: boolean;
  port: number | null;
  last_load_ms: number | null;
  last_error: string | null;
  download: AgentDownloadProgress;
  settings: AgentSettings;
  presets: AgentPreset[];
}

export interface AgentThread {
  id: string;
  workspace_id: string;
  title: string;
  created_at: number;
  updated_at: number;
  message_count?: number;
}

export interface AgentToolCallRecord {
  name: string;
  args: Record<string, unknown>;
  ok: boolean;
  status?: "running" | "ok" | "error";
}

export interface AgentPendingAction {
  id: string;
  thread_id: string;
  action: string;
  params: Record<string, unknown>;
  reason: string;
  status: "pending" | "confirmed" | "rejected" | "failed";
  result?: Record<string, unknown> | null;
  created_at: number;
  resolved_at?: number | null;
}

export interface AgentMessage {
  id: string;
  thread_id: string;
  role: "user" | "assistant";
  content: string;
  tool_calls: AgentToolCallRecord[];
  pending_action: AgentPendingAction | null;
  created_at: number;
}

export type AgentUiAction =
  | { type: "navigate_ui"; route: string; academy_lesson?: string | null; academy_stage?: string | null }
  | { type: "edit_studio_draft"; operation: string; block_type?: string | null; node_id?: string | null; config?: Record<string, unknown> }
  | { type: "configure_training_draft"; fields: Record<string, unknown> }
  | { type: "execute_confirmed_action"; action: string; params: Record<string, unknown> };

export interface AgentActionProgress {
  proposal_id: string;
  phase: string;
  current?: number;
  total?: number | null;
  pct: number;
  message: string;
}

export type AgentStreamEvent =
  | { type: "thread"; thread: AgentThread }
  | { type: "delta"; text: string }
  | { type: "tool_start"; name: string; args: Record<string, unknown> }
  | { type: "tool_result"; name: string; ok: boolean }
  | { type: "ui_action"; action: AgentUiAction }
  | { type: "proposal"; proposal: AgentPendingAction }
  | { type: "done"; thread_id: string; message: AgentMessage }
  | { type: "error"; code?: string; error: string };

const BASE_URL = process.env.NEXT_PUBLIC_API_URL || "";

async function getInvoke() {
  if (!isTauri()) return null;
  try {
    const core = await import("@tauri-apps/api/core");
    return core.invoke;
  } catch {
    return null;
  }
}

async function httpJson<T>(endpoint: string, options?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE_URL}${endpoint}`, {
    ...options,
    headers: { "Content-Type": "application/json", ...(options?.headers || {}) },
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data?.error || `HTTP ${res.status}`);
  }
  return data as T;
}

export const agentApi = {
  getStatus: async (): Promise<AgentStatus> => {
    const inv = await getInvoke();
    if (inv) return inv<AgentStatus>("agent_status");
    return httpJson<AgentStatus>("/api/agent/status");
  },

  saveSettings: async (patch: Partial<AgentSettings>): Promise<{ settings: AgentSettings; status: AgentStatus }> => {
    const inv = await getInvoke();
    if (inv) return inv("agent_save_settings", { payload: patch });
    return httpJson("/api/agent/settings", { method: "POST", body: JSON.stringify(patch) });
  },

  startDownload: async (modelId?: string): Promise<AgentDownloadProgress> => {
    const inv = await getInvoke();
    if (inv) return inv("agent_download_start", { modelId: modelId ?? null });
    return httpJson("/api/agent/download/start", {
      method: "POST",
      body: JSON.stringify({ model_id: modelId }),
    });
  },

  cancelDownload: async (): Promise<AgentDownloadProgress> => {
    const inv = await getInvoke();
    if (inv) return inv("agent_download_cancel");
    return httpJson("/api/agent/download/cancel", { method: "POST" });
  },

  load: async (modelId?: string): Promise<AgentStatus> => {
    const inv = await getInvoke();
    if (inv) return inv("agent_load", { modelId: modelId ?? null });
    return httpJson("/api/agent/load", {
      method: "POST",
      body: JSON.stringify({ model_id: modelId }),
    });
  },

  unload: async (): Promise<AgentStatus> => {
    const inv = await getInvoke();
    if (inv) return inv("agent_unload");
    return httpJson("/api/agent/unload", { method: "POST" });
  },

  listThreads: async (workspaceId = "default"): Promise<AgentThread[]> => {
    const inv = await getInvoke();
    const res = inv
      ? await inv<{ threads: AgentThread[] }>("agent_list_threads", { workspaceId })
      : await httpJson<{ threads: AgentThread[] }>(
          `/api/agent/threads?workspace_id=${encodeURIComponent(workspaceId)}`,
        );
    return res.threads || [];
  },

  createThread: async (workspaceId = "default", title = "New conversation"): Promise<AgentThread> => {
    const inv = await getInvoke();
    const res = inv
      ? await inv<{ thread: AgentThread }>("agent_create_thread", { workspaceId, title })
      : await httpJson<{ thread: AgentThread }>("/api/agent/threads", {
          method: "POST",
          body: JSON.stringify({ workspace_id: workspaceId, title }),
        });
    return res.thread;
  },

  getMessages: async (threadId: string): Promise<AgentMessage[]> => {
    const inv = await getInvoke();
    const res = inv
      ? await inv<{ messages: AgentMessage[] }>("agent_get_messages", { threadId })
      : await httpJson<{ messages: AgentMessage[] }>(
          `/api/agent/threads/${encodeURIComponent(threadId)}/messages`,
        );
    return res.messages || [];
  },

  deleteThread: async (threadId: string): Promise<boolean> => {
    const inv = await getInvoke();
    const res = inv
      ? await inv<{ deleted: boolean }>("agent_delete_thread", { threadId })
      : await httpJson<{ deleted: boolean }>(`/api/agent/threads/${encodeURIComponent(threadId)}`, {
          method: "DELETE",
        });
    return Boolean(res.deleted);
  },

  confirmAction: async (
    proposalId: string,
    workspaceId = "default",
    onProgress?: (progress: AgentActionProgress) => void,
  ): Promise<{ proposal: AgentPendingAction; result?: Record<string, unknown>; error?: string; ui_action?: AgentUiAction | null }> => {
    const inv = await getInvoke();
    if (inv) {
      let unlisten: (() => void) | null = null;
      if (onProgress) {
        try {
          const { listen } = await import("@tauri-apps/api/event");
          unlisten = await listen<AgentActionProgress>("agent:action_progress", (ev) => {
            if (ev.payload && ev.payload.proposal_id === proposalId) {
              onProgress(ev.payload);
            }
          });
        } catch {
          unlisten = null;
        }
      }
      try {
        return await inv("agent_confirm_action", { proposalId, workspaceId });
      } finally {
        if (unlisten) unlisten();
      }
    }
    return httpJson(`/api/agent/actions/${encodeURIComponent(proposalId)}/confirm`, {
      method: "POST",
      body: JSON.stringify({ workspace_id: workspaceId }),
    });
  },

  rejectAction: async (proposalId: string): Promise<{ proposal: AgentPendingAction }> => {
    const inv = await getInvoke();
    if (inv) return inv("agent_reject_action", { proposalId });
    return httpJson(`/api/agent/actions/${encodeURIComponent(proposalId)}/reject`, {
      method: "POST",
    });
  },

  streamChat: async (
    params: {
      message: string;
      thread_id?: string | null;
      workspace_id?: string;
      page_context?: Record<string, unknown>;
    },
    onEvent: (evt: AgentStreamEvent) => void,
    signal?: AbortSignal,
  ): Promise<void> => {
    const inv = await getInvoke();
    if (inv) {
      const { listen } = await import("@tauri-apps/api/event");
      const streamId = `s_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
      const unlisten = await listen<AgentStreamEvent & { stream_id?: string }>("agent:event", (ev) => {
        if (ev.payload?.stream_id && ev.payload.stream_id !== streamId) return;
        onEvent(ev.payload);
      });
      try {
        await inv("agent_chat_stream", { payload: { ...params, stream_id: streamId } });
      } finally {
        unlisten();
      }
      return;
    }

    const res = await fetch(`${BASE_URL}/api/agent/chat/stream`, {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
      body: JSON.stringify(params),
      signal,
    });
    if (!res.ok || !res.body) {
      const errBody = await res.json().catch(() => ({}));
      throw new Error(errBody?.error || `Chat stream failed (${res.status})`);
    }
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop() ?? "";
      for (const raw of lines) {
        const trimmed = raw.trim();
        if (!trimmed.startsWith("data:")) continue;
        const jsonStr = trimmed.slice(5).trim();
        if (!jsonStr) continue;
        try {
          onEvent(JSON.parse(jsonStr) as AgentStreamEvent);
        } catch {
          // ignore partial/malformed SSE chunk
        }
      }
    }
  },
};

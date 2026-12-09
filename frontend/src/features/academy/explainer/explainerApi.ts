import type {
  ExplainerArchitecture,
  ExplainerCatalog,
  ExplainerPayload,
  ForwardRequest,
  Gpt2RuntimeStatus,
} from "./types";

const BASE_URL = process.env.NEXT_PUBLIC_API_URL || "";

function isTauriEnv(): boolean {
  return typeof window !== "undefined" && Boolean((window as unknown as Record<string, unknown>).__TAURI_INTERNALS__);
}

async function invokeTauri<T>(command: string, args?: Record<string, unknown>): Promise<T> {
  const { invoke } = await import("@tauri-apps/api/core");
  return invoke<T>(command, args);
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const headers = { "Content-Type": "application/json", ...(init?.headers || {}) };
  const targetUrl = BASE_URL ? BASE_URL + path : path;
  const response = await fetch(targetUrl, { ...init, headers });
  const text = await response.text();
  let body: unknown = null;
  try {
    body = text ? JSON.parse(text) : null;
  } catch {
    body = null;
  }
  if (!response.ok) {
    const message = body && typeof body === "object" && "error" in body
      ? String((body as { error: unknown }).error)
      : "Request failed with status " + response.status;
    throw new Error(message);
  }
  return body as T;
}

export const explainerApi = {
  catalog: () =>
    isTauriEnv()
      ? invokeTauri<ExplainerCatalog>("academy_explainer_catalog")
      : request<ExplainerCatalog>("/api/explainer/catalog"),
  vocabulary: () =>
    isTauriEnv()
      ? invokeTauri<{ tokens: string[]; totals: number }>("academy_explainer_vocabulary")
      : request<{ tokens: string[]; totals: number }>("/api/explainer/vocabulary"),
  forward: (body: ForwardRequest) =>
    isTauriEnv()
      ? invokeTauri<ExplainerPayload>("academy_explainer_forward", { payload: body })
      : request<ExplainerPayload>("/api/explainer/forward", { method: "POST", body: JSON.stringify(body) }),
  architecture: (body: { network_id?: string | null; checkpoint?: string | null }) =>
    isTauriEnv()
      ? invokeTauri<ExplainerArchitecture>("academy_explainer_architecture")
      : request<ExplainerArchitecture>("/api/explainer/architecture", { method: "POST", body: JSON.stringify(body) }),
  runtimeStatus: () =>
    isTauriEnv()
      ? invokeTauri<Gpt2RuntimeStatus>("academy_gpt2_status")
      : request<Gpt2RuntimeStatus>("/api/academy/gpt2/status"),
  loadModel: () =>
    isTauriEnv()
      ? invokeTauri<Gpt2RuntimeStatus>("academy_gpt2_load")
      : request<Gpt2RuntimeStatus>("/api/academy/gpt2/load", { method: "POST", body: "{}" }),
  unloadModel: () =>
    isTauriEnv()
      ? invokeTauri<{ status: Gpt2RuntimeStatus }>("academy_gpt2_unload")
      : request<{ status: Gpt2RuntimeStatus }>("/api/academy/gpt2/unload", { method: "POST", body: "{}" }),
};

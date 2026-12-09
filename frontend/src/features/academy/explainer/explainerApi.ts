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

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const headers = { "Content-Type": "application/json", ...(init?.headers || {}) };
  const targetUrl = BASE_URL ? BASE_URL + path : isTauriEnv() ? "http://127.0.0.1:8000" + path : path;
  let response: Response;
  try {
    response = await fetch(targetUrl, { ...init, headers });
  } catch (err) {
    if (isTauriEnv()) {
      throw new Error("Live forward passes require the NeuralFoundry Python backend (start with run_studio.bat, or switch to Architecture mode).");
    }
    throw err;
  }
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
  catalog: () => request<ExplainerCatalog>("/api/explainer/catalog"),
  vocabulary: () => request<{ tokens: string[]; totals: number }>("/api/explainer/vocabulary"),
  forward: (body: ForwardRequest) =>
    request<ExplainerPayload>("/api/explainer/forward", { method: "POST", body: JSON.stringify(body) }),
  architecture: (body: { network_id?: string | null; checkpoint?: string | null }) =>
    request<ExplainerArchitecture>("/api/explainer/architecture", { method: "POST", body: JSON.stringify(body) }),
  runtimeStatus: () => request<Gpt2RuntimeStatus>("/api/academy/gpt2/status"),
  loadModel: () => request<Gpt2RuntimeStatus>("/api/academy/gpt2/load", { method: "POST", body: "{}" }),
  unloadModel: () => request<{ status: Gpt2RuntimeStatus }>("/api/academy/gpt2/unload", { method: "POST", body: "{}" }),
};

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

export type AcademyModuleId = "classic-transformer" | "modern-decoder" | "encoder-decoder";

function withModuleQuery(path: string, moduleId?: AcademyModuleId): string {
  if (!moduleId || moduleId === "classic-transformer") return path;
  return `${path}?module=${encodeURIComponent(moduleId)}`;
}

function moduleArg(moduleId?: AcademyModuleId): Record<string, unknown> | undefined {
  if (!moduleId || moduleId === "classic-transformer") return undefined;
  return { module: moduleId };
}

export const explainerApi = {
  catalog: (moduleId?: AcademyModuleId) =>
    isTauriEnv()
      ? invokeTauri<ExplainerCatalog>("academy_explainer_catalog", moduleArg(moduleId))
      : request<ExplainerCatalog>(withModuleQuery("/api/explainer/catalog", moduleId)),
  vocabulary: (moduleId?: AcademyModuleId) =>
    isTauriEnv()
      ? invokeTauri<{ tokens: string[]; totals: number }>("academy_explainer_vocabulary", moduleArg(moduleId))
      : request<{ tokens: string[]; totals: number }>(withModuleQuery("/api/explainer/vocabulary", moduleId)),
  forward: (body: ForwardRequest & { module?: AcademyModuleId; target_prompt?: string }) =>
    isTauriEnv()
      ? invokeTauri<ExplainerPayload>("academy_explainer_forward", { payload: body })
      : request<ExplainerPayload>("/api/explainer/forward", { method: "POST", body: JSON.stringify(body) }),
  architecture: (body: { network_id?: string | null; checkpoint?: string | null; module?: AcademyModuleId }) =>
    isTauriEnv()
      ? invokeTauri<ExplainerArchitecture>("academy_explainer_architecture", moduleArg(body.module))
      : request<ExplainerArchitecture>("/api/explainer/architecture", { method: "POST", body: JSON.stringify(body) }),
  runtimeStatus: (moduleId?: AcademyModuleId) =>
    isTauriEnv()
      ? invokeTauri<Gpt2RuntimeStatus>("academy_gpt2_status", moduleArg(moduleId))
      : request<Gpt2RuntimeStatus>(withModuleQuery("/api/academy/gpt2/status", moduleId)),
  loadModel: (moduleId?: AcademyModuleId) =>
    isTauriEnv()
      ? invokeTauri<Gpt2RuntimeStatus>("academy_gpt2_load", moduleArg(moduleId))
      : request<Gpt2RuntimeStatus>(withModuleQuery("/api/academy/gpt2/load", moduleId), {
          method: "POST",
          body: JSON.stringify(moduleArg(moduleId) || {}),
        }),
  unloadModel: (moduleId?: AcademyModuleId) =>
    isTauriEnv()
      ? invokeTauri<{ status: Gpt2RuntimeStatus }>("academy_gpt2_unload", moduleArg(moduleId))
      : request<{ status: Gpt2RuntimeStatus }>(withModuleQuery("/api/academy/gpt2/unload", moduleId), {
          method: "POST",
          body: JSON.stringify(moduleArg(moduleId) || {}),
        }),
};

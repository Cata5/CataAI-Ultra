import type {
  ExplainerArchitecture,
  ExplainerCatalog,
  ExplainerPayload,
  ForwardRequest,
} from "./types";

const BASE_URL = process.env.NEXT_PUBLIC_API_URL || "";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(BASE_URL + path, {
    ...init,
    headers: { "Content-Type": "application/json", ...(init?.headers || {}) },
  });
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
};

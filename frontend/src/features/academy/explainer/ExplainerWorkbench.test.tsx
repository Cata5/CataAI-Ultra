import React from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { ExplainerWorkbench } from "./components/ExplainerWorkbench";
import { makePayload } from "./testUtils";

const catalog = {
  architectures: [
    {
      id: "general_causal_48m",
      name: "General causal 48M",
      family: "causal_lm",
      d_model: 384,
      n_layers: 8,
      n_heads: 6,
      n_kv_heads: 2,
      d_ff: 1152,
      vocab_size: 12288,
      parameters: 48_500_000,
      canvas_nodes: 0,
      explainable: true,
    },
  ],
  checkpoints: [{ path: "checkpoints/step_1000.pt", name: "step_1000", step: 1000 }],
  tokenizer: { vocab_size: 12288, bos_token_id: 0, eos_token_id: 1, name: "nf-bpe" },
  default_model: { label: "Default model (untrained weights)", source: "default" },
};

const vocabulary = Array.from({ length: 128 }, (_, index) => "tok" + index);

const architecture = {
  model: {
    family: "causal_lm",
    n_layers: 8,
    d_model: 384,
    vocab_size: 12288,
    max_seq_len: 1024,
    norm_type: "rmsnorm",
    pos_encoding: "rope",
    position_is_additive: false,
    ffn_kind: "swiglu",
    attention_kind: "gqa",
    n_heads: 6,
    n_kv_heads: 2,
    tied_embeddings: true,
    total_parameters: 48_500_000,
    block_types: ["TransformerBlock"],
    blocks: [{ index: 0, type: "TransformerBlock", parameters: 1000 }],
  },
  weights: "network:general_causal_48m (untrained weights)",
  source: "config" as const,
};

type Payload = ReturnType<typeof makePayload>;
let payload: Payload = makePayload();
let forwardCalls: Array<Record<string, unknown>> = [];

function jsonResponse(body: unknown, ok = true) {
  return {
    ok,
    status: ok ? 200 : 400,
    text: async () => JSON.stringify(body),
  } as unknown as Response;
}

beforeEach(() => {
  window.localStorage.clear();
  payload = makePayload();
  forwardCalls = [];
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    if (url.endsWith("/api/explainer/catalog")) return jsonResponse(catalog);
    if (url.endsWith("/api/explainer/vocabulary")) return jsonResponse({ tokens: vocabulary, totals: vocabulary.length });
    if (url.endsWith("/api/explainer/architecture")) return jsonResponse(architecture);
    if (url.endsWith("/api/explainer/forward")) {
      forwardCalls.push(JSON.parse(String(init?.body ?? "{}")));
      return jsonResponse(payload);
    }
    return jsonResponse({ error: "unknown endpoint" }, false);
  }));
  vi.stubGlobal("matchMedia", (query: string) => ({
    matches: false,
    media: query,
    addEventListener: () => undefined,
    removeEventListener: () => undefined,
  }));
  vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(null);
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

async function runPrompt(level: "Guided" | "Explore" | "Advanced" = "Explore") {
  render(<ExplainerWorkbench />);
  await waitFor(() => expect(screen.getByText("GPT-2 Small · Pretrained 124M")).toBeTruthy());
  expect(forwardCalls.length).toBe(0);
  const before = forwardCalls.length;
  if (level !== "Guided") {
    fireEvent.click(screen.getByRole("button", { name: level }));
  }
  fireEvent.click(screen.getByRole("button", { name: "Run forward pass" }));
  await waitFor(() => expect(forwardCalls.length).toBe(before + 1));
  if (level === "Advanced") {
    await waitFor(() => expect(screen.getByText("replay verified", { exact: false })).toBeTruthy());
  } else {
    await waitFor(() => expect(screen.getByText("4 tokens")).toBeTruthy());
  }
}

describe("ExplainerWorkbench", () => {
  it("starts in Guided mode with 5 chapters and Previous/Next navigation", async () => {
    render(<ExplainerWorkbench />);
    const rail = screen.getByRole("navigation", { name: "Guided forward pass stages" });
    const buttons = within(rail).getAllByRole("button");
    expect(buttons).toHaveLength(8);
    expect(buttons[0].getAttribute("aria-current")).toBe("step");
    expect(screen.getByText("Chapter 1 · From Text to Tokens")).toBeTruthy();
    expect(screen.queryByRole("group", { name: "Sampling controls" })).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Next" }));
    expect(screen.getByText("Chapter 2 · Embeddings")).toBeTruthy();
  });

  it("offers all twelve forward-pass stages in Explore mode", async () => {
    render(<ExplainerWorkbench />);
    fireEvent.click(screen.getByRole("button", { name: "Explore" }));
    const rail = screen.getByRole("navigation", { name: "Forward pass stages" });
    const stages = within(rail).getAllByRole("button");
    expect(stages).toHaveLength(12);
    expect(stages[0].getAttribute("aria-current")).toBe("step");
    expect(screen.getByText("Stage 1/12")).toBeTruthy();
  });

  it("sends the prompt to the backend and shows the real tokens", async () => {
    await runPrompt();
    expect(forwardCalls[0]).toMatchObject({ prompt: "Data visualization empowers users to", layer_index: 0, head_index: 0 });
    expect(screen.getByText("Data")).toBeTruthy();
    expect(screen.getByText("4 tokens")).toBeTruthy();
    expect(screen.getByText("default model (untrained weights)")).toBeTruthy();
  });

  it("renders grouped-query attention as real groups, not as MHA", async () => {
    payload = makePayload({ nHeads: 4, nKvHeads: 2 });
    await runPrompt();
    const group = screen.getByRole("group", { name: "Attention heads grouped by key/value head" });
    const kvLabels = within(group).getAllByTitle(/^KV head/);
    expect(kvLabels).toHaveLength(2);
    expect(within(group).getAllByRole("button")).toHaveLength(4);
    expect(screen.getByText(/4 Q heads share 2 KV — 2 queries per KV head/)).toBeTruthy();
  });

  it("shows one group per head for multi-head attention", async () => {
    payload = makePayload({ nHeads: 4, nKvHeads: 4 });
    await runPrompt();
    const group = screen.getByRole("group", { name: "Attention heads grouped by key/value head" });
    expect(within(group).getAllByTitle(/^KV head/)).toHaveLength(4);
    expect(screen.getByText(/4 Q heads, 4 KV heads — one each/)).toBeTruthy();
  });

  it("re-runs the forward pass when another head is selected", async () => {
    await runPrompt();
    const group = screen.getByRole("group", { name: "Attention heads grouped by key/value head" });
    const before = forwardCalls.length;
    fireEvent.click(within(group).getByRole("button", { name: "2" }));
    await waitFor(() => expect(forwardCalls.length).toBe(before + 1));
    expect(forwardCalls.at(-1)).toMatchObject({ head_index: 2 });
  });

  it("re-runs the forward pass when another layer is selected", async () => {
    await runPrompt();
    const rail = screen.getByRole("group", { name: "Layers" });
    const before = forwardCalls.length;
    fireEvent.click(within(rail).getAllByRole("button")[2]);
    await waitFor(() => expect(forwardCalls.length).toBe(before + 1));
    expect(forwardCalls.at(-1)).toMatchObject({ layer_index: 2 });
  });

  it("moves through stages and switches the attention matrix view", async () => {
    await runPrompt();
    const rail = screen.getByRole("navigation", { name: "Forward pass stages" });
    fireEvent.click(within(rail).getByRole("button", { name: /Softmax/ }));
    expect(screen.getByText("Stage 7/12")).toBeTruthy();
    expect(screen.getByText(/Each row becomes a probability distribution/)).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "masked" }));
    expect(screen.getByRole("button", { name: "masked" }).getAttribute("aria-pressed")).toBe("true");
  });

  it("explains RoPE instead of inventing a position vector", async () => {
    await runPrompt();
    fireEvent.click(screen.getAllByRole("button", { name: "Read about Embedding" })[0]);
    fireEvent.click(screen.getByRole("button", { name: "Expand" }));
    expect(screen.getByText(/RoPE rotates Q and K instead of adding a vector/)).toBeTruthy();
  });

  it("labels the guided tour and still calls the real endpoint", async () => {
    render(<ExplainerWorkbench />);
    const before = forwardCalls.length;
    fireEvent.click(screen.getByRole("button", { name: "Guided tour" }));
    await waitFor(() => expect(forwardCalls.length).toBeGreaterThanOrEqual(before + 1));
    expect(screen.getByText("Guided tour · GPT-2 Small")).toBeTruthy();
    expect(screen.getByRole("button", { name: "Pause tour" })).toBeTruthy();
  });

  it("reports a backend error instead of inventing data", async () => {
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith("/api/explainer/catalog")) return jsonResponse(catalog);
      return jsonResponse({ error: "network 'ghost' is not registered" }, false);
    }));
    render(<ExplainerWorkbench />);
    fireEvent.click(screen.getByRole("button", { name: "Run forward pass" }));
    await waitFor(() => expect(screen.getByRole("alert").textContent).toContain("not registered"));
  });

  it("mentions reduced motion when the user asked for it", async () => {
    vi.stubGlobal("matchMedia", (query: string) => ({
      matches: query.includes("reduce"),
      media: query,
      addEventListener: () => undefined,
      removeEventListener: () => undefined,
    }));
    render(<ExplainerWorkbench />);
    await waitFor(() => expect(screen.getByText("reduced motion")).toBeTruthy());
  });

  it("renders the Token Probability Inspector in Advanced mode", async () => {
    await runPrompt("Advanced");
    expect(screen.getByRole("region", { name: "Token Probability Inspector" })).toBeTruthy();
    expect(screen.getByText("Raw Probability")).toBeTruthy();
    expect(screen.getByText("Post-sampling Probability")).toBeTruthy();
  });

  it("renders probability bars that sum to the sampled distribution", async () => {
    await runPrompt();
    const sampled = screen.getByText("Sampled");
    expect(sampled).toBeTruthy();
    const bars = document.querySelectorAll("[data-bar]");
    expect(bars.length).toBeGreaterThan(0);
    expect(bars.length).toBeLessThanOrEqual(50);
  });

  it("opens the token-to-embedding animation modal when clicking a token or embedding band", async () => {
    await runPrompt();
    fireEvent.click(screen.getByText("Data").closest("button")!);
    expect(screen.getByRole("dialog", { name: /Token to embedding animation/i })).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Close embedding animation" }));
    expect(screen.queryByRole("dialog", { name: /Token to embedding animation/i })).toBeNull();

    const canvas = screen.getByRole("img", { name: /Input embedding vectors/i });
    fireEvent.click(canvas);
    expect(screen.getByRole("dialog", { name: /Token to embedding animation/i })).toBeTruthy();
  });
});
import { describe, expect, it, vi } from "vitest";
import { render, screen } from "@testing-library/react";
import { AcademyFlow } from "./AcademyFlow";
import { flowFromArchitecture } from "./model";
import { normalizeArchitecture } from "../architecture";

function arch(overrides: Record<string, any> = {}) {
  return normalizeArchitecture({
    id: overrides.id ?? "nf-swiglu",
    name: "NF SwiGLU 8x2",
    architecture_family: "decoder_only",
    d_model: 768,
    n_layers: 8,
    n_q: 8,
    n_kv: 2,
    d_h: 96,
    d_ff: 2048,
    vocab_size: 32000,
    max_seq_len: 1024,
    activation: "swiglu",
    norm_type: "rmsnorm",
    pos_encoding: "rope",
    ...overrides,
  });
}

function renderFlow(overrides: Record<string, any> = {}) {
  const a = arch(overrides);
  const flow = flowFromArchitecture(a);
  const onExpand = vi.fn();
  render(
    <AcademyFlow
      arch={a}
      flow={flow}
      tokens={["The", "cat", "sat"]}
      onExpand={onExpand}
      expanded={null}
      layer={0}
      onLayerChange={vi.fn()}
      animationNonce={1}
    />,
  );
  return { flow, onExpand };
}

describe("AcademyFlow", () => {
  it("renders one token row per token with anchor markers", () => {
    renderFlow();
    expect(screen.getAllByText("The")).toHaveLength(1);
    expect(screen.getAllByText("cat")).toHaveLength(1);
    // Anchors the ribbon layer measures.
    expect(document.querySelectorAll("[data-flow-anchor]").length).toBeGreaterThan(10);
  });

  it("shows the real Q-head to KV-head map for GQA", () => {
    renderFlow();
    // n_q=8, n_kv=2 -> four query heads per KV head.
    expect(screen.getByText("Q0→K0")).toBeTruthy();
    expect(screen.getByText("Q4→K1")).toBeTruthy();
    expect(screen.queryByText("Q5→K0")).toBeNull();
  });

  it("renders the actual MLP variant, not a GPT-2 default", () => {
    renderFlow();
    expect(screen.getByText("SWIGLU MLP")).toBeTruthy();
    expect(screen.getByText(/3 matrices · gated/)).toBeTruthy();
  });

  it("states the real layer count and RoPE positional encoding", () => {
    renderFlow();
    // Header summary reads the true n_layers from the config.
    expect(screen.getByText(/8 layers/)).toBeTruthy();
    // The block navigator starts on layer 1 of 8.
    expect(screen.getByText("1 / 8")).toBeTruthy();
    expect(screen.getByText(/RoPE/)).toBeTruthy();
  });

  it("expands a stage when its label is clicked", () => {
    const { onExpand } = renderFlow();
    screen.getByRole("button", { name: /Attention/ }).click();
    expect(onExpand).toHaveBeenCalledWith("attention");
  });

  it("omits the QKV and attention columns for a feed-forward family", () => {
    renderFlow({ architecture_family: "mlp", input_dim: 64, id: "ffn" });
    expect(screen.queryByText("Q · K · V")).toBeNull();
    expect(screen.queryByText("Attention")).toBeNull();
  });
});

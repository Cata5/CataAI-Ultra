import { describe, expect, it } from "vitest";
import { normalizeArchitecture, type NormalizedArchitecture } from "../architecture";
import { flowFromArchitecture, stageTitle } from "./model";
import type { Box } from "./paths";
import { ribbonPath, rowEntryPath, adjustCurve } from "./paths";
import { GRADIENTS, GRADIENT_IDS, VECTOR_COLORS } from "./gradient";

function arch(overrides: Record<string, any> = {}) {
  return normalizeArchitecture({
    id: overrides.id ?? "gpt-small",
    name: "GPT small",
    architecture_family: "decoder_only",
    d_model: 768,
    n_layers: 12,
    n_q: 12,
    n_kv: 12,
    d_h: 64,
    d_ff: 3072,
    vocab_size: 50257,
    max_seq_len: 1024,
    activation: "gelu",
    norm_type: "layernorm",
    pos_encoding: "learned",
    tie_word_embeddings: true,
    ...overrides,
  });
}


describe("flowFromArchitecture", () => {
  it("derives standard multi-head attention with one KV head per query head", () => {
    const flow = flowFromArchitecture(arch());
    expect(flow.attentionMode).toBe("mha");
    expect(flow.kvHeadForQueryHead).toHaveLength(12);
    expect(new Set(flow.kvHeadForQueryHead).size).toBe(12);
    expect(flow.queryHeadsPerKvHead.every((heads) => heads.length === 1)).toBe(true);
  });

  it("draws real GQA grouping instead of a GPT-2 one-to-one head map", () => {
    const flow = flowFromArchitecture(arch({ n_q: 8, n_kv: 2, d_h: 96, activation: "swiglu" }));
    expect(flow.attentionMode).toBe("gqa");
    expect(flow.kvHeadForQueryHead).toEqual([0, 0, 0, 0, 1, 1, 1, 1]);
    expect(flow.queryHeadsPerKvHead).toEqual([[0, 1, 2, 3], [4, 5, 6, 7]]);
    expect(flow.limitations.some((l) => l.includes("shared by 4 query heads"))).toBe(true);
  });

  it("draws MQA when every query head shares one KV head", () => {
    const flow = flowFromArchitecture(arch({ n_q: 6, n_kv: 1, d_h: 128 }));
    expect(flow.attentionMode).toBe("mqa");
    expect(new Set(flow.kvHeadForQueryHead)).toEqual(new Set([0]));
  });

  it("represents gated MLPs with three matrices, not the GPT-2 two", () => {
    const gpt = flowFromArchitecture(arch({ activation: "gelu" }));
    expect(gpt.mlp.gated).toBe(false);
    expect(gpt.mlp.linearMatrices).toBe(2);

    const swiglu = flowFromArchitecture(arch({ activation: "swiglu" }));
    expect(swiglu.mlp.kind).toBe("swiglu");
    expect(swiglu.mlp.gated).toBe(true);
    expect(swiglu.mlp.linearMatrices).toBe(3);

    const geglu = flowFromArchitecture(arch({ activation: "geglu" }));
    expect(geglu.mlp.kind).toBe("geglu");
    expect(geglu.mlp.linearMatrices).toBe(3);
  });

  it("reflects the real positional encoding", () => {
    expect(flowFromArchitecture(arch({ pos_encoding: "learned" })).posEncoding.learned).toBe(true);
    expect(flowFromArchitecture(arch({ pos_encoding: "rope" })).posEncoding.learned).toBe(false);
    expect(flowFromArchitecture(arch({ pos_encoding: "rope" })).posEncoding.label.toLowerCase()).toContain("rotation");
  });

  it("honors the true layer count", () => {
    const flow = flowFromArchitecture(arch({ n_layers: 24 }));
    expect(flow.nLayers).toBe(24);
    const blocks = flow.nodes.find((node) => node.id === "blocks");
    expect(blocks?.caption).toContain("24 layers");
  });

  it("omits attention for feed-forward families and says so", () => {
    const flow = flowFromArchitecture(arch({ architecture_family: "mlp", input_dim: 64 }));
    expect(flow.hasAttention).toBe(false);
    expect(flow.visualizable).toBe(false);
    expect(flow.nodes.some((node) => node.id === "qkv")).toBe(false);
    expect(flow.limitations.length).toBeGreaterThan(0);
  });

  it("orders connectors along the forward pass and only references known gradients", () => {
    const flow = flowFromArchitecture(arch());
    const known = new Set(GRADIENT_IDS);
    for (const connector of flow.connectors) {
      expect(known.has(connector.gradient)).toBe(true);
    }
    expect(flow.connectors[0].id).toBe("tokens-embedding");
    expect(flow.connectors.at(-1)?.id).toBe("logits");
  });
});

describe("path geometry", () => {
  const source: Box = { left: 100, top: 10, right: 140, bottom: 60, width: 40, height: 50 };
  const target: Box = { left: 400, top: 30, right: 440, bottom: 80, width: 40, height: 50 };

  it("reduces the curve when anchors are close", () => {
    const near: Box = { ...source, left: 150, right: 190 };
    expect(adjustCurve(source, near, 80)).toBeLessThan(80);
    expect(adjustCurve(source, target, 80)).toBe(80);
  });

  it("emits a closed ribbon between two columns", () => {
    const d = ribbonPath(source, target, 80);
    expect(d.startsWith(`M ${source.right},${source.top}`)).toBe(true);
    expect(d.endsWith("Z")).toBe(true);
    // No NaN / undefined ever leaks into a path.
    expect(d).not.toMatch(/NaN|undefined|Infinity/);
  });

  it("emits an open stroke for row entries", () => {
    const d = rowEntryPath(source, target, 20);
    expect(d.startsWith("M")).toBe(true);
    expect(d).not.toMatch(/Z\s*$/);
    expect(d).not.toMatch(/NaN|undefined/);
  });
});

describe("gradient system", () => {
  it("keeps the required semantic assignment", () => {
    expect(VECTOR_COLORS.query).toBeTruthy();
    expect(VECTOR_COLORS.key).toBeTruthy();
    expect(VECTOR_COLORS.value).toBeTruthy();
    expect(VECTOR_COLORS.attention).toBeTruthy();
    expect(GRADIENTS["blue-blue"]).toBeDefined();
    expect(GRADIENTS["red-red"]).toBeDefined();
    expect(GRADIENTS["green-green"]).toBeDefined();
  });

  it("every gradient has valid stops", () => {
    for (const [id, stops] of Object.entries(GRADIENTS)) {
      expect(stops.length, id).toBeGreaterThanOrEqual(2);
      for (const stop of stops) {
        expect(stop.offset).toBeGreaterThanOrEqual(0);
        expect(stop.offset).toBeLessThanOrEqual(100);
        expect(stop.color).toMatch(/^#[0-9a-f]{6}$/i);
        expect(stop.opacity).toBeGreaterThanOrEqual(0);
        expect(stop.opacity).toBeLessThanOrEqual(1);
      }
    }
  });
});

describe("stageTitle", () => {
  it("labels every stage without falling through", () => {
    for (const stage of ["tokens", "embedding", "position", "qkv", "attention", "attention_out", "mlp", "blocks", "logits", "probabilities"] as const) {
      expect(stageTitle(stage)).toBeTruthy();
    }
  });
});

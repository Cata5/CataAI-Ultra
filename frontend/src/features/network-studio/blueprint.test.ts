import { describe, expect, it } from "vitest";
import { blueprintOverrides, LLM_BLUEPRINT_STAGES } from "./blueprint";

// The guide may only ever name components the registry actually exports; these
// ids were read from GET /api/networks/components (103 components).
const REGISTRY_IDS = [
  "embedding_position_module",
  "rmsnorm",
  "self_attention_module",
  "gated_ffn",
  "lm_head",
];

describe("LLM_BLUEPRINT_STAGES", () => {
  it("names five stages in flow order", () => {
    expect(LLM_BLUEPRINT_STAGES.map((s) => s.step)).toEqual([1, 2, 3, 4, 5]);
  });

  it("uses registry component ids, one per stage", () => {
    const ids = LLM_BLUEPRINT_STAGES.map((s) => s.componentId);
    expect(ids).toEqual(REGISTRY_IDS);
    expect(new Set(ids).size).toBe(ids.length);
  });

  it("formats the tensor flow it shows to the reader", () => {
    const embed = LLM_BLUEPRINT_STAGES[0];
    const head = LLM_BLUEPRINT_STAGES[4];
    expect(embed.shape(512, 12288)).toBe("[B, S] → [B, S, 512]");
    expect(head.shape(512, 12288)).toBe("[B, S, 512] → [B, S, 12288]");
  });
});

describe("blueprintOverrides", () => {
  it("maps the studio widths onto component config keys", () => {
    expect(
      blueprintOverrides({ d_model: 512, vocab_size: 12288, d_ff: 1280, n_q: 8, n_kv: 2 }),
    ).toEqual({
      d_model: 512,
      vocab_size: 12288,
      d_ff: 1280,
      n_heads: 8,
      n_kv_heads: 2,
      head_dim: 64,
    });
  });

  it("ignores missing, zero and non-finite widths", () => {
    expect(blueprintOverrides({ d_model: 0, vocab_size: Number.NaN, n_q: 0 })).toEqual({});
    expect(blueprintOverrides(undefined)).toEqual({});
  });

  it("prefers n_q/n_kv but accepts explicit head counts", () => {
    expect(blueprintOverrides({ n_heads: 6, n_kv_heads: 6, d_model: 384 })).toEqual({
      d_model: 384,
      n_heads: 6,
      n_kv_heads: 6,
      head_dim: 64,
    });
  });
});

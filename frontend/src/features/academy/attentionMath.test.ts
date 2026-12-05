import { describe, expect, it } from "vitest";
import { normalizeArchitecture } from "./architecture";
import { computeAttention, defaultCausal, headShareSummary } from "./attentionMath";

const decoder = normalizeArchitecture({ id: "test_decoder", name: "Test", architecture_family: "decoder_only", d_model: 128, n_layers: 4, n_q: 8, n_kv: 2, d_h: 16, d_ff: 256, vocab_size: 1000, activation: "swiglu", norm_type: "rmsnorm", pos_encoding: "rope", tie_word_embeddings: true, max_seq_len: 128 });
const encoder = normalizeArchitecture({ id: "test_encoder", name: "Encoder", architecture_family: "encoder_only", d_model: 128, n_layers: 4, n_q: 8, n_kv: 8, d_h: 16, d_ff: 256, vocab_size: 1000, activation: "gelu", norm_type: "layernorm", pos_encoding: "learned", pre_norm: false, tie_word_embeddings: true, max_seq_len: 128 });
const tokens = [{ id: 1, text: "The" }, { id: 2, text: "cat" }, { id: 3, text: "sat" }, { id: 4, text: "down" }];

describe("computeAttention", () => {
  it("returns a row-stochastic matrix from the actual softmax equation", () => {
    const result = computeAttention(decoder, tokens)!;
    expect(result).not.toBeNull();
    for (const row of result.weights) {
      expect(row.reduce((sum, value) => sum + value, 0)).toBeCloseTo(1, 10);
    }
  });

  it("masks future positions for causal decoders", () => {
    const result = computeAttention(decoder, tokens)!;
    expect(result.causal).toBe(true);
    expect(result.weights[0][1]).toBe(0);
    expect(result.weights[0][0]).toBe(1);
    expect(result.scores[0][1]).toBe(Number.NEGATIVE_INFINITY);
  });

  it("lets BERT-style encoders attend bidirectionally by default", () => {
    expect(defaultCausal(encoder)).toBe(false);
    const result = computeAttention(encoder, tokens)!;
    expect(result.weights[0][3]).toBeGreaterThan(0);
  });

  it("reuses the same K/V projection across a GQA group", () => {
    const head0 = computeAttention(decoder, tokens, { head: 0 })!;
    const head1 = computeAttention(decoder, tokens, { head: 1 })!;
    const head4 = computeAttention(decoder, tokens, { head: 4 })!;
    expect(head0.kvHead).toBe(0);
    expect(head1.kvHead).toBe(0);
    expect(head4.kvHead).toBe(1);
    expect(head0.parts[0].key).toEqual(head1.parts[0].key);
    expect(head0.parts[0].value).toEqual(head1.parts[0].value);
    expect(head0.parts[0].query).not.toEqual(head1.parts[0].query);
    expect(head0.parts[0].key).not.toEqual(head4.parts[0].key);
    expect(headShareSummary(decoder)).toContain("4 query heads");
  });

  it("is deterministic for the same architecture, tokens and seed", () => {
    const a = computeAttention(decoder, tokens, { head: 2, seed: "fixed" })!;
    const b = computeAttention(decoder, tokens, { head: 2, seed: "fixed" })!;
    expect(a.weights).toEqual(b.weights);
    const c = computeAttention(decoder, tokens, { head: 3, seed: "fixed" })!;
    expect(c.weights).not.toEqual(a.weights);
  });

  it("returns null when the architecture has no attention", () => {
    const mlp = normalizeArchitecture({ id: "mlp", name: "MLP", architecture_family: "mlp", d_model: 128, n_layers: 2, d_ff: 256, input_dim: 32, output_head: { type: "classifier", num_classes: 2 } });
    expect(computeAttention(mlp, tokens)).toBeNull();
  });
});

import type { ExplainerPayload, VectorGrid } from "./types";

export function grid(rows: number, dims: number, value = 0.5): VectorGrid {
  return { rows: Array.from({ length: rows }, (_, row) => Array.from({ length: dims }, (_, dim) => value * (row + 1) * (dim % 2 === 0 ? 1 : -1))), dims, sampled: dims < 64 };
}

export function matrix(rows: number, fill: (row: number, col: number) => number | null): Array<Array<number | null>> {
  return Array.from({ length: rows }, (_, row) => Array.from({ length: rows }, (_, col) => fill(row, col)));
}

export interface PayloadOptions {
  nHeads?: number;
  nKvHeads?: number;
  kind?: "mha" | "mqa" | "gqa";
  tokens?: string[];
  maskKind?: "none" | "causal" | "sliding_window";
  ffnKind?: string;
  posKind?: string;
}

export function makePayload(options: PayloadOptions = {}): ExplainerPayload {
  const tokens = options.tokens ?? ["<|bos|>", "Data", " visualization", " empowers"];
  const rows = tokens.length;
  const nHeads = options.nHeads ?? 4;
  const nKvHeads = options.nKvHeads ?? 2;
  const kind = options.kind ?? (nHeads === nKvHeads ? "mha" : nKvHeads === 1 ? "mqa" : "gqa");
  const maskKind = options.maskKind ?? "causal";
  const causal = (row: number, col: number) => (col <= row ? 0.25 : null);
  const logits = Array.from({ length: 128 }, (_, index) => (index % 7) * 0.3 + index * 0.01);

  return {
    model: {
      family: "causal_lm",
      n_layers: 3,
      d_model: 64,
      d_h: 16,
      vocab_size: 12288,
      max_seq_len: 1024,
      norm_type: "rmsnorm",
      pos_encoding: options.posKind ?? "rope",
      position_is_additive: false,
      ffn_kind: options.ffnKind ?? "swiglu",
      attention_kind: kind,
      n_heads: nHeads,
      n_kv_heads: nKvHeads,
      tied_embeddings: true,
      total_parameters: 1_000_000,
      block_types: ["TransformerBlock"],
    },
    tokens: { ids: tokens.map((_, index) => index + 4), count: rows },
    tokenizer: { vocab_size: 12288, token_text: tokens },
    embeddings: {
      token: grid(rows, 16),
      position: grid(rows, 16, 0.1),
      input: grid(rows, 16, 0.2),
      final_norm: grid(rows, 16, 0.3),
      position_kind: options.posKind ?? "rope",
      position_is_additive: false,
      rope_note: "RoPE rotates Q and K instead of adding a vector.",
    },
    layers: [
      { index: 0, type: "transformer", delta_norm: 1.2, output_norm: 3.4 },
      { index: 1, type: "transformer", delta_norm: 0.8, output_norm: 3.9 },
      { index: 2, type: "transformer", delta_norm: 0.4, output_norm: 4.1 },
    ],
    layer: {
      index: 0,
      type: "transformer",
      pre_norm: true,
      residual_scale: 1,
      input: grid(rows, 16, 0.2),
      output: grid(rows, 16, 0.3),
      norm1: grid(rows, 16, 0.4),
      conv: null,
      residual_after_attention: grid(rows, 16, 0.35),
      attention: {
        kind,
        n_heads: nHeads,
        n_kv_heads: nKvHeads,
        group_size: nHeads / nKvHeads,
        d_head: 16,
        causal: maskKind !== "none",
        window_size: maskKind === "sliding_window" ? 2 : null,
        mask_kind: maskKind,
        rope: (options.posKind ?? "rope") === "rope",
        qk_norm: false,
        dropout: 0,
        head_index: 0,
        kv_head_index: 0,
        q_proj: grid(rows, 16),
        k_proj: grid(rows, 16, 0.3),
        v_proj: grid(rows, 16, 0.4),
        q: grid(rows, 16),
        k: grid(rows, 16, 0.3),
        v: grid(rows, 16, 0.4),
        kv_shared_by_heads: Array.from({ length: nHeads }, (_, head) => Math.floor(head / (nHeads / nKvHeads))),
        scores: matrix(rows, (row, col) => (row - col) * 0.5),
        scaled: matrix(rows, (row, col) => (row - col) * 0.125),
        masked: matrix(rows, causal),
        probabilities: matrix(rows, causal),
        head_output: grid(rows, 16, 0.2),
        concat: grid(rows, 64, 0.1),
        output: grid(rows, 64, 0.12),
        projections: { q_out_features: 64, k_out_features: 32, v_out_features: 32, out_features: 64 },
        scale: 0.25,
      },
      mlp: {
        kind: options.ffnKind ?? "swiglu",
        input: grid(rows, 64, 0.1),
        gate: grid(rows, 128, 0.05),
        up: grid(rows, 128, 0.07),
        expanded: grid(rows, 128, 0.06),
        activation_name: (options.ffnKind ?? "swiglu") === "swiglu" ? "SiLU" : "GELU",
        formula: "act(gate) * up",
        output: grid(rows, 64, 0.09),
        note: null,
      },
      verification: { attention_max_abs_diff: 1e-9, mlp_max_abs_diff: 2e-9, block_max_abs_diff: 3e-9, tolerance: 1e-4, ok: true },
    },
    layer_index: 0,
    logits,
    data_source: "live-weights",
    source: { weights: "default model (untrained weights)", checkpoint: null, network_id: null, prompt: "Data visualization empowers", truncated: false, requested_tokens: 16 },
    device: "cpu",
  };
}

// The five stages every causal LM shares, named by registry component id so the
// guide can never drift from what the studio can actually build. Legacy
// layer-type nodes (Embedding / GQAAttention / SwiGLU / Linear) are not mappable
// by the backend canvas parser, and inserting them produced nodes the studio then
// reported as "no component".
export type BlueprintStage = {
  step: number;
  componentId: string;
  name: string;
  shape: (d: number, v: number) => string;
  description: string;
};

export const LLM_BLUEPRINT_STAGES: BlueprintStage[] = [
  {
    step: 1,
    componentId: "embedding_position_module",
    name: "Embedding + Position",
    shape: (d: number, _v: number) => `[B, S] → [B, S, ${d}]`,
    description: "Looks each token up in a learned table and adds its order signal.",
  },
  {
    step: 2,
    componentId: "rmsnorm",
    name: "RMSNorm",
    shape: (d: number, _v: number) => `[B, S, ${d}] → [B, S, ${d}]`,
    description: "Rescales each token vector to unit root-mean-square before attention.",
  },
  {
    step: 3,
    componentId: "self_attention_module",
    name: "Self-Attention",
    shape: (d: number, _v: number) => `[B, S, ${d}] → [B, S, ${d}]`,
    description: "Causal attention with grouped queries: a token only sees what came before it.",
  },
  {
    step: 4,
    componentId: "gated_ffn",
    name: "Gated FFN",
    shape: (d: number, _v: number) => `[B, S, ${d}] → [B, S, ${d}]`,
    description: "Widens each token to d_ff, gates it with SiLU, projects back to the residual width.",
  },
  {
    step: 5,
    componentId: "lm_head",
    name: "Language Model Head",
    shape: (d: number, v: number) => `[B, S, ${d}] → [B, S, ${v}]`,
    description: "Projects hidden states back to vocabulary logits for the next token.",
  },
];

// Widths a global config shares with the canvas components, so a preset or a saved
// network can be poured into real registry blocks instead of legacy layer types.
const BLUEPRINT_WIDTH_KEYS = ["d_model", "vocab_size", "d_ff"] as const;

/**
 * Translates a studio global config into component config overrides. Only keys a
 * component actually declares are applied by the caller, so a mismatch can never
 * invent a field; head_dim is derived because the registry stores it explicitly.
 */
export function blueprintOverrides(config: any): Record<string, number> {
  const overrides: Record<string, number> = {};
  for (const key of BLUEPRINT_WIDTH_KEYS) {
    const value = Number(config?.[key]);
    if (Number.isFinite(value) && value > 0) overrides[key] = value;
  }
  const heads = Number(config?.n_q ?? config?.n_heads);
  const kvHeads = Number(config?.n_kv ?? config?.n_kv_heads);
  if (Number.isFinite(heads) && heads > 0) overrides.n_heads = heads;
  if (Number.isFinite(kvHeads) && kvHeads > 0) overrides.n_kv_heads = kvHeads;
  if (overrides.d_model && overrides.n_heads) {
    overrides.head_dim = Math.floor(overrides.d_model / overrides.n_heads);
  }
  return overrides;
}

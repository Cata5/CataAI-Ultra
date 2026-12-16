/**
 * Shapes returned by /api/explainer/*. Every field is produced by a real
 * forward pass of the selected network (src/networks/explainer.py); the UI must
 * never invent vectors or attention weights when a field is missing.
 */

export interface VectorGrid {
  rows: number[][];
  dims: number;
  sampled: boolean;
}

export interface AttentionDetail {
  kind: "mha" | "mqa" | "gqa";
  stream_kind?: "cross" | "encoder_self" | "decoder_self";
  row_tokens?: string[];
  col_tokens?: string[];
  n_heads: number;
  n_kv_heads: number;
  group_size: number;
  d_head: number;
  causal: boolean;
  window_size: number | null;
  mask_kind: "none" | "causal" | "sliding_window";
  rope: boolean;
  qk_norm: boolean;
  dropout: number;
  head_index: number;
  kv_head_index: number;
  q_proj: VectorGrid;
  k_proj: VectorGrid;
  v_proj: VectorGrid;
  q: VectorGrid;
  k: VectorGrid;
  q_pre_rope?: VectorGrid | null;
  k_pre_rope?: VectorGrid | null;
  v: VectorGrid;
  kv_shared_by_heads: number[];
  scores: Array<Array<number | null>>;
  scaled: Array<Array<number | null>>;
  masked: Array<Array<number | null>>;
  probabilities: Array<Array<number | null>>;
  head_output: VectorGrid;
  concat: VectorGrid;
  output: VectorGrid;
  projections: {
    q_out_features: number;
    k_out_features: number;
    v_out_features: number;
    out_features: number;
  };
  scale: number;
}

export interface MlpDetail {
  kind: string;
  input: VectorGrid | null;
  gate: VectorGrid | null;
  up: VectorGrid | null;
  expanded: VectorGrid | null;
  activation_name: string | null;
  output: VectorGrid | null;
  formula?: string;
  note?: string | null;
}

export interface LayerVerification {
  attention_max_abs_diff?: number;
  mlp_max_abs_diff?: number;
  block_max_abs_diff?: number;
  tolerance?: number;
  ok?: boolean;
}

export interface LayerDetail {
  index: number | null;
  type: "transformer" | "opaque";
  pre_norm: boolean;
  residual_scale: number;
  input: VectorGrid | null;
  output: VectorGrid | null;
  norm1: VectorGrid | null;
  conv: VectorGrid | null;
  residual_after_attention: VectorGrid | null;
  attention?: AttentionDetail;
  attention_streams?: {
    cross: AttentionDetail | null;
    encoder_self: AttentionDetail | null;
    decoder_self: AttentionDetail | null;
  };
  mlp?: MlpDetail;
  reason?: string;
  verification: LayerVerification;
}

export interface ModelDescription {
  family: string;
  n_layers: number;
  d_model: number;
  d_h?: number;
  vocab_size: number;
  max_seq_len: number;
  norm_type: string;
  pos_encoding: string;
  position_is_additive: boolean;
  ffn_kind: string | null;
  attention_kind: "mha" | "mqa" | "gqa" | null;
  n_heads: number;
  n_kv_heads: number;
  local_conv?: boolean;
  qk_norm?: boolean;
  kernel_size?: number;
  tied_embeddings: boolean;
  total_parameters: number;
  block_types: string[];
}

export interface Gpt2MemoryStats {
  cuda_available: boolean;
  allocated_mb: number;
  reserved_mb: number;
  peak_allocated_mb: number;
  peak_reserved_mb: number;
  free_vram_mb: number | null;
  total_vram_mb: number | null;
  kv_cache_mb: number;
}

export interface Gpt2RuntimeStatus {
  state: "unloaded" | "loading" | "ready" | "inferring" | "unloading" | "suspended_for_training" | "error";
  label: string;
  model_loaded: boolean;
  training_active: boolean;
  reload_available: boolean;
  active_inferences: number;
  last_error: string | null;
  last_unload_duration_ms: number | null;
  model_id: string;
  device: string;
  dtype: string;
  load_time_ms: number | null;
  used_safetensors: boolean | null;
  sdpa_backends: Record<string, boolean> | null;
  memory: Gpt2MemoryStats;
}

export interface ExplainerPayload {
  model: ModelDescription;
  tokens: { ids: number[]; count: number };
  tokenizer: { vocab_size: number; token_text: string[]; bos_token_id?: number; eos_token_id?: number };
  embeddings: {
    token: VectorGrid;
    position: VectorGrid;
    input: VectorGrid;
    final_norm: VectorGrid | null;
    position_kind: string;
    position_is_additive: boolean;
    rope_note?: string;
  };
  layers: Array<{ index: number; type: string; delta_norm: number | null; output_norm: number | null }>;
  layer: LayerDetail | null;
  layer_index: number;
  logits: number[];
  data_source: "live-weights";
  performance?: {
    mode: string;
    latency_ms: number;
    dtype: string;
    device: string;
    sdpa_backends?: Record<string, boolean>;
    used_safetensors?: boolean;
    load_time_ms?: number | null;
  };
  memory?: Gpt2MemoryStats;
  runtime?: Gpt2RuntimeStatus;
  source: {
    weights: string;
    checkpoint: string | null;
    network_id: string | null;
    prompt: string;
    truncated: boolean;
    requested_tokens: number;
  };
  device?: string;
  limitation?: string;
}

export interface ExplainerArchitecture {
  model: ModelDescription & {
    blocks: Array<{ index: number; type: string; parameters: number }>;
  };
  weights: string;
  source: "config";
}

export interface ExplainerCatalogEntry {
  id: string;
  name: string;
  task?: string | null;
  family: string;
  d_model: number;
  n_layers: number;
  n_heads: number;
  n_kv_heads: number;
  d_ff: number;
  vocab_size: number;
  parameters?: number | null;
  canvas_nodes: number;
  explainable: boolean;
}

export interface ExplainerCatalog {
  architectures: ExplainerCatalogEntry[];
  checkpoints: Array<{
    path: string;
    name: string;
    step?: number | null;
    val_loss?: number | null;
    network_id?: string | null;
    size_bytes?: number | null;
  }>;
  tokenizer: { vocab_size?: number; bos_token_id?: number; eos_token_id?: number; name?: string; error?: string };
  default_model: { label: string; source: string };
}

export interface ForwardRequest {
  prompt: string;
  network_id?: string | null;
  checkpoint?: string | null;
  layer_index?: number;
  head_index?: number;
  max_tokens?: number;
  vector_dims?: number;
}

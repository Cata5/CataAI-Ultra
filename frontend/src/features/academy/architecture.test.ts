import { describe, expect, it } from "vitest";
import { attentionModeFor, headGroupMap, normalizeArchitecture } from "./architecture";
import { buildArchitectureGraph } from "./architectureGraph";
import type { AcademyConfig } from "./architecture";

const fixtures: Record<string, AcademyConfig> = {
  general_causal_48m: { id: "general_causal_48m", name: "Baseline", architecture_family: "decoder_only", vocab_size: 12288, max_seq_len: 2048, d_model: 512, n_layers: 16, n_q: 8, n_kv: 2, d_h: 64, d_ff: 1280, norm_type: "rmsnorm", activation: "swiglu", pos_encoding: "rope", use_local_conv: true, conv_kernel_size: 4, qk_norm: true, pre_norm: true, tie_word_embeddings: true, total_parameters: 48531968, output_head: { type: "lm_head" } },
  llama_compat_48m: { id: "llama_compat_48m", name: "Llama", architecture_family: "decoder_only", architecture: "llama", vocab_size: 12288, max_seq_len: 2048, d_model: 512, n_layers: 16, n_q: 8, n_kv: 2, d_h: 64, d_ff: 1280, norm_type: "rmsnorm", activation: "swiglu", pos_encoding: "rope", use_local_conv: false, conv_kernel_size: 1, qk_norm: false, pre_norm: true, tie_word_embeddings: true, total_parameters: 48251392 },
  mini_gpt_15m: { id: "mini_gpt_15m", name: "Mini", architecture_family: "decoder_only", vocab_size: 12288, max_seq_len: 1024, d_model: 384, n_layers: 8, n_q: 6, n_kv: 6, d_h: 64, d_ff: 1152, norm_type: "layernorm", activation: "gelu", pos_encoding: "learned", use_local_conv: false, qk_norm: false, pre_norm: true, tie_word_embeddings: true, total_parameters: 16921344 },
  bert_encoder_25m: { id: "bert_encoder_25m", name: "BERT", architecture_family: "encoder_only", vocab_size: 12288, max_seq_len: 512, d_model: 448, n_layers: 10, n_q: 7, n_kv: 7, d_h: 64, d_ff: 1344, norm_type: "layernorm", activation: "gelu", pos_encoding: "learned", use_local_conv: false, qk_norm: false, pre_norm: false, tie_word_embeddings: true, total_parameters: 25824514, output_head: { type: "classifier", num_classes: 2 } },
  hybrid_cnn_transformer_20m: { id: "hybrid_cnn_transformer_20m", name: "Hybrid", architecture_family: "hybrid", vocab_size: 12288, max_seq_len: 1024, d_model: 416, n_layers: 10, n_q: 8, n_kv: 2, d_h: 52, d_ff: 1040, norm_type: "rmsnorm", activation: "swiglu", pos_encoding: "rope", use_local_conv: true, conv_kernel_size: 5, qk_norm: true, pre_norm: true, tie_word_embeddings: true, total_parameters: 22603984 },
  deep_mlp_5m: { id: "deep_mlp_5m", name: "MLP", architecture_family: "mlp", input_dim: 256, d_model: 512, n_layers: 6, d_ff: 1024, norm_type: "layernorm", activation: "silu", total_parameters: 6444554, output_head: { type: "classifier", num_classes: 10 } },
  conv1d_network_4m: { id: "conv1d_network_4m", name: "CNN", architecture_family: "cnn", input_dim: 128, d_model: 384, n_layers: 8, kernel_size: 5, norm_type: "rmsnorm", activation: "gelu", total_parameters: 3595778, output_head: { type: "classifier", num_classes: 2 } },
};

describe("normalizeArchitecture", () => {
  it.each(Object.entries(fixtures))("reproduces the registry parameter count for %s", (id, config) => {
    const arch = normalizeArchitecture(config);
    expect(arch.knownParams).toBe(config.total_parameters);
    expect(arch.paramsExact).toBe(true);
    expect(arch.components.reduce((sum, c) => sum + c.params, 0)).toBe(config.total_parameters);
    const graph = buildArchitectureGraph(arch, { expanded: true, activeLayer: 0 });
    const childSum = graph.nodes.filter((node) => node.groupId).reduce((sum, node) => sum + node.params, 0);
    expect(childSum).toBe(arch.layers[0].params);
  });

  it("detects the legacy CausalLM routing exactly like the estimator", () => {
    expect(normalizeArchitecture(fixtures.general_causal_48m).legacyStack).toBe(true);
    expect(normalizeArchitecture(fixtures.llama_compat_48m).legacyStack).toBe(false);
    expect(normalizeArchitecture({ ...fixtures.general_causal_48m, layers_config: [{}] }).legacyStack).toBe(false);
  });

  it("reports GQA and preserves real head groups", () => {
    const arch = normalizeArchitecture(fixtures.general_causal_48m);
    expect(arch.attentionMode).toBe("gqa");
    expect(arch.groupSize).toBe(4);
    expect(headGroupMap(8, 2)).toEqual([0, 0, 0, 0, 1, 1, 1, 1]);
    expect(attentionModeFor(8, 8)).toBe("mha");
    expect(attentionModeFor(8, 1)).toBe("mqa");
  });

  it("reports heterogeneous layers and unsupported custom modules instead of faking them", () => {
    const arch = normalizeArchitecture({
      ...fixtures.mini_gpt_15m,
      n_layers: 3,
      layers_config: [{ d_model: 384 }, { d_model: 192, d_ff: 768, n_q: 3, n_kv: 3, d_h: 64 }, { custom_module: "my_block" }],
    });
    expect(arch.layers.map((layer) => layer.dModel)).toEqual([384, 192, 384]);
    expect(arch.layers[2].paramsExact).toBe(false);
    expect(arch.paramsExact).toBe(false);
    expect(arch.unsupported.join(" ")).toContain("my_block");
  });
});

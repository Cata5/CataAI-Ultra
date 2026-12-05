/**
 * Architecture normalization for NeuralFoundry Academy.
 * Reads the same fields as the backend factory and estimator. No mock architectures.
 */

import type { NetworkConfig } from "@/types/api";

export type AcademyConfig = NetworkConfig & Record<string, any>;
export type ArchitectureFamily = "decoder_only" | "encoder_only" | "encoder_decoder" | "hybrid" | "mlp" | "cnn" | "unknown";
export type ComponentKind = "io" | "embed" | "pos" | "norm" | "attn" | "mlp" | "conv" | "head" | "block" | "custom" | "unsupported";

export interface ParamBreakdown {
  embedding: number; position: number; attention: number; ffn: number;
  conv: number; norm: number; head: number; total: number;
}

export interface LayerBlueprint {
  index: number; dModel: number; nQ: number; nKv: number; dH: number; dFf: number;
  activation: string; kernelSize: number; useLocalConv: boolean; qkNorm: boolean;
  preNorm: boolean; bias: boolean; customModule?: string; params: number; paramsExact: boolean;
}

export interface ArchitectureComponent {
  id: string; label: string; kind: ComponentKind;
  category: keyof Omit<ParamBreakdown, "total"> | "none";
  params: number; shape: string; description: string; formula?: string;
  repeated?: number; unsupported?: boolean;
  parts?: { label: string; params: number; formula?: string }[];
}

export interface NormalizedArchitecture {
  id: string; name: string; description: string; config: AcademyConfig;
  family: ArchitectureFamily; familyLabel: string; architectureLabel: string; implementationLabel: string;
  supported: boolean; legacyStack: boolean; isCustom: boolean;
  vocabSize: number; dModel: number; nLayers: number; nQ: number; nKv: number; dH: number;
  dFf: number; kernelSize: number; maxSeqLen: number; activation: string; normType: string;
  posEncoding: string; preNorm: boolean; useLocalConv: boolean; qkNorm: boolean; tieEmbeddings: boolean;
  attentionMode: "mha" | "gqa" | "mqa" | "none"; groupSize: number;
  layers: LayerBlueprint[]; components: ArchitectureComponent[]; breakdown: ParamBreakdown;
  knownParams: number; reportedParams: number | null; mismatchPct: number | null; paramsExact: boolean;
  warnings: string[]; unsupported: string[];
  memory: { weightsMB: number; trainingMB: number; inferenceMB: number; kvCacheMB: (seqLen: number) => number };
}

const MB = 1024 * 1024;
export function asConfig(raw: NetworkConfig | Record<string, any>): AcademyConfig { return (raw || {}) as AcademyConfig; }
export function int(value: unknown, fallback: number): number {
  const parsed = Number(value);
  return Number.isFinite(parsed) ? Math.max(1, Math.floor(parsed)) : fallback;
}

export function normalizeFamily(value: unknown): ArchitectureFamily {
  const family = String(value || "decoder_only").toLowerCase();
  if (["decoder_only", "encoder_only", "encoder_decoder", "hybrid", "mlp", "cnn"].includes(family)) return family as ArchitectureFamily;
  return "unknown";
}

export function familyLabel(family: ArchitectureFamily): string {
  switch (family) {
    case "decoder_only": return "Decoder-only Transformer";
    case "encoder_only": return "Encoder-only Transformer";
    case "encoder_decoder": return "Encoder-decoder Transformer";
    case "hybrid": return "Hybrid convolution + attention";
    case "mlp": return "Deep MLP";
    case "cnn": return "Causal 1D CNN";
    default: return "Unsupported family";
  }
}

export function attentionModeFor(nQ: number, nKv: number): "mha" | "gqa" | "mqa" | "none" {
  if (nQ <= 0 || nKv <= 0) return "none";
  if (nKv === 1) return "mqa";
  if (nKv >= nQ) return "mha";
  return "gqa";
}

export function headGroupMap(nQ: number, nKv: number): number[] {
  const q = Math.max(1, nQ);
  const kv = Math.max(1, Math.min(nKv, q));
  const group = q / kv;
  return Array.from({ length: q }, (_, head) => Math.min(kv - 1, Math.floor(head / group)));
}

export function architectureLabel(config: AcademyConfig, family: ArchitectureFamily): string {
  const id = String(config.id || "").toLowerCase();
  const arch = String(config.architecture || "").toLowerCase();
  if (arch === "llama" || id.includes("llama")) return "Llama-style decoder";
  if (id.includes("mini_gpt")) return "Mini-GPT";
  if (family === "encoder_only" && (id.includes("bert") || arch === "bert")) return "BERT-style encoder";
  if (family === "hybrid") return "Hybrid local/global";
  if (family === "decoder_only" && config.use_local_conv) return "LocalConv Transformer++";
  if (family === "encoder_decoder") return "Encoder-decoder";
  if (family === "mlp") return "Feed-forward network";
  if (family === "cnn") return "Convolutional network";
  if (family === "decoder_only") return arch === "gpt" ? "GPT-style decoder" : "Decoder Transformer";
  return familyLabel(family);
}

export function formatParamCount(value: number, digits = 2): string {
  if (!Number.isFinite(value) || value < 0) return "—";
  if (value >= 1e9) return `${(value / 1e9).toFixed(digits)}B`;
  if (value >= 1e6) return `${(value / 1e6).toFixed(digits)}M`;
  if (value >= 1e3) return `${(value / 1e3).toFixed(digits)}K`;
  return `${Math.round(value)}`;
}
export function formatExact(value: number): string {
  if (!Number.isFinite(value)) return "—";
  return Math.round(value).toLocaleString("en-US");
}
export function formatMB(value: number, digits = 1): string {
  if (!Number.isFinite(value)) return "—";
  if (value >= 1024) return `${(value / 1024).toFixed(digits)} GB`;
  return `${value.toFixed(digits)} MB`;
}

function layerSpec(config: AcademyConfig, index: number): Record<string, any> {
  const layers = Array.isArray(config.layers_config) ? config.layers_config : [];
  return layers[index] && typeof layers[index] === "object" ? layers[index] : {};
}
function normMultiplier(normType: string): number {
  return ["layernorm", "batchnorm", "groupnorm"].includes(normType) ? 2 : 1;
}

export function normalizeArchitecture(raw: NetworkConfig | Record<string, any>, options?: { isCustom?: boolean }): NormalizedArchitecture {
  const config = asConfig(raw);
  const family = normalizeFamily(config.architecture_family || config.architecture_type);
  const supported = family !== "unknown";
  const vocabSize = int(config.vocab_size, 12288);
  const dModel = int(config.d_model, 512);
  const nLayers = int(config.n_layers, 8);
  const nQ = int(config.n_q, 8);
  const nKv = Math.max(1, Math.min(int(config.n_kv, 2), nQ));
  const dH = int(config.d_h, Math.max(1, Math.floor(dModel / nQ)));
  const dFf = int(config.d_ff, 1280);
  const kernelSize = family === "cnn" ? int(config.layers_config?.[0]?.kernel_size, 3) : int(config.conv_kernel_size ?? config.kernel_size, 4);
  const maxSeqLen = int(config.max_seq_len, 1024);
  const normType = String(config.norm_type || "rmsnorm").toLowerCase();
  const normMult = normMultiplier(normType);
  const layersConfig = Array.isArray(config.layers_config) ? config.layers_config : [];
  const headSpec = config.output_head && typeof config.output_head === "object" ? config.output_head : { type: "lm_head" };
  const headType = String(headSpec.type || "lm_head").toLowerCase();
  const tieEmbeddings = config.tie_word_embeddings !== false;
  const useLocalConv = Boolean(config.use_local_conv);
  const legacyStack = (family === "decoder_only" || family === "hybrid") && useLocalConv && layersConfig.length === 0 && headType === "lm_head";
  const activation = String(legacyStack ? "swiglu" : (config.activation || "swiglu")).toLowerCase();
  const posEncoding = String(legacyStack ? "rope" : (config.pos_encoding || "rope")).toLowerCase();
  const preNorm = legacyStack ? true : config.pre_norm !== false;
  const qkNorm = legacyStack ? true : Boolean(config.qk_norm);
  const attentionMode = ["mlp", "cnn", "unknown"].includes(family) ? "none" : attentionModeFor(nQ, nKv);
  const groupSize = nKv > 0 ? Math.max(1, Math.floor(nQ / nKv)) : 0;
  const warnings: string[] = [];
  const unsupported: string[] = [];
  if (!supported) unsupported.push(`Architecture family "${String(config.architecture_family || config.architecture_type || "unknown")}" is not implemented by the Academy visualizer.`);
  if (!["mlp", "cnn", "unknown"].includes(family)) {
    if (nQ * dH !== dModel) warnings.push(`n_q × d_h = ${nQ} × ${dH} = ${nQ * dH}, but d_model is ${dModel}.`);
    if (dModel % nQ !== 0) warnings.push(`d_model (${dModel}) is not divisible by n_q (${nQ}).`);
    if (nKv > nQ) warnings.push(`n_kv (${nKv}) is greater than n_q (${nQ}); the visualizer clamps KV heads.`);
    if (nQ % nKv !== 0) warnings.push(`n_q (${nQ}) is not divisible by n_kv (${nKv}); GQA grouping is not integral.`);
  }
  if (layersConfig.length > 0) {
    if (layersConfig.length < nLayers) warnings.push(`layers_config defines ${layersConfig.length} layers; the remaining ${nLayers - layersConfig.length} use top-level settings.`);
    if (layersConfig.length > nLayers) warnings.push(`layers_config defines ${layersConfig.length} layers; only the first ${nLayers} are instantiated.`);
  }
  if (legacyStack) warnings.push("NeuralFoundry routes this config to CausalLM: SwiGLU, RMSNorm, RoPE, QK-norm and four LocalConv layers are active regardless of the modular fields.");
  if (family === "cnn" && layersConfig.length === 0 && Number(config.kernel_size || config.conv_kernel_size || 3) !== kernelSize) warnings.push(`The CNN factory instantiates kernel_size=3 for top-level blocks; the saved kernel_size=${config.kernel_size ?? config.conv_kernel_size} is not read. The diagram shows the instantiated value.`);
  if (!["lm_head", "classifier"].includes(headType)) warnings.push(`Output head "${headType}" is not interpreted; the preview uses the configured LM shape.`);

  const layers: LayerBlueprint[] = [];
  let attentionTotal = 0, ffnTotal = 0, convTotal = 0, normLayerTotal = 0, customCount = 0;
  for (let index = 0; index < nLayers; index += 1) {
    const spec = layerSpec(config, index);
    const bDim = int(spec.d_model, dModel);
    const bNq = int(spec.n_q, nQ);
    const bNkv = Math.max(1, Math.min(int(spec.n_kv, nKv), bNq));
    const bDh = int(spec.d_h, Math.max(1, Math.floor(bDim / bNq)));
    const bDff = int(spec.d_ff, dFf);
    const bAct = String(legacyStack ? "swiglu" : (spec.activation || activation)).toLowerCase();
    const bConv = Boolean(spec.use_local_conv ?? useLocalConv);
    const bKernel = family === "cnn" ? int(spec.kernel_size, 3) : int(spec.conv_kernel_size ?? spec.kernel_size, kernelSize);
    const bQk = legacyStack ? true : Boolean(spec.qk_norm ?? qkNorm);
    const customModule = spec.custom_module ? String(spec.custom_module) : undefined;
    const bBias = Boolean(spec.bias ?? config.bias) && !legacyStack;
    let layerAttention = 0, layerFfn = 0, layerConv = 0, layerNorm = 0;
    let exact = true;
    if (customModule) {
      customCount += 1;
      exact = false;
      unsupported.push(`Layer ${index} uses custom module "${customModule}". Its internals and parameter count are not interpreted.`);
    } else if (family === "mlp") {
      layerFfn = bDim * bDff + bDff + bDff * bDim + bDim;
      layerNorm = bDim * normMult;
    } else if (family === "cnn") {
      const cKernel = int(spec.kernel_size, bKernel);
      layerConv = bDim * bDim * cKernel + bDim;
      layerNorm = bDim * normMult;
    } else if (supported) {
      const q = bDim * (bNq * bDh), k = bDim * (bNkv * bDh), v = bDim * (bNkv * bDh);
      const out = bNq * bDh * bDim;
      const qk = bQk || legacyStack ? 2 * bDh : 0;
      const bias = bBias ? bNq * bDh + 2 * bNkv * bDh + bDim : 0;
      layerAttention = q + k + v + out + qk + bias;
      if (["swiglu", "geglu"].includes(bAct)) {
        layerFfn = bDim * bDff + bDim * bDff + bDff * bDim;
        if (bBias) layerFfn += 2 * bDff + bDim;
      } else {
        layerFfn = bDim * bDff + bDff * bDim;
        if (bBias) layerFfn += bDff + bDim;
      }
      if (bConv && legacyStack) layerConv = (3 * bDim + 2 * bNkv * bDh + 2 * bDff) * bKernel;
      else if (bConv) layerConv = bDim * bKernel;
      layerNorm = 2 * bDim * normMult;
    }
    attentionTotal += layerAttention; ffnTotal += layerFfn; convTotal += layerConv; normLayerTotal += layerNorm;
    layers.push({ index, dModel: bDim, nQ: bNq, nKv: bNkv, dH: bDh, dFf: bDff, activation: bAct, kernelSize: bKernel, useLocalConv: bConv, qkNorm: bQk, preNorm, bias: bBias, customModule, params: layerAttention + layerFfn + layerConv + layerNorm, paramsExact: exact });
  }

  const inputDim = int(config.input_dim, 64);
  const inputProjection = ["mlp", "cnn"].includes(family) ? inputDim * dModel + dModel : 0;
  const tokenEmbedding = !["mlp", "cnn"].includes(family) && supported ? vocabSize * dModel : 0;
  const positional = supported && !["mlp", "cnn"].includes(family) && posEncoding === "learned" ? maxSeqLen * dModel : 0;
  const embeddingTotal = tokenEmbedding + inputProjection;
  const finalNorm = supported ? dModel * normMult : 0;
  const normTotal = normLayerTotal + finalNorm;
  const numClasses = int(headSpec.num_classes, 2);
  let headTotal = 0;
  if (supported) {
    if (headType === "classifier") headTotal = dModel * numClasses + numClasses;
    else if (!(tieEmbeddings && !["mlp", "cnn"].includes(family))) headTotal = dModel * vocabSize;
  }
  const totalKnown = embeddingTotal + positional + attentionTotal + ffnTotal + convTotal + normTotal + headTotal;
  const reportedRaw = config.total_parameters ?? config.total_params ?? config.parameters?.total_params;
  const reportedParams = Number.isFinite(Number(reportedRaw)) && Number(reportedRaw) > 0 ? Number(reportedRaw) : null;
  const mismatchPct = reportedParams && !customCount ? Math.abs(totalKnown - reportedParams) / reportedParams * 100 : null;
  if (mismatchPct !== null && mismatchPct > 0.5) warnings.push(`Computed ${formatExact(totalKnown)} parameters; registry reports ${formatExact(reportedParams!)}. The diagram shows the computed breakdown.`);
  const breakdown: ParamBreakdown = { embedding: embeddingTotal, position: positional, attention: attentionTotal, ffn: ffnTotal, conv: convTotal, norm: normTotal, head: headTotal, total: totalKnown };

  const components: ArchitectureComponent[] = [];
  components.push({ id: "input", label: "Input tokens", kind: "io", category: "none", params: 0, shape: "[B, S]", description: "Token IDs enter the network. Batch B and sequence length S are the only dimensions before the embedding lookup." });
  components.push({ id: "embedding", label: family === "mlp" || family === "cnn" ? "Input projection" : "Token embedding", kind: "embed", category: "embedding", params: embeddingTotal, shape: family === "mlp" || family === "cnn" ? `[B, ${inputDim}] → [B, S, ${dModel}]` : `[B, S] → [B, S, ${dModel}]`, description: family === "mlp" || family === "cnn" ? "A learned linear projection maps each input vector into the residual width." : "Each token ID selects one learned vector. Tokens with similar uses move toward similar regions during training.", formula: family === "mlp" || family === "cnn" ? `input_dim × d_model + d_model = ${formatExact(embeddingTotal)}` : `vocab_size × d_model = ${formatExact(embeddingTotal)}` });
  if (supported && !["mlp", "cnn"].includes(family)) components.push({ id: "position", label: "Positional encoding", kind: "pos", category: "position", params: positional, shape: `[S] → [S, ${dModel}]`, description: posEncoding === "rope" ? "Rotary position encoding rotates Q and K by a position-dependent angle. It has no learned parameters." : posEncoding === "learned" ? "A learned position table adds one vector per sequence position. That table is max_seq_len × d_model parameters." : "A fixed sinusoidal signal is added to token embeddings so the model can tell positions apart.", formula: positional > 0 ? `max_seq_len × d_model = ${formatExact(positional)}` : "No learned parameters" });
  const layerParamsSum = layers.reduce((sum, layer) => sum + layer.params, 0);
  const blockDescription = family === "mlp" ? "The repeated feed-forward stack is where most of an MLP network parameters live." : family === "cnn" ? "Each block mixes neighboring positions with a 1D convolution, then normalizes the result." : "The repeated block alternates attention (global token mixing) with an MLP (per-token transformation). Residual paths keep gradients flowing.";
  components.push({ id: "blocks", label: family === "mlp" ? "MLP block" : family === "cnn" ? "CNN block" : "Transformer block", kind: family === "mlp" ? "mlp" : family === "cnn" ? "conv" : "block", category: "none", params: layerParamsSum, shape: `[B, S, ${dModel}] × ${nLayers}`, repeated: nLayers, description: blockDescription, formula: `${formatExact(layerParamsSum)} across ${nLayers} layers`, unsupported: customCount > 0 });
  if (supported) {
    components.push({ id: "final_norm", label: "Final normalization", kind: "norm", category: "norm", params: finalNorm, shape: `[B, S, ${dModel}]`, description: `A final ${normType.toUpperCase()} stabilizes the residual stream before the output head.`, formula: `${dModel} × ${normMult} = ${formatExact(finalNorm)}` });
    components.push({ id: "head", label: headType === "classifier" ? "Classification head" : "LM head", kind: "head", category: "head", params: headTotal, shape: headType === "classifier" ? `[B, S, ${dModel}] → [B, S, ${numClasses}]` : `[B, S, ${dModel}] → [B, S, ${vocabSize}]`, description: headType === "classifier" ? "A linear classifier turns the final hidden state into class logits." : tieEmbeddings && !["mlp", "cnn"].includes(family) ? "The LM head reuses the embedding matrix (weight tying), so it adds no new parameters. Each vocabulary item gets a logit." : "A linear LM head projects the residual stream into vocabulary logits.", formula: headTotal > 0 ? `d_model × ${headType === "classifier" ? numClasses : vocabSize} = ${formatExact(headTotal)}` : "Weight-tied embedding" });
    components.push({ id: "output", label: headType === "classifier" ? "Class probabilities" : "Next-token distribution", kind: "io", category: "none", params: 0, shape: headType === "classifier" ? `[B, ${numClasses}]` : `[B, S, ${vocabSize}]`, description: headType === "classifier" ? "Softmax turns class logits into probabilities." : "Softmax turns logits into a probability distribution. Causal training compares it with the next token." });
  } else {
    components.push({ id: "unsupported", label: "Unsupported architecture", kind: "unsupported", category: "none", params: 0, shape: "—", unsupported: true, description: "Academy will not guess at this family. The registry fields are shown so the missing visualizer support is explicit." });
  }

  const weightsMB = totalKnown * 2 / MB;
  const gradMB = totalKnown * 4 / MB;
  const attentionFfn = attentionTotal + ffnTotal;
  const other = Math.max(0, totalKnown - attentionFfn);
  const optimizerMB = (attentionFfn * 4 + other * 8) / MB;
  const activationMB = 1 * 2048 * 34 * dModel * nLayers / MB;
  const trainingMB = weightsMB + gradMB + optimizerMB + activationMB + 350;
  const kvCacheMB = (seqLen: number) => 2 * nLayers * nKv * dH * Math.max(1, seqLen) * 2 / MB;
  const inferenceMB = weightsMB + kvCacheMB(4096) + activationMB * 0.2 + 200;

  return {
    id: String(config.id || config.name || "architecture"), name: String(config.name || config.id || "Untitled architecture"),
    description: String(config.description || "No description was saved with this architecture."), config, family,
    familyLabel: familyLabel(family), architectureLabel: architectureLabel(config, family),
    implementationLabel: legacyStack ? "CausalLM / LocalConv" : family === "unknown" ? "Unsupported" : "GenericModularNetwork",
    supported, legacyStack, isCustom: Boolean(options?.isCustom), vocabSize, dModel, nLayers, nQ, nKv, dH, dFf,
    kernelSize, maxSeqLen, activation, normType, posEncoding, preNorm, useLocalConv, qkNorm, tieEmbeddings,
    attentionMode, groupSize, layers, components, breakdown, knownParams: totalKnown,
    reportedParams, mismatchPct, paramsExact: customCount === 0 && supported, warnings, unsupported,
    memory: { weightsMB, trainingMB, inferenceMB, kvCacheMB },
  };
}

export function playgroundBaseConfig(arch: NormalizedArchitecture): AcademyConfig {
  return { ...arch.config, id: arch.id, name: arch.name, architecture_family: arch.family, d_model: arch.dModel, n_layers: arch.nLayers, n_q: arch.nQ, n_kv: arch.nKv, d_h: arch.dH, d_ff: arch.dFf, conv_kernel_size: arch.kernelSize, max_seq_len: arch.maxSeqLen, activation: arch.activation, norm_type: arch.normType, pos_encoding: arch.posEncoding, pre_norm: arch.preNorm, use_local_conv: arch.useLocalConv, qk_norm: arch.qkNorm, tie_word_embeddings: arch.tieEmbeddings };
}

export interface PlaygroundIssue { level: "error" | "warning"; message: string; }
export function validatePlaygroundConfig(raw: AcademyConfig): PlaygroundIssue[] {
  const issues: PlaygroundIssue[] = [];
  const family = normalizeFamily(raw.architecture_family);
  const dModel = int(raw.d_model, 512), nLayers = int(raw.n_layers, 8), nQ = int(raw.n_q, 8);
  const nKv = int(raw.n_kv, 2), dH = int(raw.d_h, Math.max(1, Math.floor(dModel / nQ))), dFf = int(raw.d_ff, 1280);
  if (dModel < 16 || dModel > 16384) issues.push({ level: "error", message: "Hidden size must be between 16 and 16,384." });
  if (nLayers < 1 || nLayers > 128) issues.push({ level: "error", message: "Layer count must be between 1 and 128." });
  if (dFf < 16) issues.push({ level: "error", message: "Intermediate size must be at least 16." });
  if (!["mlp", "cnn", "unknown"].includes(family)) {
    if (nQ < 1 || nQ > 128) issues.push({ level: "error", message: "Query heads must be between 1 and 128." });
    if (nKv > nQ) issues.push({ level: "error", message: `KV heads (${nKv}) cannot exceed query heads (${nQ}).` });
    if (nQ % nKv !== 0) issues.push({ level: "error", message: `Query heads (${nQ}) must be divisible by KV heads (${nKv}) for GQA.` });
    if (dModel % nQ !== 0) issues.push({ level: "error", message: `Hidden size (${dModel}) must be divisible by query heads (${nQ}).` });
    if (nQ * dH !== dModel) issues.push({ level: "error", message: `Head dimension × query heads must equal hidden size (${nQ} × ${dH} ≠ ${dModel}).` });
    if (nKv === 1) issues.push({ level: "warning", message: "MQA is active: every query head shares one K/V head. This saves cache memory but limits per-head key/value specialization." });
    else if (nKv === nQ) issues.push({ level: "warning", message: "MHA is active: every query head has independent K/V parameters." });
    else issues.push({ level: "warning", message: `GQA is active: ${nQ / nKv} query heads share each of ${nKv} KV heads.` });
  }
  if (family === "unknown") issues.push({ level: "error", message: "The selected family is not supported by the playground." });
  return issues;
}

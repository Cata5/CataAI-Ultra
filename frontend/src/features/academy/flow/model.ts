/**
 * Turns a normalized NeuralFoundry architecture into the node set the flow
 * visualization draws.
 *
 * The reference (Transformer Explainer) hard-codes GPT-2: 12 layers, 12 heads,
 * one GELU MLP, learned positional embeddings, and one KV head per query head.
 * This module derives every one of those from the real registry config, so the
 * diagram represents GQA/MQA sharing, SwiGLU/GeGLU gating, RoPE vs learned
 * positions and the true layer count — never a GPT-2 shape by default.
 */

import { headGroupMap, type NormalizedArchitecture } from "../architecture";
import type { ConnectorSpec } from "./paths";

/** The stages the flow visits, in forward-pass order. */
export type FlowStage =
  | "tokens"
  | "embedding"
  | "position"
  | "qkv"
  | "attention"
  | "attention_out"
  | "mlp"
  | "blocks"
  | "logits"
  | "probabilities";

export type ActivationKind = "gelu" | "swiglu" | "geglu" | "relu" | "linear" | "none";

export interface MlpShape {
  kind: ActivationKind;
  /** True when the activation itself gates (SwiGLU/GeGLU/ReGLU have a gate matrix). */
  gated: boolean;
  /** Number of linear matrices between the residual stream and back. */
  linearMatrices: 1 | 2 | 3;
  /** Human label, e.g. "SwiGLU (gate · up) → down". */
  label: string;
  /** Intermediate width, when known. */
  dFf: number;
}

export interface FlowNode {
  id: FlowStage;
  label: string;
  /** Column index in the horizontal flow (0..5). */
  column: number;
  /** Free-form sub-caption derived from the real config. */
  caption: string;
  /** Optional inline detail lines (head sharing, activation, pos encoding). */
  detail: string[];
}

export interface FlowModel {
  /** True when attention should be drawn at all. */
  hasAttention: boolean;
  /** True when the architecture is a transformer family we can honestly draw. */
  visualizable: boolean;
  nQ: number;
  nKv: number;
  dModel: number;
  dH: number;
  nLayers: number;
  /** For each query head, the KV head it reads. Length nQ. */
  kvHeadForQueryHead: number[];
  /** For each KV head, the query heads that share it. Length nKv. */
  queryHeadsPerKvHead: number[][];
  attentionMode: "mha" | "gqa" | "mqa" | "none";
  mlp: MlpShape;
  posEncoding: { kind: string; learned: boolean; label: string };
  norm: string;
  nodes: FlowNode[];
  /** Connectors in forward-pass order; the animation walks this list. */
  connectors: ConnectorSpec[];
  /** Why the diagram is partial, if it is. */
  limitations: string[];
}

function inferMlp(arch: NormalizedArchitecture): MlpShape {
  const activation = String(arch.activation || "").toLowerCase();
  const dFf = arch.dFf;
  if (activation.includes("swiglu")) {
    return { kind: "swiglu", gated: true, linearMatrices: 3, label: `SwiGLU gate · up → down (d_ff ${dFf})`, dFf };
  }
  if (activation.includes("geglu")) {
    return { kind: "geglu", gated: true, linearMatrices: 3, label: `GeGLU gate · up → down (d_ff ${dFf})`, dFf };
  }
  if (activation.includes("reglu")) {
    return { kind: "relu", gated: true, linearMatrices: 3, label: `ReGLU gate · up → down (d_ff ${dFf})`, dFf };
  }
  if (activation.includes("gelu")) {
    return { kind: "gelu", gated: false, linearMatrices: 2, label: `GELU up → down (d_ff ${dFf})`, dFf };
  }
  if (activation === "linear" || activation === "none") {
    return { kind: "linear", gated: false, linearMatrices: 2, label: `Linear up → down (d_ff ${dFf})`, dFf };
  }
  return { kind: "gelu", gated: false, linearMatrices: 2, label: `MLP up → down (d_ff ${dFf})`, dFf };
}

function describePos(posEncoding: string, architecture: "learned" | "rope" | "sinusoidal" | "alibi" | string) {
  if (architecture === "learned") return { kind: architecture, learned: true, label: "Learned position table (no rotation)" };
  if (architecture === "rope") return { kind: architecture, learned: false, label: "RoPE — rotation applied to Q and K" };
  if (architecture === "sinusoidal") return { kind: architecture, learned: false, label: "Sinusoidal (fixed), added to embeddings" };
  if (architecture === "alibi") return { kind: architecture, learned: false, label: "ALiBi — distance bias added to scores" };
  return { kind: posEncoding || "none", learned: false, label: posEncoding ? posEncodingLabel(posEncoding) : "No positional signal" };
}

function posEncodingLabel(value: string): string {
  const v = value.toLowerCase();
  if (v.includes("rope")) return "RoPE — rotation applied to Q and K";
  if (v.includes("learned")) return "Learned position table";
  if (v.includes("sinus")) return "Sinusoidal positional encoding";
  if (v.includes("alibi")) return "ALiBi distance bias";
  return value;
}

/** Build the topology from a normalized architecture. Pure, deterministic. */
export function flowFromArchitecture(arch: NormalizedArchitecture): FlowModel {
  const hasAttention = arch.attentionMode !== "none";
  const visualizable = arch.supported && !["unknown", "mlp", "cnn"].includes(arch.family);
  const nQ = Math.max(1, arch.nQ);
  const nKv = Math.max(1, Math.min(arch.nKv, nQ));
  const groups = headGroupMap(nQ, nKv);
  const queryHeadsPerKvHead: number[][] = Array.from({ length: nKv }, () => []);
  groups.forEach((kv, head) => queryHeadsPerKvHead[kv]?.push(head));

  const mlp = inferMlp(arch);
  const pos = describePos(arch.posEncoding, arch.posEncoding);
  const limitations: string[] = [];

  if (!visualizable) {
    limitations.push(
      arch.family === "mlp" || arch.family === "cnn"
        ? "This architecture has no attention block. Academy draws its feed-forward path only."
        : "Academy does not have a visualizer for this architecture family, so the diagram is withheld.",
    );
  }
  if (arch.unsupported.some((item) => item.toLowerCase().includes("custom"))) {
    limitations.push("One or more layers use custom modules whose internals are not interpreted; their inner operations are not drawn.");
  }
  if (nKv < nQ) {
    limitations.push(
      `GQA/MQA: each of the ${nKv} KV heads is shared by ${Math.round(nQ / nKv)} query heads. The head stack shows the sharing, not ${nQ} independent K/V copies.`,
    );
  }

  const nodes: FlowNode[] = [
    { id: "tokens", label: "Tokens", column: 0, caption: "text → ids", detail: [] },
    {
      id: "embedding",
      label: "Embedding",
      column: 0,
      caption: `vocab ${arch.vocabSize} × ${arch.dModel}`,
      detail: [`Each token id selects one ${arch.dModel}-dim vector.`],
    },
    {
      id: "position",
      label: "Position",
      column: 0,
      caption: pos.learned ? `learned · ${arch.maxSeqLen}×${arch.dModel}` : "no learned params",
      detail: [pos.label],
    },
  ];

  if (hasAttention) {
    nodes.push(
      { id: "qkv", label: "Q · K · V", column: 1, caption: `${nQ} Q heads · ${nKv} KV heads`, detail: [`Projection from d_model ${arch.dModel} into ${nQ}×${arch.dH} per head.`] },
      {
        id: "attention",
        label: "Attention",
        column: 2,
        caption: `${arch.attentionMode.toUpperCase()} · masked softmax`,
        detail: [`scale 1/√${arch.dH}`, `KV head per query head: ${groups.slice(0, 8).join(", ")}${groups.length > 8 ? "…" : ""}`],
      },
      { id: "attention_out", label: "Attn out", column: 2, caption: `concat ${nQ}×${arch.dH} → ${arch.dModel}`, detail: ["Head outputs are concatenated and projected."] },
    );
  }
  nodes.push({
    id: "mlp",
    label: "MLP",
    column: 3,
    caption: mlp.label,
    detail: [mlp.gated ? "The activation gates one projection against another." : "One projection, activation, second projection."],
  });
  nodes.push({
    id: "blocks",
    label: "× blocks",
    column: 4,
    caption: `${arch.nLayers} layers · ${arch.normType.toUpperCase()}`,
    detail: [arch.legacyStack ? "Legacy CausalLM route (LocalConv + SwiGLU + RoPE)." : "Pre-norm residual blocks.", `norm: ${arch.normType.toUpperCase()}`],
  });
  nodes.push({ id: "logits", label: "Logits", column: 5, caption: `d_model ${arch.dModel} → vocab ${arch.vocabSize}`, detail: [arch.tieEmbeddings ? "Weight-tied to the embedding matrix." : "Separate output projection."] });
  nodes.push({ id: "probabilities", label: "Probabilities", column: 5, caption: "softmax → top-k / top-p", detail: [] });

  // Connectors follow the forward pass. They are drawn between anchor classes;
  // the renderer numbers each token row so one ribbon exists per token.
  const connectors: ConnectorSpec[] = [
    { id: "tokens-embedding", gradient: "gray-blue", from: '[data-flow-cell="tokens"]', to: '[data-flow-cell="embedding"]', group: "embedding", opacity: 0.5 },
    { id: "embedding-position", gradient: "gray-blue", from: '[data-flow-cell="embedding"]', to: '[data-flow-cell="position"]', group: "embedding", opacity: 0.35 },
    { id: "position-qkv", gradient: "transparent-blue", from: '[data-flow-cell="position"]', to: '[data-flow-cell="qkv"]', group: "qkv", opacity: 0.3 },
  ];
  if (hasAttention) {
    connectors.push(
      { id: "query", gradient: "blue-blue", from: '[data-flow-cell="query"]', to: '[data-flow-cell="attention"]', group: "qkv", opacity: 0.45 },
      { id: "key", gradient: "red-red", from: '[data-flow-cell="key"]', to: '[data-flow-cell="attention"]', group: "qkv", opacity: 0.45 },
      { id: "value", gradient: "green-green", from: '[data-flow-cell="value"]', to: '[data-flow-cell="attention"]', group: "qkv", opacity: 0.45 },
      { id: "attention-out", gradient: "transparent-purple", from: '[data-flow-cell="attention"]', to: '[data-flow-cell="mlp"]', group: "attention", opacity: 0.5 },
    );
  }
  connectors.push(
    { id: "mlp-down", gradient: "indigo-blue", from: '[data-flow-cell="mlp"]', to: '[data-flow-cell="logits"]', group: "mlp", opacity: 0.35 },
  );

  return {
    hasAttention,
    visualizable,
    nQ,
    nKv,
    dModel: arch.dModel,
    dH: arch.dH,
    nLayers: arch.nLayers,
    kvHeadForQueryHead: groups,
    queryHeadsPerKvHead,
    attentionMode: arch.attentionMode,
    mlp,
    posEncoding: pos,
    norm: arch.normType,
    nodes,
    connectors,
    limitations,
  };
}

/** Which flow stages can be expanded into a detailed view. */
export const EXPANDABLE_STAGES: FlowStage[] = ["embedding", "qkv", "attention", "mlp", "probabilities"];

/** One GVariant-style helper: the label the textbook shows for a stage. */
export function stageTitle(stage: FlowStage): string {
  switch (stage) {
    case "tokens": return "Tokenization";
    case "embedding": return "Token embedding";
    case "position": return "Positional information";
    case "qkv": return "Query, Key, Value";
    case "attention": return "Multi-head attention";
    case "attention_out": return "Attention output";
    case "mlp": return "Feed-forward network";
    case "blocks": return "Transformer blocks";
    case "logits": return "Final projection";
    case "probabilities": return "Next-token probabilities";
  }
}

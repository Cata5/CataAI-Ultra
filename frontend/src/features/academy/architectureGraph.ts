import {
  formatParamCount,
  type ArchitectureComponent,
  type ComponentKind,
  type LayerBlueprint,
  type NormalizedArchitecture,
} from "./architecture";

export interface GraphNode {
  id: string;
  label: string;
  subLabel: string;
  kind: ComponentKind;
  params: number;
  paramsExact: boolean;
  shape: string;
  description: string;
  formula?: string;
  parts?: { label: string; params: number; formula?: string }[];
  x: number;
  y: number;
  width: number;
  height: number;
  groupId?: string;
  layerIndex?: number;
}

export interface GraphEdge { id: string; from: string; to: string; }
export interface GraphGroup { id: string; title: string; detail: string; y: number; height: number; params: number; paramsExact: boolean; }
export interface ArchitectureGraph { width: number; height: number; nodes: GraphNode[]; edges: GraphEdge[]; groups: GraphGroup[]; }

const WIDTH = 660;
const CENTER = WIDTH / 2;
const MAIN_WIDTH = 360;
const CHILD_WIDTH = 320;
const MAIN_HEIGHT = 56;
const CHILD_HEIGHT = 50;
const GAP = 26;

function modeLabel(arch: NormalizedArchitecture): string {
  if (arch.attentionMode === "none") return "no attention";
  return `${arch.attentionMode.toUpperCase()} ${arch.nQ}:${arch.nKv}`;
}

function normMultiplier(arch: NormalizedArchitecture): number {
  return ["layernorm", "batchnorm", "groupnorm"].includes(arch.normType) ? 2 : 1;
}

function child(
  arch: NormalizedArchitecture,
  layer: LayerBlueprint,
  id: string,
  label: string,
  kind: ComponentKind,
  params: number,
  shape: string,
  description: string,
  formula?: string,
  parts?: { label: string; params: number; formula?: string }[],
): Omit<GraphNode, "x" | "y" | "width" | "height" | "groupId" | "layerIndex"> {
  return { id, label, subLabel: `${formatParamCount(params)} params · ${shape}`, kind, params, paramsExact: layer.paramsExact, shape, description, formula, parts };
}

function layerNodes(arch: NormalizedArchitecture, layer: LayerBlueprint): Omit<GraphNode, "x" | "y" | "width" | "height" | "groupId" | "layerIndex">[] {
  const n = layer.index;
  const d = layer.dModel;
  const dH = layer.dH;
  const nQ = layer.nQ;
  const nKv = layer.nKv;
  const dFf = layer.dFf;
  const norm = d * normMultiplier(arch);
  const id = (part: string) => `layer-${n}-${part}`;

  if (layer.customModule) {
    return [child(arch, layer, id("custom"), `Custom module: ${layer.customModule}`, "custom", 0, `[B, S, ${d}]`,
      "This layer is a registered custom module. Academy does not know its internal tensors or parameter count, so it does not draw a guessed block.", "Unavailable")];
  }

  if (arch.family === "mlp") {
    return [
      child(arch, layer, id("norm"), "Normalization", "norm", norm, `[B, S, ${d}]`, `${arch.normType.toUpperCase()} keeps activation scale stable across depth.`, `${d} × ${normMultiplier(arch)}`),
      child(arch, layer, id("up"), "Up projection + activation", "mlp", d * dFf + dFf, `[B, S, ${dFf}]`, `Expands each vector to ${dFf} features and applies ${layer.activation.toUpperCase()}.`, `d_model × d_ff + d_ff`),
      child(arch, layer, id("down"), "Down projection + residual", "mlp", dFf * d + d, `[B, S, ${d}]`, `Projects back to ${d} features and adds the block input through the residual path.`, `d_ff × d_model + d_model`),
    ];
  }

  if (arch.family === "cnn") {
    return [
      child(arch, layer, id("conv"), "Causal Conv1d", "conv", d * d * layer.kernelSize + d, `[B, S, ${d}]`, `A ${layer.kernelSize}-tap causal convolution mixes each position with its past. Padding is applied only on the left.`, `d_model² × kernel + d_model`),
      child(arch, layer, id("act"), `${layer.activation.toUpperCase()} activation`, "io", 0, `[B, S, ${d}]`, "The non-linearity lets stacked convolutions model non-linear local patterns."),
      child(arch, layer, id("norm"), "Normalization + residual", "norm", norm, `[B, S, ${d}]`, `${arch.normType.toUpperCase()} normalizes the convolution output before the residual add.`, `${d} × ${normMultiplier(arch)}`),
    ];
  }

  const convAttention = layer.useLocalConv
    ? child(arch, layer, id("conv-attn"), arch.legacyStack ? "LocalConv (attention + QKV)" : "LocalConv (attention input)", "conv",
      arch.legacyStack ? (2 * d + 2 * nKv * dH) * layer.kernelSize : d * layer.kernelSize, `[B, S, ${d}]`,
      arch.legacyStack ? "Two depthwise causal convolutions: one before attention and one on the concatenated Q, K and V signal." : "A depthwise causal convolution mixes nearby tokens before the attention projection. It is residual, not a replacement for attention.",
      arch.legacyStack ? `(2 × d_model + 2 × n_kv × d_head) × kernel` : `d_model × kernel`)
    : null;
  const q = d * (nQ * dH);
  const k = d * (nKv * dH);
  const v = d * (nKv * dH);
  const qkBias = layer.bias ? nQ * dH + 2 * nKv * dH : 0;
  const outBias = layer.bias ? d : 0;
  const qkNorm = layer.qkNorm || arch.legacyStack ? 2 * dH : 0;
  const qkv = child(arch, layer, id("qkv"), layer.qkNorm || arch.legacyStack ? "QKV projections + QK-norm" : "QKV projections", "attn", q + k + v + qkNorm + qkBias,
    `Q [B, ${nQ}, S, ${dH}] · K/V [B, ${nKv}, S, ${dH}]`,
    `Three learned projections produce queries, keys and values. ${nQ} query heads share ${nKv} KV head${nKv === 1 ? "" : "s"}.`,
    `Q ${formatParamCount(q)} + K ${formatParamCount(k)} + V ${formatParamCount(v)}${qkNorm ? ` + QK-norm ${formatParamCount(qkNorm)}` : ""}`,
    [
      { label: "Q projection", params: q, formula: "d_model × (n_q × d_head)" },
      { label: "K projection", params: k, formula: "d_model × (n_kv × d_head)" },
      { label: "V projection", params: v, formula: "d_model × (n_kv × d_head)" },
      ...(qkNorm ? [{ label: "QK RMSNorm", params: qkNorm, formula: "2 × d_head" }] : []),
    ]);
  const out = child(arch, layer, id("out"), "Output projection + residual", "attn", nQ * dH * d + outBias, `[B, S, ${d}]`, "Concatenates the attention heads, projects them back to the residual width, and adds the block input.", `(n_q × d_head) × d_model`);
  const norm1 = child(arch, layer, id("norm1"), "Normalization", "norm", norm, `[B, S, ${d}]`, `${arch.normType.toUpperCase()} is applied ${layer.preNorm ? "before" : "after"} attention.`, `${d} × ${normMultiplier(arch)}`);
  const convMlp = layer.useLocalConv && arch.legacyStack ? child(arch, layer, id("conv-ffn"), "LocalConv (FFN + gate)", "conv", (d + 2 * dFf) * layer.kernelSize, `[B, S, ${d}]`, "Two more depthwise causal convolutions in CausalLM: one before the FFN and one on the gate/up branch.", `(d_model + 2 × d_ff) × kernel`) : null;
  const mlpBias = layer.bias ? (["swiglu", "geglu"].includes(arch.activation) ? 2 * dFf + d : dFf + d) : 0;
  const mlp = child(arch, layer, id("mlp"), arch.activation === "swiglu" || arch.activation === "geglu" ? "Gated MLP + residual" : "MLP + residual", "mlp", d * dFf * (["swiglu", "geglu"].includes(arch.activation) ? 3 : 2) + mlpBias, `[B, S, ${d}]`,
    arch.activation === "swiglu" || arch.activation === "geglu" ? `Two parallel ${dFf}-wide projections are multiplied (gate × up), then projected down and added to the residual.` : `Expands to ${dFf}, applies ${arch.activation.toUpperCase()}, projects down, and adds the residual.`,
    arch.activation === "swiglu" || arch.activation === "geglu" ? "3 × d_model × d_ff" : "2 × d_model × d_ff");
  const norm2 = child(arch, layer, id("norm2"), "Normalization", "norm", norm, `[B, S, ${d}]`, `${arch.normType.toUpperCase()} is applied ${layer.preNorm ? "before" : "after"} the MLP.`, `${d} × ${normMultiplier(arch)}`);
  const score = child(arch, layer, id("scores"), "Scaled dot-product attention", "attn", 0, `[B, ${nQ}, S, S]`, layer.preNorm ? "softmax(QKᵀ / √d_head + mask) · V" : "Attention mixes values using query-key similarity. The result goes through the output projection.", "No learned parameters");

  if (layer.preNorm) {
    return [
      norm1,
      ...(convAttention ? [convAttention] : []),
      qkv, score, out,
      norm2,
      ...(convMlp ? [convMlp] : []),
      mlp,
    ];
  }
  return [
    ...(convAttention ? [convAttention] : []),
    qkv, score, out, norm1,
    ...(convMlp ? [convMlp] : []),
    mlp, norm2,
  ];
}

export function buildArchitectureGraph(
  arch: NormalizedArchitecture,
  options: { expanded: boolean; activeLayer: number },
): ArchitectureGraph {
  const nodes: GraphNode[] = [];
  const edges: GraphEdge[] = [];
  const groups: GraphGroup[] = [];
  const activeLayer = Math.max(0, Math.min(options.activeLayer, arch.nLayers - 1));
  let y = 24;

  const addNode = (node: Omit<GraphNode, "x" | "y" | "width" | "height">, width = MAIN_WIDTH, height = MAIN_HEIGHT) => {
    const placed: GraphNode = { ...node, x: CENTER - width / 2, y, width, height };
    nodes.push(placed);
    y += height + GAP;
    return placed;
  };
  const addEdge = (from: string, to: string) => edges.push({ id: `${from}->${to}`, from, to });

  const input = addNode({ id: "input", label: "Token IDs", subLabel: `[B, S] · ${arch.maxSeqLen.toLocaleString("en-US")} max`, kind: "io", params: 0, paramsExact: true, shape: "[B, S]", description: "The dataset supplies integer token IDs. No weights are needed yet." }, MAIN_WIDTH, 48);
  let previous = input;
  const compNode = (component: ArchitectureComponent, h = MAIN_HEIGHT): GraphNode => addNode({
    id: component.id, label: component.label, subLabel: `${formatParamCount(component.params)} params · ${component.shape}`,
    kind: component.kind, params: component.params, paramsExact: arch.paramsExact, shape: component.shape,
    description: component.description, formula: component.formula, parts: component.parts,
  }, MAIN_WIDTH, h);
  const embedding = compNode(arch.components.find((c) => c.id === "embedding")!);
  addEdge(previous.id, embedding.id);
  previous = embedding;
  const position = arch.components.find((c) => c.id === "position");
  if (position) {
    const pos = compNode(position, 48);
    addEdge(previous.id, pos.id);
    previous = pos;
  }

  if (!arch.supported) {
    const unsupported = addNode({ id: "unsupported", label: "Unsupported architecture", subLabel: "No guessed diagram", kind: "unsupported", params: 0, paramsExact: false, shape: "—", description: "Academy refuses to invent a graph for a family it cannot read. The registry config is still available in the inspector." }, MAIN_WIDTH, 64);
    addEdge(previous.id, unsupported.id);
    previous = unsupported;
  } else if (options.expanded) {
    const layer = arch.layers[activeLayer];
    const children = layerNodes(arch, layer);
    const groupTop = y;
    const childStart = groupTop + 52;
    const groupHeight = 52 + children.length * (CHILD_HEIGHT + 9) + 10;
    groups.push({
      id: "active-layer", title: arch.family === "mlp" ? "MLP block" : arch.family === "cnn" ? "CNN block" : "Transformer block",
      detail: `Layer ${activeLayer + 1} of ${arch.nLayers} · ${layer.preNorm ? "pre-norm" : "post-norm"} · ${modeLabel(arch)} · ${layer.activation.toUpperCase()}`,
      y: groupTop, height: groupHeight, params: layer.params, paramsExact: layer.paramsExact,
    });
    let childPrevious: GraphNode | null = null;
    children.forEach((childNode, index) => {
      const placed: GraphNode = {
        ...childNode,
        x: CENTER - CHILD_WIDTH / 2,
        y: childStart + index * (CHILD_HEIGHT + 9),
        width: CHILD_WIDTH,
        height: CHILD_HEIGHT,
        groupId: "active-layer",
        layerIndex: activeLayer,
      };
      nodes.push(placed);
      if (childPrevious) addEdge(childPrevious.id, placed.id);
      else addEdge(previous.id, placed.id);
      childPrevious = placed;
    });
    y = groupTop + groupHeight + GAP;
    previous = childPrevious || previous;
  } else {
    const blocks = arch.components.find((c) => c.id === "blocks")!;
    const blockNode = addNode({
      id: "blocks", label: blocks.label,
      subLabel: `× ${arch.nLayers} · ${modeLabel(arch)} · ${arch.activation.toUpperCase()} · ${formatParamCount(blocks.params)} params`,
      kind: blocks.kind, params: blocks.params, paramsExact: arch.paramsExact, shape: blocks.shape,
      description: blocks.description, formula: blocks.formula,
    }, MAIN_WIDTH, 68);
    addEdge(previous.id, blockNode.id);
    previous = blockNode;
  }

  if (arch.supported) {
    const finalNorm = compNode(arch.components.find((c) => c.id === "final_norm")!, 48);
    addEdge(previous.id, finalNorm.id);
    previous = finalNorm;
    const head = compNode(arch.components.find((c) => c.id === "head")!);
    addEdge(previous.id, head.id);
    previous = head;
    const output = compNode(arch.components.find((c) => c.id === "output")!, 48);
    addEdge(previous.id, output.id);
  } else {
    const output = addNode({ id: "output", label: "Configuration only", subLabel: "Create a supported architecture to visualize", kind: "io", params: 0, paramsExact: false, shape: "—", description: "The config remains readable in the inspector, but there is no dataflow to draw." }, MAIN_WIDTH, 48);
    addEdge(previous.id, output.id);
  }

  return { width: WIDTH, height: Math.max(300, y + 8), nodes, edges, groups };
}

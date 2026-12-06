"use client";

import React, { useState, useCallback, useEffect, useMemo, useRef } from "react";
import {
  ReactFlow,
  ReactFlowProvider,
  MiniMap,
  Controls,
  Background,
  useNodesState,
  useEdgesState,
  addEdge,
  Connection,
  Edge,
  Node,
  BackgroundVariant,
  type ReactFlowInstance,
} from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import { ArchitectureNode } from "./components/ArchitectureNode";
import { ComponentPalette, PaletteItem } from "./components/ComponentPalette";
import { ConfigInspector } from "./components/ConfigInspector";
import {
  blockLayersPayload,
  blockOptionsFromLayersConfig,
  stagesFromLayersConfig,
  stagesOf,
} from "./composition";
import { readStudioMode, writeStudioMode, type StudioMode } from "./mode";
import { LayerInfoModal } from "./components/LayerInfoModal";
import { ConfirmDialog } from "@/components/ui/ConfirmDialog";
import { api } from "@/services/api";
import type { NetworkComponentCatalog } from "@/types/api";
import { useHardwareTelemetry } from "@/hooks/useHardwareTelemetry";
import { formatParamCount, cn } from "@/lib/utils";
import {
  HardDrive,
  CheckCircle2,
  AlertTriangle,
  Play,
  Plus,
  Trash2,
  Copy,
  Layers,
  Save,
  ChevronDown,
  Lightbulb,
  ArrowDown,
  Sparkles,
  X,
  Check,
} from "lucide-react";

// Canonical 5-stage autoregressive LLM blueprint flow
const LLM_BLUEPRINT_STAGES = [
  {
    step: 1,
    id: "step-embed",
    name: "Token & Position Embedding",
    layerType: "Embedding",
    category: "embedding" as const,
    shape: (d: number, _v: number) => `[B, S] → [B, S, ${d}]`,
    role: "Input Discrete-to-Dense Mapping",
    description: "Transforms discrete vocabulary token IDs into dense semantic vector representations of dimension d_model.",
  },
  {
    step: 2,
    id: "step-norm",
    name: "Input RMSNorm",
    layerType: "RMSNorm",
    category: "norm" as const,
    shape: (d: number) => `[B, S, ${d}] → [B, S, ${d}]`,
    role: "Root Mean Square Variance Stabilizer",
    description: "Pre-normalizes hidden representations before attention blocks to eliminate internal covariate shift.",
  },
  {
    step: 3,
    id: "step-attn",
    name: "Causal Attention (GQA / MHA)",
    layerType: "GQAAttention",
    category: "attention" as const,
    shape: (d: number) => `[B, S, ${d}] → [B, S, ${d}]`,
    role: "Contextual Token Interaction",
    description: "Attends to preceding context using causal masking, rotary positional embeddings (RoPE), and grouped KV cache.",
  },
  {
    step: 4,
    id: "step-ffn",
    name: "SwiGLU Feed-Forward Network",
    layerType: "SwiGLU",
    category: "feedforward" as const,
    shape: (d: number) => `[B, S, ${d}] → [B, S, ${d}]`,
    role: "Non-Linear Feature Expansion",
    description: "Expands token vectors to intermediate dimension (d_ff ≈ 2.5x d_model) with SiLU activation gating.",
  },
  {
    step: 5,
    id: "step-head",
    name: "Language Model Head (Linear)",
    layerType: "Linear",
    category: "embedding" as const,
    shape: (d: number, v: number) => `[B, S, ${d}] → [B, S, ${v}]`,
    role: "Vocabulary Logits Projection",
    description: "Projects final hidden states back to vocabulary logits for next-token probability distribution sampling.",
  },
];

// Canonical layer type to category mapping
const LAYER_TYPE_CATEGORY_MAP: Record<string, "embedding" | "attention" | "feedforward" | "norm" | "convolution" | "structural"> = {
  Embedding: "embedding",
  PositionalEncoding: "embedding",
  Linear: "embedding",
  MultiheadAttention: "attention",
  MultiHeadAttention: "attention",
  GQAAttention: "attention",
  MQAAttention: "attention",
  CausalSelfAttention: "attention",
  CrossAttention: "attention",
  SwiGLU: "feedforward",
  MLP: "feedforward",
  GELU: "feedforward",
  RMSNorm: "norm",
  LayerNorm: "norm",
  BatchNorm1d: "norm",
  Conv1D: "convolution",
  Conv1d: "convolution",
  Conv2D: "convolution",
  ResidualBlock: "structural",
  Dropout: "structural",
};

// Initial default nodes representing General Causal LM 48.5M architectural pipeline
const INITIAL_NODES: Node[] = [
  {
    id: "node-embed",
    type: "archNode",
    position: { x: 250, y: 30 },
    data: {
      label: "Token & Position Embed",
      category: "embedding",
      layerType: "Embedding",
      config: { vocab_size: 12288, d_model: 512 },
      inputShape: "[B, S]",
      outputShape: "[B, S, 512]",
      params: 6291456,
      isValid: true,
    },
  },
  {
    id: "node-norm1",
    type: "archNode",
    position: { x: 250, y: 150 },
    data: {
      label: "Input RMSNorm",
      category: "norm",
      layerType: "RMSNorm",
      config: { d_model: 512, eps: 1e-6 },
      inputShape: "[B, S, 512]",
      outputShape: "[B, S, 512]",
      params: 512,
      isValid: true,
    },
  },
  {
    id: "node-attn",
    type: "archNode",
    position: { x: 250, y: 270 },
    data: {
      label: "General Causal LM GQA Blocks (16x)",
      category: "attention",
      layerType: "GQAAttention",
      config: { d_model: 512, n_q: 8, n_kv: 2 },
      inputShape: "[B, S, 512]",
      outputShape: "[B, S, 512]",
      params: 8388608,
      isValid: true,
    },
  },
  {
    id: "node-ffn",
    type: "archNode",
    position: { x: 250, y: 390 },
    data: {
      label: "SwiGLU FFN Blocks (16x)",
      category: "feedforward",
      layerType: "SwiGLU",
      config: { d_model: 512, d_ff: 1280 },
      inputShape: "[B, S, 512]",
      outputShape: "[B, S, 512]",
      params: 31457280,
      isValid: true,
    },
  },
  {
    id: "node-head",
    type: "archNode",
    position: { x: 250, y: 510 },
    data: {
      label: "LM Head (Tied)",
      category: "embedding",
      layerType: "Linear",
      config: { in_features: 512, out_features: 12288, bias: false },
      inputShape: "[B, S, 512]",
      outputShape: "[B, S, 12288]",
      params: 0,
      isValid: true,
    },
  },
];

const INITIAL_EDGES: Edge[] = [
  { id: "e1-2", source: "node-embed", target: "node-norm1", animated: true },
  { id: "e2-3", source: "node-norm1", target: "node-attn", animated: true },
  { id: "e3-4", source: "node-attn", target: "node-ffn", animated: true },
  { id: "e4-5", source: "node-ffn", target: "node-head", animated: true },
];

const PRESET_GRAPHS: Record<string, { config: any; nodes: Node[]; edges: Edge[] }> = {
  general_causal_48m: {
    config: {
      id: "general_causal_48m",
      name: "General Causal LM 48.5M Baseline",
      task_type: "causal_lm",
      architecture_type: "hybrid_cnn_transformer",
      vocab_size: 12288,
      d_model: 512,
      n_layers: 16,
      n_q: 8,
      n_kv: 2,
      d_ff: 1280,
      kernel_size: 4,
      tied_embeddings: true,
    },
    nodes: INITIAL_NODES,
    edges: INITIAL_EDGES,
  },
  mini_gpt_15m: {
    config: {
      id: "mini_gpt_15m",
      name: "Llama / GPT Causal Transformer 15M",
      task_type: "causal_lm",
      architecture_type: "decoder_only",
      vocab_size: 12288,
      d_model: 384,
      n_layers: 8,
      n_q: 6,
      n_kv: 6,
      d_ff: 1152,
      kernel_size: 3,
      tied_embeddings: true,
    },
    nodes: [
      {
        id: "node-embed",
        type: "archNode",
        position: { x: 250, y: 30 },
        data: {
          label: "Token & Position Embed",
          category: "embedding",
          layerType: "Embedding",
          config: { vocab_size: 12288, d_model: 384 },
          inputShape: "[B, S]",
          outputShape: "[B, S, 384]",
          params: 4718592,
          isValid: true,
        },
      },
      {
        id: "node-norm1",
        type: "archNode",
        position: { x: 250, y: 150 },
        data: {
          label: "Input RMSNorm",
          category: "norm",
          layerType: "RMSNorm",
          config: { d_model: 384, eps: 1e-6 },
          inputShape: "[B, S, 384]",
          outputShape: "[B, S, 384]",
          params: 384,
          isValid: true,
        },
      },
      {
        id: "node-attn",
        type: "archNode",
        position: { x: 250, y: 270 },
        data: {
          label: "Causal MHA Blocks (8x)",
          category: "attention",
          layerType: "MultiheadAttention",
          config: { d_model: 384, n_heads: 6 },
          inputShape: "[B, S, 384]",
          outputShape: "[B, S, 384]",
          params: 4718592,
          isValid: true,
        },
      },
      {
        id: "node-ffn",
        type: "archNode",
        position: { x: 250, y: 390 },
        data: {
          label: "SwiGLU FFN Blocks (8x)",
          category: "feedforward",
          layerType: "SwiGLU",
          config: { d_model: 384, d_ff: 1152 },
          inputShape: "[B, S, 384]",
          outputShape: "[B, S, 384]",
          params: 5308416,
          isValid: true,
        },
      },
      {
        id: "node-head",
        type: "archNode",
        position: { x: 250, y: 510 },
        data: {
          label: "LM Head (Tied)",
          category: "embedding",
          layerType: "Linear",
          config: { in_features: 384, out_features: 12288, bias: false },
          inputShape: "[B, S, 384]",
          outputShape: "[B, S, 12288]",
          params: 0,
          isValid: true,
        },
      },
    ],
    edges: [
      { id: "e1-2", source: "node-embed", target: "node-norm1", animated: true },
      { id: "e2-3", source: "node-norm1", target: "node-attn", animated: true },
      { id: "e3-4", source: "node-attn", target: "node-ffn", animated: true },
      { id: "e4-5", source: "node-ffn", target: "node-head", animated: true },
    ],
  },
  bert_encoder_25m: {
    config: {
      id: "bert_encoder_25m",
      name: "BERT / RoBERTa Encoder 25M",
      task_type: "classification",
      architecture_type: "encoder_only",
      vocab_size: 12288,
      d_model: 448,
      n_layers: 10,
      n_q: 7,
      n_kv: 7,
      d_ff: 1344,
      kernel_size: 3,
      tied_embeddings: false,
    },
    nodes: [
      {
        id: "node-embed",
        type: "archNode",
        position: { x: 250, y: 30 },
        data: {
          label: "Token & Position Embed",
          category: "embedding",
          layerType: "Embedding",
          config: { vocab_size: 12288, d_model: 448 },
          inputShape: "[B, S]",
          outputShape: "[B, S, 448]",
          params: 5505024,
          isValid: true,
        },
      },
      {
        id: "node-norm",
        type: "archNode",
        position: { x: 250, y: 150 },
        data: {
          label: "LayerNorm Pre-Attn",
          category: "norm",
          layerType: "LayerNorm",
          config: { d_model: 448, eps: 1e-5 },
          inputShape: "[B, S, 448]",
          outputShape: "[B, S, 448]",
          params: 896,
          isValid: true,
        },
      },
      {
        id: "node-attn",
        type: "archNode",
        position: { x: 250, y: 270 },
        data: {
          label: "Bidirectional Self-Attn (10x)",
          category: "attention",
          layerType: "MultiheadAttention",
          config: { d_model: 448, n_heads: 7 },
          inputShape: "[B, S, 448]",
          outputShape: "[B, S, 448]",
          params: 8028160,
          isValid: true,
        },
      },
      {
        id: "node-ffn",
        type: "archNode",
        position: { x: 250, y: 390 },
        data: {
          label: "GELU FFN Blocks (10x)",
          category: "feedforward",
          layerType: "MLP",
          config: { in_features: 448, out_features: 1344 },
          inputShape: "[B, S, 448]",
          outputShape: "[B, S, 448]",
          params: 12042240,
          isValid: true,
        },
      },
      {
        id: "node-head",
        type: "archNode",
        position: { x: 250, y: 510 },
        data: {
          label: "Sequence Classifier Head",
          category: "embedding",
          layerType: "Linear",
          config: { in_features: 448, out_features: 2, bias: true },
          inputShape: "[B, S, 448]",
          outputShape: "[B, 2]",
          params: 898,
          isValid: true,
        },
      },
    ],
    edges: [
      { id: "e1-2", source: "node-embed", target: "node-norm", animated: true },
      { id: "e2-3", source: "node-norm", target: "node-attn", animated: true },
      { id: "e3-4", source: "node-attn", target: "node-ffn", animated: true },
      { id: "e4-5", source: "node-ffn", target: "node-head", animated: true },
    ],
  },
  conv1d_network_4m: {
    config: {
      id: "conv1d_network_4m",
      name: "1D Causal CNN Network 4M",
      task_type: "classification",
      architecture_type: "cnn",
      vocab_size: 12288,
      d_model: 384,
      n_layers: 8,
      n_q: 6,
      n_kv: 6,
      d_ff: 768,
      kernel_size: 5,
      tied_embeddings: false,
    },
    nodes: [
      {
        id: "node-conv1",
        type: "archNode",
        position: { x: 250, y: 30 },
        data: {
          label: "Conv1D Input Stem",
          category: "convolution",
          layerType: "Conv1D",
          config: { in_channels: 128, out_channels: 384, kernel_size: 5 },
          inputShape: "[B, 128, S]",
          outputShape: "[B, 384, S]",
          params: 245760,
          isValid: true,
        },
      },
      {
        id: "node-conv2",
        type: "archNode",
        position: { x: 250, y: 150 },
        data: {
          label: "Stacked Conv1D Blocks (8x)",
          category: "convolution",
          layerType: "Conv1D",
          config: { in_channels: 384, out_channels: 384, kernel_size: 5 },
          inputShape: "[B, 384, S]",
          outputShape: "[B, 384, S]",
          params: 3932160,
          isValid: true,
        },
      },
      {
        id: "node-norm",
        type: "archNode",
        position: { x: 250, y: 270 },
        data: {
          label: "RMSNorm & Activation",
          category: "norm",
          layerType: "RMSNorm",
          config: { d_model: 384, eps: 1e-6 },
          inputShape: "[B, 384, S]",
          outputShape: "[B, 384, S]",
          params: 384,
          isValid: true,
        },
      },
      {
        id: "node-head",
        type: "archNode",
        position: { x: 250, y: 390 },
        data: {
          label: "Classification Head",
          category: "embedding",
          layerType: "Linear",
          config: { in_features: 384, out_features: 2, bias: true },
          inputShape: "[B, 384]",
          outputShape: "[B, 2]",
          params: 770,
          isValid: true,
        },
      },
    ],
    edges: [
      { id: "e1-2", source: "node-conv1", target: "node-conv2", animated: true },
      { id: "e2-3", source: "node-conv2", target: "node-norm", animated: true },
      { id: "e3-4", source: "node-norm", target: "node-head", animated: true },
    ],
  },
};

export const NetworkStudioView: React.FC = () => {
  const { telemetry } = useHardwareTelemetry(10000);
  const hardwareVramGb = telemetry?.total_vram_mb && telemetry.total_vram_mb > 0
    ? Math.round((telemetry.total_vram_mb / 1024) * 10) / 10
    : undefined;
  const [nodes, setNodes, onNodesChange] = useNodesState(INITIAL_NODES);
  const [edges, setEdges, onEdgesChange] = useEdgesState(INITIAL_EDGES);
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null);
  const [componentCatalog, setComponentCatalog] = useState<NetworkComponentCatalog | null>(null);
  const [catalogLoading, setCatalogLoading] = useState(true);
  const [catalogError, setCatalogError] = useState<string | null>(null);
  const canvasRef = useRef<HTMLDivElement | null>(null);
  const flowRef = useRef<ReactFlowInstance<any, any> | null>(null);

  // Global Config state
  const [globalConfig, setGlobalConfig] = useState({
    id: "general_causal_48m",
    name: "General Causal LM 48.5M Baseline",
    task_type: "causal_lm",
    architecture_type: "hybrid_cnn_transformer",
    vocab_size: 12288,
    d_model: 512,
    n_layers: 16,
    n_q: 8,
    n_kv: 2,
    d_h: 64,
    d_ff: 1280,
    kernel_size: 4,
    conv_kernel_size: 4,
    use_local_conv: true,
    tied_embeddings: true,
  });

  const [templates, setTemplates] = useState<any[]>([]);
  const [registeredNetworks, setRegisteredNetworks] = useState<any[]>([]);
  const [isSaving, setIsSaving] = useState<boolean>(false);
  const [estimation, setEstimation] = useState<{
    parameters: any;
    memory: any;
  } | null>(null);

  const [validation, setValidation] = useState<{
    valid: boolean;
    issues: string[];
    warnings: string[];
  }>({ valid: true, issues: [], warnings: [] });

  const [statusMessage, setStatusMessage] = useState<string | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [infoModalLayer, setInfoModalLayer] = useState<string | null>(null);
  const [confirmDeleteNet, setConfirmDeleteNet] = useState<boolean>(false);
  const [showBlueprintGuide, setShowBlueprintGuide] = useState<boolean>(true);
  const [showFoundationModal, setShowFoundationModal] = useState<boolean>(false);
  const [foundationPresets, setFoundationPresets] = useState<any[]>([]);
  const [customHfRepo, setCustomHfRepo] = useState<string>("");
  const [isImporting, setIsImporting] = useState<boolean>(false);
  const [cloneDialogName, setCloneDialogName] = useState<string | null>(null);
  const [remoteCodePrompt, setRemoteCodePrompt] = useState<{
    repoId: string;
    modelName?: string;
    task?: string;
  } | null>(null);

  const reportStudioError = useCallback((message: string) => {
    setErrorMessage(message);
    window.setTimeout(() => setErrorMessage((current) => (current === message ? null : current)), 7000);
  }, []);

  // Computes which layers exist in the current canvas graph to provide shadow guidance
  const blueprintStatus = useMemo(() => {
    const hasEmbed = nodes.some((n) => {
      const d = n.data as any;
      return d?.category === "embedding" && d?.layerType !== "Linear";
    });
    const hasNorm = nodes.some((n) => (n.data as any)?.category === "norm");
    const hasAttn = nodes.some((n) => (n.data as any)?.category === "attention");
    const hasFFN = nodes.some((n) => (n.data as any)?.category === "feedforward");
    const hasHead = nodes.some((n) => {
      const d = n.data as any;
      return d?.layerType === "Linear" || String(d?.label || "").toLowerCase().includes("head");
    });

    const placedMap: Record<number, boolean> = {
      1: hasEmbed,
      2: hasNorm,
      3: hasAttn,
      4: hasFFN,
      5: hasHead,
    };

    return LLM_BLUEPRINT_STAGES.map((s) => ({
      ...s,
      placed: Boolean(placedMap[s.step]),
    }));
  }, [nodes]);

  const placedStagesCount = blueprintStatus.filter((s) => s.placed).length;

  // Custom node types definition for ReactFlow
  const nodeTypes = useMemo(() => ({ archNode: ArchitectureNode as any }), []);

  // Fetch networks & templates
  const fetchAllNetworks = useCallback(async () => {
    try {
      const [nets, tmpls] = await Promise.all([
        api.listNetworks(),
        api.getNetworkTemplates(),
      ]);
      setRegisteredNetworks(Array.isArray(nets) ? nets : []);
      setTemplates(Array.isArray(tmpls) ? tmpls : []);
    } catch (err) {
      console.error("Failed to load networks:", err);
    }
  }, []);

  useEffect(() => {
    fetchAllNetworks();
    api.getFoundationPresets().then(setFoundationPresets).catch(console.error);
  }, [fetchAllNetworks]);

  const handleImportFoundationModel = async (
    repoId: string,
    modelName?: string,
    task?: string,
    allowRemoteCode = false,
  ) => {
    setIsImporting(true);
    try {
      let res: any;
      try {
        res = await api.importFoundationModel(repoId, modelName, task, allowRemoteCode);
      } catch (firstError: any) {
        const message = String(firstError?.message || firstError);
        if (!allowRemoteCode && /trust_remote_code|remote code|custom code/i.test(message)) {
          // Ask in an in-app dialog; the native confirm() is unavailable in the
          // embedded webview and blocked by some browsers.
          setRemoteCodePrompt({ repoId, modelName, task });
          return;
        }
        throw firstError;
      }
      setStatusMessage(`Imported ${res.model?.name || repoId}!`);
      await fetchAllNetworks();
      if (res.model?.id) {
        await handleLoadNetwork(res.model.id);
      }
      setShowFoundationModal(false);
      setCustomHfRepo("");
      setTimeout(() => setStatusMessage(null), 3500);
    } catch (e: any) {
      reportStudioError(`Import failed: ${e.message}`);
    } finally {
      setIsImporting(false);
    }
  };

  // Stable signature of the drawing: dragging a node changes position but must not
  // re-trigger a backend validation, while adding/wiring/reconfiguring must.
  const canvasSignature = useMemo(
    () =>
      nodes
        .map((n) =>
          [
            n.id,
            n.data?.componentId ?? "",
            n.data?.componentLevel ?? "",
            JSON.stringify(n.data?.config ?? {}),
            JSON.stringify(n.data?.stages ?? []),
          ].join(":")
        )
        .join("|") +
      "||" +
      edges
        .map((e) => [e.source, ">", e.target, ":", e.sourceHandle ?? "", e.targetHandle ?? ""].join(""))
        .join(","),
    [nodes, edges]
  );

  // Recalculate metrics whenever the global config OR the drawing changes
  useEffect(() => {
    let active = true;
    // The backend derives layers_config from these nodes; without them the
    // estimate/validation describe a different (homogeneous) model than the
    // canvas, which is exactly the divergence this studio must not hide.
    const canvasConfig = {
      ...globalConfig,
      // Stages attached to a block travel with it as child entries, so the
      // estimate and the validation describe the composed model as drawn.
      layers: blockLayersPayload(nodes),
      edges,
    };
    api
      .estimateNetwork({
        config: canvasConfig,
        micro_batch_size: 4,
        seq_len: 256,
        dtype: "bfloat16",
        optimizer: "muon_adamw",
        hardware_total_vram_gb: hardwareVramGb,
      })
      .then((res) => {
        if (active && res) setEstimation(res);
      })
      .catch(console.error);

    api
      .validateNetwork(canvasConfig)
      .then((res: any) => {
        if (active && res) {
          setValidation({
            valid: Boolean(res.valid),
            issues: Array.isArray(res.issues)
              ? res.issues
              : Array.isArray(res.errors)
              ? res.errors
              : [],
            warnings: Array.isArray(res.warnings) ? res.warnings : [],
          });
        }
      })
      .catch(console.error);

    return () => {
      active = false;
    };
  }, [globalConfig, hardwareVramGb, canvasSignature]);

  const onConnect = useCallback(
    (params: Connection) => setEdges((eds) => addEdge({ ...params, animated: true }, eds)),
    [setEdges]
  );

  const onNodeClick = useCallback((_: any, node: Node) => {
    setSelectedNodeId(node.id);
  }, []);

  const onPaneClick = useCallback(() => {
    setSelectedNodeId(null);
  }, []);

  const handleAddPaletteNode = (item: PaletteItem) => {
    const id = `node-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
    // Place the block in the current viewport rather than in an off-screen
    // cascade. The user can still drag it anywhere afterwards.
    let position = { x: 250, y: (nodes.length + 1) * 110 };
    const rect = canvasRef.current?.getBoundingClientRect();
    if (rect && flowRef.current) {
      const center = flowRef.current.screenToFlowPosition({
        x: rect.left + rect.width / 2,
        y: rect.top + rect.height / 2,
      });
      const offset = (nodes.length % 4) * 24;
      position = {
        x: Math.max(0, center.x - 140 + offset),
        y: Math.max(0, center.y - 60 + offset),
      };
    }
    const newNode: Node = {
      id,
      type: "archNode",
      position,
      data: {
        label: item.name,
        category: item.category,
        categoryName: item.categoryName,
        componentId: item.id,
        componentLevel: item.level,
        componentDescription: item.description,
        componentInput: item.inputContract,
        componentOutput: item.outputContract,
        componentParameterFormula: item.parameterFormula,
        layerType: item.layerType,
        config: { ...item.defaultConfig },
        inputShape: item.inputContract,
        outputShape: item.outputContract,
        isValid: undefined,
      },
    };
    setNodes((nds) => [...nds, newNode]);
    setSelectedNodeId(id);

    const previewConfigKey = JSON.stringify(item.defaultConfig);
    void api
      .previewNetworkComponent(item.id, item.defaultConfig)
      .then((preview) => {
        setNodes((nds) =>
          nds.map((node) => {
            if (node.id !== id) return node;
            // Do not let a slow default preview overwrite a config the user
            // already changed while the request was in flight.
            if (JSON.stringify(node.data.config) !== previewConfigKey) return node;
            return {
              ...node,
              data: {
                ...node.data,
                params: preview.parameter_count,
                isValid: preview.valid,
                previewErrors: preview.errors,
              },
            };
          })
        );
      })
      .catch(() => {
        // Keep the node usable even if only the metadata preview is unavailable.
      });
  };

  const handleRenameNode = useCallback(
    (nodeId: string, label: string) => {
      setNodes((nds) =>
        nds.map((node) =>
          node.id === nodeId
            ? { ...node, data: { ...node.data, label } }
            : node
        )
      );
    },
    [setNodes]
  );

  const handleUpdateNodeStats = useCallback(
    (nodeId: string, stats: { params?: number; isValid?: boolean; previewErrors?: string[] }) => {
      setNodes((nds) =>
        nds.map((node) =>
          node.id === nodeId
            ? { ...node, data: { ...node.data, ...stats } }
            : node
        )
      );
    },
    [setNodes]
  );

  // Block Library view only (Easy lists trainable blocks, Advanced lists the
  // whole registry). Easy by default; the stored choice is applied after mount
  // so the first render matches the server HTML.
  const [studioMode, setStudioMode] = useState<StudioMode>("easy");

  useEffect(() => {
    setStudioMode(readStudioMode());
  }, []);

  const handleStudioModeChange = useCallback((mode: StudioMode) => {
    setStudioMode(mode);
    writeStudioMode(mode);
  }, []);

  const handleUpdateNodeOptions = useCallback(
    (nodeId: string, options: { residual?: boolean; residualScale?: number }) => {
      setNodes((nds) =>
        nds.map((node) => {
          if (node.id !== nodeId) return node;
          const data = { ...node.data } as Record<string, any>;
          if (options.residual !== undefined) data.residual = options.residual;
          if (options.residualScale !== undefined) data.residualScale = options.residualScale;
          return { ...node, data };
        })
      );
    },
    [setNodes]
  );

  const handleUpdateNodeStages = useCallback(
    (nodeId: string, stages: { id: string; config: Record<string, any> }[]) => {
      setNodes((nds) =>
        nds.map((node) =>
          node.id === nodeId
            ? { ...node, data: { ...node.data, stages } }
            : node
        )
      );
    },
    [setNodes]
  );

  const loadComponentCatalog = useCallback(async () => {
    setCatalogLoading(true);
    setCatalogError(null);
    try {
      const catalog = await api.getNetworkComponents();
      setComponentCatalog(catalog);
    } catch (error: any) {
      setCatalogError(error?.message || "Could not load the component registry.");
    } finally {
      setCatalogLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadComponentCatalog();
  }, [loadComponentCatalog]);

  const handleUpdateGlobalConfig = useCallback(
    (updates: Partial<any>) => {
      setGlobalConfig((prev) => {
        const next = { ...prev, ...updates };
        if (
          updates.d_h === undefined &&
          (updates.d_model !== undefined || updates.n_q !== undefined)
        ) {
          const nextD = Number(next.d_model);
          const nextQ = Number(next.n_q);
          if (nextD > 0 && nextQ > 0 && nextD % nextQ === 0) {
            next.d_h = nextD / nextQ;
          }
        }

        // Automatically propagate d_model to all existing nodes in canvas and their shapes
        if (updates.d_model !== undefined && updates.d_model !== prev.d_model) {
          const newD = Number(updates.d_model);
          const oldD = Number(prev.d_model);
          setNodes((nds) =>
            nds.map((n) => {
              const d = n.data as any;
              const cfg = { ...(d?.config || {}) };
              let changed = false;
              if ("d_model" in cfg) {
                cfg.d_model = newD;
                changed = true;
              }
              if ("in_features" in cfg && (cfg.in_features === oldD || d?.layerType === "Linear")) {
                cfg.in_features = newD;
                changed = true;
              }
              if (changed) {
                const inShape = typeof d?.inputShape === "string"
                  ? d.inputShape.replace(String(oldD), String(newD))
                  : d?.inputShape;
                const outShape = typeof d?.outputShape === "string"
                  ? d.outputShape.replace(String(oldD), String(newD))
                  : d?.outputShape;
                return {
                  ...n,
                  data: {
                    ...d,
                    config: cfg,
                    inputShape: inShape,
                    outputShape: outShape,
                    params: undefined,
                    isValid: undefined,
                  },
                };
              }
              return n;
            })
          );
          setStatusMessage(`d_model synchronized to ${newD} across all layers`);
          setTimeout(() => setStatusMessage(null), 3000);
        }

        // Automatically propagate vocab_size to Embedding and Linear LM Head
        if (updates.vocab_size !== undefined && updates.vocab_size !== prev.vocab_size) {
          const newV = Number(updates.vocab_size);
          const oldV = Number(prev.vocab_size);
          setNodes((nds) =>
            nds.map((n) => {
              const d = n.data as any;
              const cfg = { ...(d?.config || {}) };
              let changed = false;
              if ("vocab_size" in cfg) {
                cfg.vocab_size = newV;
                changed = true;
              }
              if ("out_features" in cfg && (cfg.out_features === oldV || d?.layerType === "Linear")) {
                cfg.out_features = newV;
                changed = true;
              }
              if (changed) {
                const outShape = typeof d?.outputShape === "string"
                  ? d.outputShape.replace(String(oldV), String(newV))
                  : d?.outputShape;
                return {
                  ...n,
                  data: {
                    ...d,
                    config: cfg,
                    outputShape: outShape,
                    params: undefined,
                    isValid: undefined,
                  },
                };
              }
              return n;
            })
          );
        }

        return next;
      });
    },
    [setNodes]
  );

  const handleUpdateNodeConfig = useCallback(
    (nodeId: string, newConfig: Record<string, any>) => {
      const targetNode = nodes.find((n) => n.id === nodeId);
      const oldD = (targetNode?.data as any)?.config?.d_model;
      const newD = newConfig.d_model;

      // If user changed d_model on this node, sync the model-wide width first,
      // then keep this node's concrete edit. Do not return early: returning
      // dropped the edit and left the inspector showing the stale value.
      if (newD !== undefined && oldD !== undefined && newD !== oldD) {
        handleUpdateGlobalConfig({ d_model: Number(newD) });
      }

      setNodes((nds) =>
        nds.map((n) => {
          if (n.id === nodeId) {
            return {
              ...n,
              data: {
                ...n.data,
                config: newConfig,
                label: newConfig.label || n.data.label,
                params: undefined,
                previewErrors: [],
                isValid: undefined,
              },
            };
          }
          return n;
        })
      );
    },
    [nodes, setNodes, handleUpdateGlobalConfig]
  );

  const handleApplyBudgetPlan = useCallback(
    (plan: any) => {
      const cfg = plan?.config || {};
      const d_m = Number(cfg.d_model || globalConfig.d_model || 512);
      const v_s = Number(cfg.vocab_size || globalConfig.vocab_size || 12288);
      const n_l = Number(cfg.n_layers || globalConfig.n_layers || 16);
      const n_q = Number(cfg.n_q || globalConfig.n_q || 8);
      const n_kv = Math.max(1, Math.min(n_q, Number(cfg.n_kv || globalConfig.n_kv || 1)));
      const d_ff = Number(cfg.d_ff || globalConfig.d_ff || Math.round(d_m * 2.5));
      const k_s = Number(cfg.conv_kernel_size || cfg.kernel_size || globalConfig.kernel_size || 4);
      const d_h = Number(cfg.d_h || globalConfig.d_h || Math.floor(d_m / n_q));
      const tied = Boolean(
        cfg.tie_word_embeddings ??
          cfg.tied_embeddings ??
          globalConfig.tied_embeddings ??
          true
      );
      const mode = String(plan?.attention_mode || (n_kv === 1 ? "mqa" : n_kv < n_q ? "gqa" : "mha")).toUpperCase();
      const oldD = Number(globalConfig.d_model) || d_m;

      handleUpdateGlobalConfig({
        d_model: d_m,
        n_layers: n_l,
        n_q,
        n_kv,
        d_h,
        d_ff,
        kernel_size: k_s,
        conv_kernel_size: k_s,
        use_local_conv:
          typeof cfg.use_local_conv === "boolean"
            ? cfg.use_local_conv
            : globalConfig.use_local_conv,
        max_seq_len: Number(
          cfg.max_seq_len || (globalConfig as any).max_seq_len || 2048
        ),
        activation: cfg.activation || (globalConfig as any).activation,
        norm_type: cfg.norm_type || (globalConfig as any).norm_type,
        pos_encoding: cfg.pos_encoding || (globalConfig as any).pos_encoding,
        qk_norm:
          typeof cfg.qk_norm === "boolean"
            ? cfg.qk_norm
            : (globalConfig as any).qk_norm,
        bias:
          typeof cfg.bias === "boolean"
            ? cfg.bias
            : (globalConfig as any).bias,
        tied_embeddings: tied,
        tie_word_embeddings: tied,
        architecture_type:
          cfg.architecture_type ||
          cfg.architecture_family ||
          globalConfig.architecture_type,
      });

      setNodes((nds) =>
        nds.map((n) => {
          const d = n.data as any;
          const nodeCfg = { ...(d?.config || {}) };
          let changed = false;
          if ("d_model" in nodeCfg) { nodeCfg.d_model = d_m; changed = true; }
          if ("in_features" in nodeCfg) { nodeCfg.in_features = d_m; changed = true; }
          if ("out_features" in nodeCfg && nodeCfg.out_features !== v_s) {
            nodeCfg.out_features = v_s;
            changed = true;
          }
          if ("vocab_size" in nodeCfg) { nodeCfg.vocab_size = v_s; changed = true; }
          if ("n_q" in nodeCfg) { nodeCfg.n_q = n_q; changed = true; }
          if ("n_kv" in nodeCfg) { nodeCfg.n_kv = n_kv; changed = true; }
          if ("d_h" in nodeCfg) { nodeCfg.d_h = d_h; changed = true; }
          if ("d_ff" in nodeCfg) { nodeCfg.d_ff = d_ff; changed = true; }
          if ("kernel_size" in nodeCfg) { nodeCfg.kernel_size = k_s; changed = true; }
          if ("conv_kernel_size" in nodeCfg) { nodeCfg.conv_kernel_size = k_s; changed = true; }

          let label = d?.label;
          if (typeof label === "string") {
            let nextLabel = label.replace(/\(\d+x\)/, `(${n_l}x)`);
            if (d?.category === "attention") {
              nextLabel = nextLabel.replace(/\b(MHA|GQA|MQA)\b/, mode);
            }
            if (nextLabel !== label) {
              label = nextLabel;
              changed = true;
            }
          }
          if (!changed) return n;
          const syncShape = (shape: any) =>
            typeof shape === "string" ? shape.replace(String(oldD), String(d_m)) : shape;
          return {
            ...n,
            data: {
              ...d,
              config: nodeCfg,
              label,
              inputShape: syncShape(d?.inputShape),
              outputShape: syncShape(d?.outputShape),
            },
          };
        })
      );
      setStatusMessage(`Applied budget plan: ${d_m}d × ${n_l} layers (${mode}).`);
      setTimeout(() => setStatusMessage(null), 3500);
    },
    [globalConfig, handleUpdateGlobalConfig, setNodes]
  );
  // Auto-places the complete recommended 5-stage architecture pipeline
  const handleAutoPlaceRecommendedPipeline = useCallback(() => {
    const d_m = globalConfig.d_model || 512;
    const v_s = globalConfig.vocab_size || 12288;
    const n_q = globalConfig.n_q || 8;
    const n_kv = globalConfig.n_kv || 2;
    const d_ff = globalConfig.d_ff || Math.round(d_m * 2.5);

    const recommendedNodes: Node[] = [
      {
        id: "node-embed",
        type: "archNode",
        position: { x: 250, y: 30 },
        data: {
          label: "Token & Position Embed",
          category: "embedding",
          layerType: "Embedding",
          config: { vocab_size: v_s, d_model: d_m },
          inputShape: "[B, S]",
          outputShape: `[B, S, ${d_m}]`,
          params: v_s * d_m,
          isValid: true,
        },
      },
      {
        id: "node-norm1",
        type: "archNode",
        position: { x: 250, y: 150 },
        data: {
          label: "Input RMSNorm",
          category: "norm",
          layerType: "RMSNorm",
          config: { d_model: d_m, eps: 1e-6 },
          inputShape: `[B, S, ${d_m}]`,
          outputShape: `[B, S, ${d_m}]`,
          params: d_m,
          isValid: true,
        },
      },
      {
        id: "node-attn",
        type: "archNode",
        position: { x: 250, y: 270 },
        data: {
          label: `GQA Attention Blocks (${globalConfig.n_layers || 16}x)`,
          category: "attention",
          layerType: "GQAAttention",
          config: { d_model: d_m, n_q, n_kv },
          inputShape: `[B, S, ${d_m}]`,
          outputShape: `[B, S, ${d_m}]`,
          params: Math.round(d_m * d_m * 2),
          isValid: true,
        },
      },
      {
        id: "node-ffn",
        type: "archNode",
        position: { x: 250, y: 390 },
        data: {
          label: `SwiGLU FFN Blocks (${globalConfig.n_layers || 16}x)`,
          category: "feedforward",
          layerType: "SwiGLU",
          config: { d_model: d_m, d_ff },
          inputShape: `[B, S, ${d_m}]`,
          outputShape: `[B, S, ${d_m}]`,
          params: Math.round(d_m * d_ff * 3),
          isValid: true,
        },
      },
      {
        id: "node-head",
        type: "archNode",
        position: { x: 250, y: 510 },
        data: {
          label: "LM Head (Tied)",
          category: "embedding",
          layerType: "Linear",
          config: { in_features: d_m, out_features: v_s, bias: false },
          inputShape: `[B, S, ${d_m}]`,
          outputShape: `[B, S, ${v_s}]`,
          params: globalConfig.tied_embeddings ? 0 : d_m * v_s,
          isValid: true,
        },
      },
    ];

    const recommendedEdges: Edge[] = [
      { id: "e1-2", source: "node-embed", target: "node-norm1", animated: true },
      { id: "e2-3", source: "node-norm1", target: "node-attn", animated: true },
      { id: "e3-4", source: "node-attn", target: "node-ffn", animated: true },
      { id: "e4-5", source: "node-ffn", target: "node-head", animated: true },
    ];

    setNodes(recommendedNodes);
    setEdges(recommendedEdges);
    setSelectedNodeId("node-embed");
    setStatusMessage("Recommended 5-stage autoregressive LLM pipeline placed!");
    setTimeout(() => setStatusMessage(null), 3500);
  }, [globalConfig, setNodes, setEdges]);

  // Places an individual step from the shadow blueprint guide
  const handlePlaceBlueprintStage = useCallback(
    (stepNum: number) => {
      const d_m = globalConfig.d_model || 512;
      const v_s = globalConfig.vocab_size || 12288;
      const n_q = globalConfig.n_q || 8;
      const n_kv = globalConfig.n_kv || 2;
      const d_ff = globalConfig.d_ff || Math.round(d_m * 2.5);

      const stepConfigs: Record<
        number,
        {
          id: string;
          label: string;
          layerType: string;
          category: any;
          config: any;
          inShape: string;
          outShape: string;
          y: number;
        }
      > = {
        1: {
          id: `node_embed_${Date.now()}`,
          label: "Token Embedding",
          layerType: "Embedding",
          category: "embedding",
          config: { vocab_size: v_s, d_model: d_m },
          inShape: "[B, S]",
          outShape: `[B, S, ${d_m}]`,
          y: 30,
        },
        2: {
          id: `node_norm_${Date.now()}`,
          label: "Input RMSNorm",
          layerType: "RMSNorm",
          category: "norm",
          config: { d_model: d_m, eps: 1e-6 },
          inShape: `[B, S, ${d_m}]`,
          outShape: `[B, S, ${d_m}]`,
          y: 150,
        },
        3: {
          id: `node_attn_${Date.now()}`,
          label: "GQA Attention",
          layerType: "GQAAttention",
          category: "attention",
          config: { d_model: d_m, n_q, n_kv },
          inShape: `[B, S, ${d_m}]`,
          outShape: `[B, S, ${d_m}]`,
          y: 270,
        },
        4: {
          id: `node_ffn_${Date.now()}`,
          label: "SwiGLU FFN",
          layerType: "SwiGLU",
          category: "feedforward",
          config: { d_model: d_m, d_ff },
          inShape: `[B, S, ${d_m}]`,
          outShape: `[B, S, ${d_m}]`,
          y: 390,
        },
        5: {
          id: `node_head_${Date.now()}`,
          label: "LM Head",
          layerType: "Linear",
          category: "embedding",
          config: { in_features: d_m, out_features: v_s, bias: false },
          inShape: `[B, S, ${d_m}]`,
          outShape: `[B, S, ${v_s}]`,
          y: 510,
        },
      };

      const target = stepConfigs[stepNum];
      if (!target) return;

      const newNode: Node = {
        id: target.id,
        type: "archNode",
        position: { x: 250, y: target.y },
        data: {
          label: target.label,
          category: target.category,
          layerType: target.layerType,
          config: target.config,
          inputShape: target.inShape,
          outputShape: target.outShape,
          params: 0,
          isValid: true,
        },
      };

      setNodes((nds) => [...nds, newNode]);
      setSelectedNodeId(target.id);

      // Auto-wire to last existing node
      if (nodes.length > 0) {
        const lastNode = nodes[nodes.length - 1];
        setEdges((eds) => [
          ...eds,
          {
            id: `e_${lastNode.id}_${target.id}`,
            source: lastNode.id,
            target: target.id,
            animated: true,
          },
        ]);
      }

      setStatusMessage(`Step ${stepNum} (${target.label}) placed on canvas`);
      setTimeout(() => setStatusMessage(null), 3000);
    },
    [globalConfig, nodes, setNodes, setEdges]
  );

  const handleDeleteNode = useCallback(
    (nodeId: string) => {
      setNodes((nds) => nds.filter((n) => n.id !== nodeId));
      setEdges((eds) => eds.filter((e) => e.source !== nodeId && e.target !== nodeId));
      setSelectedNodeId(null);
    },
    [setNodes, setEdges]
  );

  const handleDuplicateSelectedNode = useCallback(() => {
    if (!selectedNodeId) return;
    const nodeToDup = nodes.find((n) => n.id === selectedNodeId);
    if (!nodeToDup) return;
    const newId = `node_${Date.now().toString().slice(-6)}`;
    const newNode: Node = {
      ...nodeToDup,
      id: newId,
      position: {
        x: nodeToDup.position.x + 30,
        y: nodeToDup.position.y + 30,
      },
      data: {
        ...nodeToDup.data,
        label: `${nodeToDup.data.label} (Copy)`,
      },
    };
    setNodes((nds) => [...nds, newNode]);
    setSelectedNodeId(newId);
    setStatusMessage(`Duplicated '${nodeToDup.data.label}'`);
    setTimeout(() => setStatusMessage(null), 2500);
  }, [selectedNodeId, nodes, setNodes]);

  // Canvas building zone keyboard shortcuts: Del/Backspace to delete selected, Ctrl+D to duplicate
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === "INPUT" ||
          target.tagName === "TEXTAREA" ||
          target.tagName === "SELECT" ||
          target.isContentEditable)
      ) {
        return;
      }

      if ((e.key === "Delete" || e.key === "Backspace") && selectedNodeId) {
        e.preventDefault();
        handleDeleteNode(selectedNodeId);
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "d" && selectedNodeId) {
        e.preventDefault();
        handleDuplicateSelectedNode();
      }
    };

    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [selectedNodeId, handleDeleteNode, handleDuplicateSelectedNode]);

  const handleCreateScratch = useCallback(() => {
    setNodes([]);
    setEdges([]);
    setSelectedNodeId(null);
    setGlobalConfig({
      id: `custom_net_${Date.now().toString().slice(-6)}`,
      name: "Custom Architecture (Scratch)",
      task_type: "causal_lm",
      architecture_type: "custom",
      vocab_size: 12288,
      d_model: 512,
      n_layers: 4,
      n_q: 8,
      n_kv: 2,
      d_h: 64,
      d_ff: 1024,
      kernel_size: 4,
      conv_kernel_size: 4,
      use_local_conv: false,
      tied_embeddings: false,
    });
    setStatusMessage("Blank canvas ready. Build your architecture from scratch!");
    setTimeout(() => setStatusMessage(null), 3500);
  }, [setNodes, setEdges]);

  // Master Network Loader: handles templates, custom user models, and URL parameters
  const handleLoadNetwork = useCallback(
    async (networkId: string) => {
      if (!networkId) return;

      if (networkId === "custom_scratch" || networkId === "scratch") {
        handleCreateScratch();
        return;
      }

      try {
        let fullNet: any = null;
        try {
          fullNet = await api.getNetwork(networkId);
        } catch {
          // Fallback to presets or templates
        }

        if (!fullNet && PRESET_GRAPHS[networkId]) {
          const preset = PRESET_GRAPHS[networkId];
          const presetD = Number(preset.config.d_model || 512);
          const presetQ = Number(preset.config.n_q || 8);
          const presetKernel = Number(
            preset.config.conv_kernel_size || preset.config.kernel_size || 4
          );
          setGlobalConfig({
            ...preset.config,
            d_h: preset.config.d_h || Math.floor(presetD / presetQ),
            kernel_size: presetKernel,
            conv_kernel_size: presetKernel,
            use_local_conv:
              typeof preset.config.use_local_conv === "boolean"
                ? preset.config.use_local_conv
                : String(preset.config.architecture_type || "").includes(
                    "hybrid"
                  ),
          });
          setNodes(preset.nodes);
          setEdges(preset.edges);
          setSelectedNodeId(null);
          setStatusMessage(`Loaded architecture preset: ${preset.config.name}`);
          setTimeout(() => setStatusMessage(null), 3000);
          return;
        }

        if (!fullNet) {
          const t = templates.find((item) => item.id === networkId);
          if (t) fullNet = t;
        }

        if (!fullNet) {
          const r = registeredNetworks.find((item) => item.id === networkId);
          if (r) fullNet = r;
        }

        if (!fullNet) {
          setStatusMessage(`Network '${networkId}' not found.`);
          setTimeout(() => setStatusMessage(null), 3500);
          return;
        }

        // 1. Update Global Config
        setGlobalConfig({
          id: fullNet.id || networkId,
          name: fullNet.name || networkId,
          task_type: fullNet.task_type || fullNet.supported_tasks?.[0] || "causal_lm",
          architecture_type: fullNet.architecture_type || fullNet.architecture_family || "decoder_only",
          vocab_size: fullNet.vocab_size || 12288,
          d_model: fullNet.d_model || 512,
          n_layers: fullNet.n_layers || 8,
          n_q: fullNet.n_q || 8,
          n_kv: fullNet.n_kv || 2,
          d_h:
            fullNet.d_h ||
            Math.floor((fullNet.d_model || 512) / (fullNet.n_q || 8)),
          d_ff: fullNet.d_ff || 1280,
          kernel_size:
            fullNet.conv_kernel_size ?? fullNet.kernel_size ?? 4,
          conv_kernel_size:
            fullNet.conv_kernel_size ?? fullNet.kernel_size ?? 4,
          use_local_conv:
            typeof fullNet.use_local_conv === "boolean"
              ? fullNet.use_local_conv
              : String(
                  fullNet.architecture_type ||
                    fullNet.architecture_family ||
                    ""
                ).includes("hybrid"),
          tied_embeddings: fullNet.tied_embeddings ?? fullNet.tie_word_embeddings ?? true,
        });

        // 2. Restore Visual Graph (nodes & edges)
        if (Array.isArray(fullNet.nodes) && fullNet.nodes.length > 0) {
          // Stages live in the executable layers_config; re-attach them so the
          // inspector shows the composition instead of an empty stage list.
          const restoredStages = stagesFromLayersConfig(fullNet.layers_config);
          const restoredOptions = blockOptionsFromLayersConfig(fullNet.layers_config);
          const restoredNodes = fullNet.nodes.map((node: any, index: number) => {
            const stages = Array.isArray(node?.data?.stages)
              ? node.data.stages
              : restoredStages[index] || [];
            const options = restoredOptions[index];
            if (stages.length === 0 && !options?.residual) return node;
            const data: Record<string, any> = { ...node.data };
            if (stages.length > 0) data.stages = stages;
            if (options?.residual) {
              data.residual = true;
              data.residualScale = options.residualScale;
            }
            return { ...node, data };
          });
          setNodes(restoredNodes);
          setEdges(Array.isArray(fullNet.edges) ? fullNet.edges : []);
        } else if (Array.isArray(fullNet.layers) && fullNet.layers.length > 0) {
          // Reconstruct graph from layers list
          const reconstructedNodes: Node[] = fullNet.layers.map((l: any, i: number) => {
            const layerType = l.type || l.layerType || "Linear";
            const category = LAYER_TYPE_CATEGORY_MAP[layerType] || "structural";
            return {
              id: l.id || `node-${i + 1}`,
              type: "archNode",
              position: l.position || { x: 250, y: 30 + i * 120 },
              data: {
                label: l.label || `${layerType} Layer`,
                category,
                layerType,
                componentId: l.componentId,
                componentLevel: l.componentLevel,
                componentDescription: l.componentDescription,
                componentInput: l.inputShape,
                componentOutput: l.outputShape,
                config: l.config || {},
                inputShape: l.inputShape || "[B, S, D]",
                outputShape: l.outputShape || "[B, S, D]",
                params: l.params,
                isValid: l.isValid,
                stages: Array.isArray(l.stages) ? l.stages : [],
              },
            };
          });

          const reconstructedEdges: Edge[] = reconstructedNodes.slice(0, -1).map((n, i) => ({
            id: `e${i}-${i + 1}`,
            source: n.id,
            target: reconstructedNodes[i + 1].id,
            animated: true,
          }));

          setNodes(reconstructedNodes);
          setEdges(reconstructedEdges);
        } else if (PRESET_GRAPHS[networkId]) {
          setNodes(PRESET_GRAPHS[networkId].nodes);
          setEdges(PRESET_GRAPHS[networkId].edges);
        } else {
          // Synthesize canonical LLM pipeline
          const d_m = fullNet.d_model || 512;
          const v_s = fullNet.vocab_size || 12288;
          const n_l = fullNet.n_layers || 8;
          const n_q = fullNet.n_q || 8;
          const n_kv = fullNet.n_kv || 2;
          const d_ff = fullNet.d_ff || d_m * 4;

          const syntheticNodes: Node[] = [
            {
              id: "node-embed",
              type: "archNode",
              position: { x: 250, y: 30 },
              data: {
                label: "Token & Position Embed",
                category: "embedding",
                layerType: "Embedding",
                config: { vocab_size: v_s, d_model: d_m },
                inputShape: "[B, S]",
                outputShape: `[B, S, ${d_m}]`,
                params: v_s * d_m,
                isValid: true,
              },
            },
            {
              id: "node-norm1",
              type: "archNode",
              position: { x: 250, y: 150 },
              data: {
                label: "Input RMSNorm",
                category: "norm",
                layerType: "RMSNorm",
                config: { d_model: d_m, eps: 1e-6 },
                inputShape: `[B, S, ${d_m}]`,
                outputShape: `[B, S, ${d_m}]`,
                params: d_m,
                isValid: true,
              },
            },
            {
              id: "node-attn",
              type: "archNode",
              position: { x: 250, y: 270 },
              data: {
                label: `Attention Blocks (${n_l}x)`,
                category: "attention",
                layerType: n_kv === n_q ? "MultiheadAttention" : "GQAAttention",
                config: { d_model: d_m, n_q, n_kv },
                inputShape: `[B, S, ${d_m}]`,
                outputShape: `[B, S, ${d_m}]`,
                params: 4 * d_m * d_m * n_l,
                isValid: true,
              },
            },
            {
              id: "node-ffn",
              type: "archNode",
              position: { x: 250, y: 390 },
              data: {
                label: `SwiGLU FFN Blocks (${n_l}x)`,
                category: "feedforward",
                layerType: "SwiGLU",
                config: { d_model: d_m, d_ff },
                inputShape: `[B, S, ${d_m}]`,
                outputShape: `[B, S, ${d_m}]`,
                params: 3 * d_m * d_ff * n_l,
                isValid: true,
              },
            },
            {
              id: "node-head",
              type: "archNode",
              position: { x: 250, y: 510 },
              data: {
                label: "LM Head (Projection)",
                category: "embedding",
                layerType: "Linear",
                config: { in_features: d_m, out_features: v_s, bias: false },
                inputShape: `[B, S, ${d_m}]`,
                outputShape: `[B, S, ${v_s}]`,
                params: 0,
                isValid: true,
              },
            },
          ];

          const syntheticEdges: Edge[] = [
            { id: "e1-2", source: "node-embed", target: "node-norm1", animated: true },
            { id: "e2-3", source: "node-norm1", target: "node-attn", animated: true },
            { id: "e3-4", source: "node-attn", target: "node-ffn", animated: true },
            { id: "e4-5", source: "node-ffn", target: "node-head", animated: true },
          ];

          setNodes(syntheticNodes);
          setEdges(syntheticEdges);
        }

        setSelectedNodeId(null);
        setStatusMessage(`Loaded architecture: ${fullNet.name || networkId}`);
        setTimeout(() => setStatusMessage(null), 3500);
      } catch (e: any) {
        console.error("Failed to load network:", e);
        setStatusMessage(`Failed to load network: ${e.message}`);
        setTimeout(() => setStatusMessage(null), 4000);
      }
    },
    [handleCreateScratch, templates, registeredNetworks, setNodes, setEdges]
  );

  // URL Query parameter navigation: ?network=<id> or ?id=<id> or ?template=<id> or ?scratch=true
  useEffect(() => {
    if (typeof window !== "undefined") {
      const search = window.location.search;
      if (search) {
        const params = new URLSearchParams(search);
        if (params.get("scratch") === "true") {
          handleCreateScratch();
        } else {
          const target =
            params.get("network") ||
            params.get("id") ||
            params.get("model") ||
            params.get("template");
          if (target) {
            handleLoadNetwork(target);
          }
        }
      }
    }
  }, [handleCreateScratch, handleLoadNetwork]);

  const handleSaveNetwork = async () => {
    setIsSaving(true);
    try {
      const tiedEmbeddings = Boolean(
        (globalConfig as any).tied_embeddings ??
          (globalConfig as any).tie_word_embeddings ??
          true
      );
      const payload = {
        ...globalConfig,
        tie_word_embeddings: tiedEmbeddings,
        tied_embeddings: tiedEmbeddings,
        layers: blockLayersPayload(nodes),
        nodes: nodes,
        edges: edges,
        parameters: estimation?.parameters,
        memory: estimation?.memory,
      };
      const saved = await api.saveNetwork(payload);
      const ignored = Array.isArray(saved?.unsupported_nodes) ? saved.unsupported_nodes : [];
      if (ignored.length > 0) {
        const names = ignored
          .slice(0, 3)
          .map((node: any) => node?.component_id || node?.node_id)
          .join(", ");
        setStatusMessage(
          `Saved. ${ignored.length} canvas node(s) will NOT be trained: ${names}${
            ignored.length > 3 ? " ..." : ""
          }`
        );
      } else {
        setStatusMessage(`Architecture '${globalConfig.name}' saved to Registry!`);
      }
      await fetchAllNetworks();
      setTimeout(() => setStatusMessage(null), 6000);
      return saved;
    } catch (e: any) {
      reportStudioError(`Save error: ${e.message}`);
      return null;
    } finally {
      setIsSaving(false);
    }
  };

  const openCloneDialog = () => {
    setCloneDialogName(`Clone of ${globalConfig.name}`);
  };

  const handleCloneNetwork = async () => {
    const newName = (cloneDialogName || "").trim();
    if (!newName) {
      reportStudioError("Enter a name for the cloned network.");
      return;
    }
    const cleanId = newName.toLowerCase().replace(/[^a-z0-9_-]/g, "_").slice(0, 48);
    const newId = `${cleanId}_${Date.now().toString().slice(-4)}`;
    try {
      await api.cloneNetwork(globalConfig.id, newId, newName);
      setGlobalConfig((prev) => ({ ...prev, id: newId, name: newName }));
      await fetchAllNetworks();
      setCloneDialogName(null);
      setStatusMessage(`Architecture cloned as '${newName}'!`);
      setTimeout(() => setStatusMessage(null), 4000);
    } catch (e: any) {
      reportStudioError(`Clone error: ${e.message}`);
    }
  };

  const handleDeleteNetwork = async () => {
    try {
      await api.deleteNetwork(globalConfig.id);
      setConfirmDeleteNet(false);
      setStatusMessage(`Deleted '${globalConfig.name}' from Registry`);
      await fetchAllNetworks();
      handleLoadNetwork("general_causal_48m");
    } catch (e: any) {
      reportStudioError(`Delete error: ${e.message}`);
    }
  };

  const selectedNode = nodes.find((n) => n.id === selectedNodeId) || null;

  const defaultTemplateIds = [
    "general_causal_48m",
    "mini_gpt_15m",
    "bert_encoder_25m",
    "conv1d_network_4m",
    "deep_mlp_5m",
    "hybrid_cnn_transformer_20m",
  ];
  const isCustomModel = !defaultTemplateIds.includes(globalConfig.id);

  // Grouped list of registered models
  const userCustomNetworks = registeredNetworks.filter((n) => !defaultTemplateIds.includes(n.id));
  const baseTemplates = templates.length > 0 ? templates : registeredNetworks.filter((n) => defaultTemplateIds.includes(n.id));

  return (
    <div className="h-[calc(100vh-7.5rem)] flex flex-col space-y-3">
      {/* Workspace Area: Palette + Graph Canvas + Inspector */}
      <div className="flex-1 flex gap-3 min-h-0">
        {/* Left Palette */}
        <ComponentPalette
          catalog={componentCatalog}
          loading={catalogLoading}
          error={catalogError}
          onRetry={loadComponentCatalog}
          onAddNode={handleAddPaletteNode}
          onPreview={(item) => api.previewNetworkComponent(item.id, item.defaultConfig)}
          mode={studioMode}
          onModeChange={handleStudioModeChange}
        />

        {/* Center Canvas */}
        <div
          ref={canvasRef}
          className="flex-1 h-full min-h-[450px] bg-[#171717] rounded-lg overflow-hidden relative border border-[#333333]"
        >
          <ReactFlowProvider>
            <ReactFlow
              nodes={nodes.map((n) => ({
                ...n,
                data: {
                  ...n.data,
                  onShowInfo: setInfoModalLayer,
                },
              }))}
              edges={edges}
              onInit={(instance) => {
                flowRef.current = instance;
              }}
              onNodesChange={onNodesChange}
              onEdgesChange={onEdgesChange}
              onConnect={onConnect}
              onNodeClick={onNodeClick}
              onPaneClick={onPaneClick}
              onNodesDelete={(deleted) => {
                deleted.forEach((n) => handleDeleteNode(n.id));
              }}
              deleteKeyCode={["Delete", "Backspace"]}
              nodeTypes={nodeTypes}
              fitView
            >
              <Background
                variant={BackgroundVariant.Dots}
                gap={24}
                size={1}
                color="rgba(255, 255, 255, 0.05)"
              />
              <Controls className="!bg-[#202020] !border-[#333333] !rounded !text-[#A3A3A3]" />
              <MiniMap
                nodeColor="#737373"
                maskColor="rgba(20, 20, 20, 0.85)"
                className="!bg-[#202020] !border !border-[#333333] !rounded"
              />
            </ReactFlow>
          </ReactFlowProvider>

          {/* Canvas Floating Top Info & Model Switcher Toolbar */}
          <div className="absolute top-2.5 left-2.5 right-2.5 flex flex-wrap items-center justify-between gap-2 pointer-events-none z-10">
            {/* Left: Active Model Switcher */}
            <div className="flex items-center gap-2 pointer-events-auto">
              <div className="flex items-center gap-1.5 px-2.5 py-1 rounded bg-[#202020]/95 border border-[#333333] shadow-sm">
                <span className="text-[10px] text-[#737373] uppercase font-mono">MODEL:</span>
                <div className="relative flex items-center">
                  <select
                    value={globalConfig.id}
                    onChange={(e) => handleLoadNetwork(e.target.value)}
                    className="bg-transparent text-[#F2F2F2] font-medium text-xs font-mono pr-4 focus:outline-none cursor-pointer appearance-none"
                  >
                    {userCustomNetworks.length > 0 && (
                      <optgroup label="Custom Models">
                        {userCustomNetworks.map((m) => (
                          <option key={m.id} value={m.id} className="bg-[#202020] text-[#F2F2F2]">
                            {m.name} ({formatParamCount(m.total_parameters || 0)})
                          </option>
                        ))}
                      </optgroup>
                    )}
                    <optgroup label="Templates">
                      {baseTemplates.map((t) => (
                        <option key={t.id} value={t.id} className="bg-[#202020] text-[#F2F2F2]">
                          {t.name}
                        </option>
                      ))}
                    </optgroup>
                  </select>
                  <ChevronDown className="w-3 h-3 text-[#737373] absolute right-0 pointer-events-none" />
                </div>
              </div>

              {isCustomModel ? (
                <span className="px-1.5 py-0.5 rounded bg-[#262626] border border-[#333333] text-[#A3A3A3] text-[10px] font-mono">
                  Custom
                </span>
              ) : (
                <span className="px-1.5 py-0.5 rounded bg-[#1B1B1B] border border-[#262626] text-[#737373] text-[10px] font-mono">
                  Template
                </span>
              )}

              {statusMessage && (
                <span className="px-2 py-0.5 rounded bg-[#262626] border border-[#333333] font-mono text-xs text-[#F2F2F2]">
                  {statusMessage}
                </span>
              )}
              {errorMessage && (
                <span
                  role="alert"
                  className="px-2 py-0.5 rounded bg-rose-950/40 border border-rose-800/70 font-mono text-xs text-rose-200 max-w-xl truncate"
                  title={errorMessage}
                >
                  {errorMessage}
                </span>
              )}
            </div>

            {/* Right: Quick Action Buttons */}
            <div className="flex items-center gap-1.5 pointer-events-auto">
              {selectedNodeId && (
                <>
                  <button
                    type="button"
                    onClick={handleDuplicateSelectedNode}
                    className="btn btn-secondary btn-sm flex items-center gap-1"
                    title="Duplicate selected block (Ctrl+D)"
                  >
                    <Copy className="w-3 h-3" />
                    <span className="hidden sm:inline">Duplicate</span>
                    <span className="text-[9px] px-1 py-0.2 rounded bg-[#303030] text-[#A3A3A3] font-mono">^D</span>
                  </button>

                  <button
                    type="button"
                    onClick={() => handleDeleteNode(selectedNodeId)}
                    className="btn btn-sm bg-[#262626] border border-[#333333] hover:border-[#f87171]/50 text-[#f87171] flex items-center gap-1"
                    title="Delete selected block (Del / Backspace)"
                  >
                    <Trash2 className="w-3 h-3" />
                    <span className="hidden sm:inline">Delete</span>
                    <span className="text-[9px] px-1 py-0.2 rounded bg-[#303030] text-[#f87171] font-mono">Del</span>
                  </button>
                </>
              )}

              <button
                type="button"
                onClick={() => setShowFoundationModal(true)}
                className="btn btn-secondary btn-sm flex items-center gap-1"
                title="Explore and 1-Click Import Open-Weights Foundation Models"
              >
                <Sparkles className="w-3 h-3 text-[#D4D4D4]" />
                <span className="hidden sm:inline">Foundation Models</span>
              </button>

              <button
                type="button"
                onClick={() => setShowBlueprintGuide((prev) => !prev)}
                className={cn(
                  "btn btn-sm",
                  showBlueprintGuide ? "btn-primary" : "btn-secondary"
                )}
                title="Toggle Architecture Blueprint & Layer Order Guide"
              >
                <Lightbulb className="w-3 h-3" />
                <span className="hidden sm:inline">Guide</span>
                <span className="text-[10px] opacity-75">
                  {placedStagesCount}/5
                </span>
              </button>

              <button
                type="button"
                onClick={handleSaveNetwork}
                disabled={isSaving}
                className="btn btn-primary btn-sm flex items-center gap-1"
                title="Save current model configuration and layers"
              >
                <Save className="w-3 h-3" />
                <span>{isSaving ? "Saving..." : isCustomModel ? "Save Changes" : "Save Model"}</span>
              </button>

              <button
                type="button"
                onClick={handleCreateScratch}
                className="btn btn-secondary btn-sm flex items-center gap-1"
                title="Start a new architecture on a blank canvas"
              >
                <Plus className="w-3 h-3" />
                <span className="hidden sm:inline">New</span>
              </button>

              {nodes.length > 0 && (
                <button
                  type="button"
                  onClick={() => {
                    setNodes([]);
                    setEdges([]);
                    setSelectedNodeId(null);
                  }}
                  className="btn btn-ghost btn-sm text-[#737373] hover:text-[#f87171]"
                  title="Clear canvas"
                >
                  <Trash2 className="w-3 h-3" />
                  <span>Clear</span>
                </button>
              )}
            </div>
          </div>

          {/* Floating Shadow Architecture Blueprint Guide (When canvas has nodes) */}
          {showBlueprintGuide && nodes.length > 0 && (
            <div className="absolute top-12 right-3 z-20 w-80 max-h-[calc(100%-60px)] overflow-y-auto bg-[#202020] p-3 rounded-lg border border-[#333333] shadow-xl space-y-2.5 font-mono text-xs">
              <div className="flex items-center justify-between pb-1.5 border-b border-[#262626]">
                <div className="flex items-center gap-1.5">
                  <Lightbulb className="w-3.5 h-3.5 text-[#737373]" />
                  <span className="font-semibold text-[#F2F2F2] uppercase text-[11px]">
                    Blueprint Flow
                  </span>
                </div>
                <div className="flex items-center gap-1.5">
                  <span className="text-[10px] px-1.5 py-0.2 rounded bg-[#1B1B1B] text-[#A3A3A3]">
                    {placedStagesCount}/5 Stages
                  </span>
                  <button
                    onClick={() => setShowBlueprintGuide(false)}
                    className="p-1 rounded text-[#737373] hover:text-[#F2F2F2]"
                  >
                    <X className="w-3 h-3" />
                  </button>
                </div>
              </div>

              <p className="text-[10px] text-[#737373] leading-relaxed">
                Standard autoregressive LLM layer execution flow:
              </p>

              <div className="space-y-1">
                {blueprintStatus.map((stage, idx) => (
                  <React.Fragment key={stage.step}>
                    <div
                      className={cn(
                        "p-2 rounded border text-[11px] transition-colors",
                        stage.placed
                          ? "bg-[#1B1B1B] border-[#262626]"
                          : "bg-[#202020] border-dashed border-[#404040]"
                      )}
                    >
                      <div className="flex items-center justify-between gap-1 mb-0.5">
                        <div className="flex items-center gap-1.5 font-medium">
                          <span className="text-[#737373] text-[10px]">#{stage.step}</span>
                          <span className="text-[#F2F2F2]">{stage.name}</span>
                        </div>
                        {stage.placed ? (
                          <span className="text-[9px] px-1 py-0.2 rounded bg-[#262626] text-[#4ade80] flex items-center gap-0.5">
                            <Check className="w-2.5 h-2.5" /> Placed
                          </span>
                        ) : (
                          <button
                            type="button"
                            onClick={() => handlePlaceBlueprintStage(stage.step)}
                            className="text-[9px] px-1.5 py-0.2 rounded bg-[#262626] hover:bg-[#333333] text-[#D4D4D4] border border-[#333333]"
                          >
                            + Insert
                          </button>
                        )}
                      </div>
                      <div className="text-[9px] text-[#525252] mb-0.5 font-mono">
                        {stage.shape(globalConfig.d_model || 512, globalConfig.vocab_size || 12288)}
                      </div>
                      <div className="text-[10px] text-[#737373] leading-tight">
                        {stage.description}
                      </div>
                    </div>

                    {idx < blueprintStatus.length - 1 && (
                      <div className="flex justify-center -my-0.5 text-[#404040]">
                        <ArrowDown className="w-2.5 h-2.5" />
                      </div>
                    )}
                  </React.Fragment>
                ))}
              </div>

              <div className="pt-1.5 border-t border-[#262626]">
                <button
                  type="button"
                  onClick={handleAutoPlaceRecommendedPipeline}
                  className="btn btn-secondary btn-sm w-full"
                >
                  <Sparkles className="w-3 h-3 text-[#A3A3A3]" /> Align Recommended Flow
                </button>
              </div>
            </div>
          )}

          {/* Empty Canvas Overlay */}
          {nodes.length === 0 && (
            <div className="absolute inset-0 flex items-center justify-center pointer-events-none p-6 z-10 overflow-y-auto">
              <div className="max-w-md w-full bg-[#202020] border border-[#333333] rounded-lg p-5 pointer-events-auto shadow-xl space-y-3 font-mono">
                <div className="flex items-center justify-between pb-2 border-b border-[#262626]">
                  <div className="flex items-center gap-2">
                    <Layers className="w-4 h-4 text-[#737373]" />
                    <h3 className="text-xs font-semibold text-[#F2F2F2] uppercase">
                      Architecture Blueprint
                    </h3>
                  </div>
                  <button
                    type="button"
                    onClick={handleAutoPlaceRecommendedPipeline}
                    className="btn btn-primary btn-sm flex items-center gap-1"
                  >
                    <Sparkles className="w-3 h-3" /> Place Full Flow
                  </button>
                </div>

                {/* 5-Stage Shadow Flow in Order */}
                <div className="space-y-1.5">
                  {blueprintStatus.map((stage, idx) => (
                    <React.Fragment key={stage.step}>
                      <div className="p-2 rounded bg-[#1B1B1B] border border-[#262626] flex items-center justify-between gap-2 text-xs">
                        <div className="flex items-center gap-2 min-w-0">
                          <span className="w-4 h-4 rounded-full bg-[#262626] text-[#A3A3A3] text-[9px] flex items-center justify-center shrink-0">
                            {stage.step}
                          </span>
                          <div className="min-w-0">
                            <span className="font-medium text-[#F2F2F2] truncate block">{stage.name}</span>
                            <span className="text-[10px] text-[#737373] truncate block">{stage.description}</span>
                          </div>
                        </div>

                        <button
                          type="button"
                          onClick={() => handlePlaceBlueprintStage(stage.step)}
                          className="btn btn-secondary btn-sm px-2 text-[10px] shrink-0"
                        >
                          + Place
                        </button>
                      </div>

                      {idx < blueprintStatus.length - 1 && (
                        <div className="flex justify-center -my-0.5 text-[#333333]">
                          <ArrowDown className="w-2.5 h-2.5" />
                        </div>
                      )}
                    </React.Fragment>
                  ))}
                </div>

                <div className="p-2 rounded bg-[#1B1B1B] border border-[#262626] flex items-center justify-between text-[10px] text-[#737373]">
                  <span>d_model: <strong className="text-[#F2F2F2]">{globalConfig.d_model || 512}</strong> | vocab: <strong className="text-[#F2F2F2]">{globalConfig.vocab_size || 12288}</strong></span>
                  <span>Syncs automatically across layers</span>
                </div>
              </div>
            </div>
          )}
        </div>

        {/* Right Inspector */}
        <ConfigInspector
          selectedNode={selectedNode}
          componentCatalog={componentCatalog}
          onUpdateNodeConfig={handleUpdateNodeConfig}
          onRenameNode={handleRenameNode}
          onUpdateNodeStats={handleUpdateNodeStats}
          onChangeNodeStages={handleUpdateNodeStages}
          onChangeNodeOptions={handleUpdateNodeOptions}
          onDeleteNode={handleDeleteNode}
          globalConfig={globalConfig}
          onUpdateGlobalConfig={handleUpdateGlobalConfig}
 onApplyBudgetPlan={handleApplyBudgetPlan}
          onSaveNetwork={handleSaveNetwork}
          onCloneNetwork={openCloneDialog}
          onLoadTemplate={handleLoadNetwork}
          onNewScratch={handleCreateScratch}
          onDeleteNetwork={() => setConfirmDeleteNet(true)}
          onShowInfo={setInfoModalLayer}
          hardwareVramGb={hardwareVramGb}
          templates={templates}
          registeredNetworks={registeredNetworks}
          isSaving={isSaving}
        />
      </div>

      {/* Bottom Console: Architecture Metrics & Validation */}
      <div className="h-20 panel bg-[#202020] border-[#333333] rounded-lg p-2.5 flex items-center justify-between gap-6 shrink-0 font-mono text-xs select-none">
        {/* Left: Parameter Calculations */}
        <div className="flex items-center gap-5">
          <div className="space-y-0.5">
            <span className="text-[10px] text-[#737373] uppercase font-medium">
              Parameters
            </span>
            <div className="text-base font-semibold font-mono-num text-[#F2F2F2]">
              {formatParamCount(estimation?.parameters?.total_params || 48531968)}{" "}
              <span className="text-[10px] text-[#737373] font-normal">
                ({(estimation?.parameters?.total_params || 48531968).toLocaleString()})
              </span>
            </div>
            <span className="text-[10px] text-[#525252]">
              Trainable: {formatParamCount(estimation?.parameters?.trainable_params || 48531968)}
            </span>
          </div>

          <div className="h-8 w-px bg-[#262626]" />

          {/* Memory Estimations */}
          <div className="space-y-0.5">
            <span className="text-[10px] text-[#737373] uppercase font-medium flex items-center gap-1">
              <HardDrive className="w-3 h-3 text-[#737373]" /> Training VRAM
            </span>
            <div className="text-base font-semibold font-mono-num text-[#F2F2F2]">
              {estimation?.memory?.total_training_vram_mb
                ? `${Math.round(estimation.memory.total_training_vram_mb)} MB`
                : "2,630 MB"}
            </div>
            <span className="text-[10px] text-[#525252]">
              Weights: {estimation?.memory?.model_weights_mb || 97} MB | Opt: {estimation?.memory?.optimizer_states_mb || 388} MB
            </span>
          </div>

          <div className="h-8 w-px bg-[#262626]" />

          {/* Hardware Compatibility */}
          <div className="space-y-0.5">
            <span className="text-[10px] text-[#737373] uppercase font-medium">
              Hardware
            </span>
            <div>
              {estimation?.memory?.safety_status === "SAFE" ? (
                <span className="px-1.5 py-0.2 rounded bg-[rgba(74,222,128,0.08)] border border-[rgba(74,222,128,0.25)] text-[#4ade80] text-[10px] font-medium">
                  Fits Budget ({estimation?.memory?.hardware_target || "detected GPU"})
                </span>
              ) : estimation?.memory?.safety_status === "UNKNOWN" ? (
                <span className="px-1.5 py-0.2 rounded bg-[rgba(163,163,163,0.08)] border border-[rgba(163,163,163,0.25)] text-[#A3A3A3] text-[10px] font-medium">
                  VRAM budget unknown
                </span>
              ) : estimation?.memory?.safety_status === "TIGHT" ? (
                <span className="px-1.5 py-0.2 rounded bg-[rgba(250,204,21,0.08)] border border-[rgba(250,204,21,0.25)] text-[#facc15] text-[10px] font-medium">
                  Tight Margin
                </span>
              ) : (
                <span className="px-1.5 py-0.2 rounded bg-[rgba(248,113,113,0.08)] border border-[rgba(248,113,113,0.25)] text-[#f87171] text-[10px] font-medium">
                  Exceeds Budget
                </span>
              )}
            </div>
            <span className="text-[10px] text-[#525252]">
              Batch 4 | Seq 256 | BF16
              {estimation?.memory?.budget_gb ? ` | Budget ${estimation.memory.budget_gb} GB` : ""}
            </span>
          </div>
        </div>

        {/* Right: Validation status & deploy */}
        <div className="flex items-center gap-3">
          <div className="text-right">
            <div className="flex items-center justify-end gap-1 font-medium">
              {validation.valid ? (
                validation.warnings.length > 0 ? (
                  <>
                    <AlertTriangle className="w-3.5 h-3.5 text-[#fbbf24]" />
                    <span className="text-[#fbbf24] text-xs">Validated with warnings</span>
                  </>
                ) : (
                  <>
                    <CheckCircle2 className="w-3.5 h-3.5 text-[#4ade80]" />
                    <span className="text-[#4ade80] text-xs">Validated</span>
                  </>
                )
              ) : (
                <>
                  <AlertTriangle className="w-3.5 h-3.5 text-[#f87171]" />
                  <span className="text-[#f87171] text-xs">Issues Found</span>
                </>
              )}
            </div>
            <p className="text-[10px] text-[#737373] truncate max-w-xs">
              {(validation?.issues && validation.issues.length > 0)
                ? validation.issues[0]
                : validation?.warnings && validation.warnings.length > 0
                ? validation.warnings[0]
                : "Ready for model instantiation."}
            </p>
          </div>

          <button
            type="button"
            disabled={isSaving}
            onClick={async () => {
              if (!validation.valid) {
                reportStudioError("Fix the validation issues before deploying.");
                return;
              }
              // Deploy used to be a plain link: the canvas could be edited and
              // deployed without ever being saved, so training ran the previous
              // definition. Save first and only navigate on success.
              const saved = await handleSaveNetwork();
              if (!saved) return;
              window.location.href = "/training?network=" + encodeURIComponent(globalConfig.id);
            }}
            className="btn btn-primary btn-sm flex items-center gap-1.5 shrink-0"
          >
            <Play className="w-3 h-3 fill-current" /> Deploy to Training
          </button>
        </div>
      </div>

      {/* Educational Layer Documentation Modal */}
      <LayerInfoModal
        isOpen={!!infoModalLayer}
        layerType={infoModalLayer}
        onClose={() => setInfoModalLayer(null)}
      />

      {/* Confirm Network Deletion Dialog */}
      <ConfirmDialog
        isOpen={confirmDeleteNet}
        title="DELETE ARCHITECTURE"
        message={`Are you sure you want to delete '${globalConfig.name}' (${globalConfig.id}) from the registry? Default templates cannot be deleted.`}
        confirmLabel="DELETE ARCHITECTURE"
        cancelLabel="CANCEL"
        variant="danger"
        onConfirm={handleDeleteNetwork}
        onCancel={() => setConfirmDeleteNet(false)}
      />

      {/* Open-Weights Foundation Models Modal */}
      {showFoundationModal && (
        <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/60 backdrop-blur-xs">
          <div className="bg-[#1B1B1B] border border-[#333333] rounded-lg max-w-3xl w-full p-5 space-y-4 shadow-xl">
            <div className="flex items-center justify-between border-b border-[#262626] pb-3">
              <div className="flex items-center gap-2">
                <Sparkles className="w-4 h-4 text-[#D4D4D4]" />
                <h2 className="text-sm font-semibold uppercase tracking-wider text-[#F2F2F2]">
                  Foundation Models Ecosystem
                </h2>
              </div>
              <button
                type="button"
                onClick={() => setShowFoundationModal(false)}
                className="text-[#737373] hover:text-[#F2F2F2] p-1"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <p className="text-xs text-[#A3A3A3]">
              1-Click import modern open-weights foundation models from Hugging Face into your local Studio Registry. Configs are inspected remotely with zero download overhead until training begins.
            </p>

            {/* Presets Grid */}
            <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5 max-h-[360px] overflow-y-auto pr-1">
              {foundationPresets.map((preset) => (
                <div
                  key={preset.id}
                  className="p-3 rounded bg-[#202020] border border-[#262626] hover:border-[#333333] transition-colors flex flex-col justify-between space-y-2"
                >
                  <div className="space-y-1">
                    <div className="flex items-center justify-between">
                      <span className="text-xs font-semibold text-[#F2F2F2]">{preset.name}</span>
                      <span className="text-[10px] px-1.5 py-0.5 rounded bg-[#262626] text-[#A3A3A3] font-mono">
                        {preset.params_str}
                      </span>
                    </div>
                    <p className="text-[10px] text-[#737373] font-mono truncate">{preset.hf_repo_id}</p>
                    <div className="flex items-center gap-2 text-[10px] text-[#525252]">
                      <span>Family: {preset.family}</span>
                      <span>•</span>
                      <span>VRAM: ~{preset.recommended_vram_gb} GB</span>
                      <span>•</span>
                      <span>Task: {preset.default_task}</span>
                    </div>
                  </div>

                  <button
                    type="button"
                    disabled={isImporting}
                    onClick={() => handleImportFoundationModel(preset.hf_repo_id, preset.name, preset.default_task)}
                    className="btn btn-secondary btn-sm w-full flex items-center justify-center gap-1.5 text-xs"
                  >
                    <Sparkles className="w-3 h-3 text-[#D4D4D4]" />
                    <span>{isImporting ? "Importing Config..." : "Import into Studio"}</span>
                  </button>
                </div>
              ))}
            </div>

            {/* Custom HF Repo Input */}
            <div className="pt-2 border-t border-[#262626] space-y-2">
              <label className="text-[10px] uppercase text-[#737373] font-mono">
                Import Any Hugging Face Hub Model
              </label>
              <div className="flex items-center gap-2">
                <input
                  type="text"
                  placeholder="e.g. mistralai/Mistral-7B-v0.1 or Qwen/Qwen2.5-3B"
                  value={customHfRepo}
                  onChange={(e) => setCustomHfRepo(e.target.value)}
                  disabled={isImporting}
                  className="input flex-1 text-xs font-mono"
                />
                <button
                  type="button"
                  disabled={!customHfRepo.trim() || isImporting}
                  onClick={() => handleImportFoundationModel(customHfRepo.trim())}
                  className="btn btn-primary btn-sm shrink-0"
                >
                  {isImporting ? "Inspecting..." : "Import Repo"}
                </button>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Clone Network Dialog */}
      {cloneDialogName !== null && (
        <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/60 backdrop-blur-xs">
          <div
            role="dialog"
            aria-modal="true"
            aria-labelledby="clone-network-title"
            className="bg-[#1B1B1B] border border-[#333333] rounded-lg max-w-md w-full p-4 space-y-3 shadow-xl"
          >
            <h2 id="clone-network-title" className="text-xs font-semibold uppercase tracking-wider text-[#F2F2F2]">
              Clone architecture
            </h2>
            <label htmlFor="clone-network-name" className="text-[10px] uppercase text-[#A3A3A3] block">
              New network name
            </label>
            <input
              id="clone-network-name"
              autoFocus
              value={cloneDialogName}
              onChange={(event) => setCloneDialogName(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === "Escape") setCloneDialogName(null);
                if (event.key === "Enter") void handleCloneNetwork();
              }}
              className="input w-full text-xs"
            />
            <div className="flex justify-end gap-2 pt-1">
              <button type="button" className="btn btn-ghost btn-sm" onClick={() => setCloneDialogName(null)}>
                Cancel
              </button>
              <button
                type="button"
                className="btn btn-primary btn-sm"
                disabled={!cloneDialogName.trim()}
                onClick={() => void handleCloneNetwork()}
              >
                Clone
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Remote-code approval dialog (replaces blocked window.confirm) */}
      {remoteCodePrompt && (
        <div className="fixed inset-0 z-[60] flex items-center justify-center p-4 bg-black/70 backdrop-blur-xs">
          <div
            role="alertdialog"
            aria-modal="true"
            aria-labelledby="remote-code-title"
            className="bg-[#1B1B1B] border border-amber-700/70 rounded-lg max-w-lg w-full p-4 space-y-3 shadow-xl"
          >
            <div className="flex items-center gap-2 text-amber-300">
              <AlertTriangle className="w-4 h-4" />
              <h2 id="remote-code-title" className="text-xs font-semibold uppercase tracking-wider">
                Remote code requires approval
              </h2>
            </div>
            <p className="text-[11px] text-[#D4D4D4] leading-relaxed">
              <span className="font-mono text-[#F2F2F2]">{remoteCodePrompt.repoId}</span> ships custom Python
              that will run with NeuralFoundry&apos;s privileges. Only continue if you trust the publisher and
              have reviewed the code.
            </p>
            <div className="flex justify-end gap-2">
              <button type="button" className="btn btn-ghost btn-sm" onClick={() => setRemoteCodePrompt(null)}>
                Cancel import
              </button>
              <button
                type="button"
                className="btn btn-primary btn-sm"
                onClick={() => {
                  const pending = remoteCodePrompt;
                  setRemoteCodePrompt(null);
                  void handleImportFoundationModel(
                    pending.repoId,
                    pending.modelName,
                    pending.task,
                    true,
                  );
                }}
              >
                Import with remote code
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};

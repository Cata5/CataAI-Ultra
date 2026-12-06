// @vitest-environment jsdom

import React from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import type {
  NetworkComponent,
  NetworkComponentCatalog,
} from "@/types/api";

const { previewMock } = vi.hoisted(() => ({
  previewMock: vi.fn(),
}));

vi.mock("@/services/api", () => ({
  api: {
    previewNetworkComponent: previewMock,
  },
}));

import { ConfigInspector } from "./ConfigInspector";

afterEach(cleanup);
beforeEach(() => {
  previewMock.mockReset();
  localStorage.clear();
});

function component(overrides: Partial<NetworkComponent> & Pick<NetworkComponent, "id" | "name" | "level" | "level_label" | "category">): NetworkComponent {
  return {
    icon: "Box",
    description: "A test component.",
    input_contract: "[B, S, D]",
    output_contract: "[B, S, D]",
    default_config: { d_model: 32, causal: true, activation: "gelu" },
    config_schema: [
      { key: "d_model", label: "Model width", type: "int", default: 32, min: 1, max: 4096, description: "Width of every token state." },
      { key: "causal", label: "Causal mask", type: "bool", default: true, description: "Prevent future-token attention." },
      { key: "activation", label: "Activation", type: "str", default: "gelu", options: ["gelu", "silu"], description: "Pointwise nonlinearity." },
    ],
    validation: [],
    parameter_formula: "attention + ffn",
    pytorch_reference: "test",
    factory: "gpt_block",
    children: [{ component_id: "qkv_projection", role: "query/key/value" }],
    expandable: true,
    has_parameters: true,
    serialization: {},
    training: true,
    inference: true,
    dtypes: ["float32"],
    devices: ["cpu"],
    dependencies: [],
    optional_dependencies: [],
    tags: ["transformer"],
    notes: "",
    internal_options: {},
    legacy_layer_types: [],
    available: true,
    ...overrides,
  };
}

const GPT_BLOCK = component({
  id: "gpt_block",
  name: "GPT Decoder Block",
  level: "architecture",
  level_label: "Architecture Block",
  category: "architecture_blocks",
  description: "Pre-norm causal transformer block.",
});

const QKV = component({
  id: "qkv_projection",
  name: "Q/K/V Projection",
  level: "layer",
  level_label: "Layer",
  category: "attention",
});

const CATALOG: NetworkComponentCatalog = {
  version: "test",
  categories: [],
  components: [GPT_BLOCK, QKV],
  counts: { total: 2, layer: 1, module: 0, architecture: 1 },
  levels: [],
  legacy_layer_types: {},
  optional_dependencies: {},
  unavailable: [],
};

const GLOBAL_CONFIG = {
  id: "test",
  name: "Test",
  task_type: "causal_lm",
  architecture_type: "decoder_only",
  vocab_size: 128,
  d_model: 32,
  n_layers: 2,
  n_q: 4,
  n_kv: 2,
  d_h: 8,
  d_ff: 64,
  kernel_size: 3,
  conv_kernel_size: 3,
  tied_embeddings: true,
};

function selectedNode(overrides: Record<string, any> = {}) {
  return {
    id: "node-1",
    data: {
      label: "Decoder block",
      layerType: "GPTBlock",
      componentId: "gpt_block",
      config: { d_model: 32, causal: true, activation: "gelu" },
      ...overrides,
    },
  };
}

function renderInspector(
  overrides: Record<string, any> = {},
  options: { onChangeNodeOptions?: (nodeId: string, opts: any) => void } = {},
) {
  const onUpdateNodeConfig = vi.fn();
  const onRenameNode = vi.fn();
  const onUpdateNodeStats = vi.fn();
  const onDeleteNode = vi.fn();
  const onChangeNodeStages = vi.fn();
  const onUpdateGlobalConfig = vi.fn();
  const view = render(
    <ConfigInspector
      selectedNode={selectedNode(overrides)}
      componentCatalog={CATALOG}
      onUpdateNodeConfig={onUpdateNodeConfig}
      onRenameNode={onRenameNode}
      onUpdateNodeStats={onUpdateNodeStats}
      onDeleteNode={onDeleteNode}
      onChangeNodeStages={onChangeNodeStages}
      onChangeNodeOptions={options.onChangeNodeOptions}
      globalConfig={GLOBAL_CONFIG}
      onUpdateGlobalConfig={onUpdateGlobalConfig}
      onSaveNetwork={vi.fn()}
      onCloneNetwork={vi.fn()}
      onLoadTemplate={vi.fn()}
      templates={[]}
    />,
  );
  return {
    ...view,
    onUpdateNodeConfig,
    onRenameNode,
    onUpdateNodeStats,
    onDeleteNode,
    onChangeNodeStages,
    onUpdateGlobalConfig,
  };
}

describe("ConfigInspector registry fields", () => {
  it("renders registry metadata, tensor contracts and internal layers", () => {
    renderInspector();
    expect(screen.getAllByText("GPT Decoder Block").length).toBeGreaterThanOrEqual(2);
    expect(screen.getByText("Architecture Block")).toBeInTheDocument();
    expect(screen.getAllByText("[B, S, D]").length).toBeGreaterThanOrEqual(2);
    expect(screen.getByText("Q/K/V Projection")).toBeInTheDocument();
    expect(screen.getByText("query/key/value")).toBeInTheDocument();
    expect(screen.getByText("attention + ffn")).toBeInTheDocument();
  });

  it("edits typed fields and reset restores catalog defaults", () => {
    const { onUpdateNodeConfig } = renderInspector();
    const width = screen.getByLabelText("Model width");
    fireEvent.change(width, { target: { value: "64" } });
    fireEvent.blur(width);
    expect(onUpdateNodeConfig).toHaveBeenCalledWith("node-1", {
      d_model: 64,
      causal: true,
      activation: "gelu",
    });

    fireEvent.click(screen.getByRole("button", { name: "Reset to catalog defaults" }));
    expect(onUpdateNodeConfig).toHaveBeenCalledWith("node-1", {
      d_model: 32,
      causal: true,
      activation: "gelu",
    });
  });

  it("validates and reports the exact parameter count", async () => {
    previewMock.mockResolvedValue({
      component_id: "gpt_block",
      valid: true,
      errors: [],
      normalized_config: { d_model: 32, causal: true, activation: "gelu" },
      parameter_count: 3072,
      parameter_breakdown: { attention: 2048, ffn: 1024 },
      input_contract: "[B, S, D]",
      output_contract: "[B, S, D]",
      children: GPT_BLOCK.children,
      pytorch_reference: "test",
    });
    const { onUpdateNodeStats } = renderInspector();
    fireEvent.click(screen.getByRole("button", { name: /Validate & count exact parameters/i }));
    await waitFor(() => expect(previewMock).toHaveBeenCalledWith("gpt_block", {
      d_model: 32,
      causal: true,
      activation: "gelu",
    }));
    expect(await screen.findByText("Valid")).toBeInTheDocument();
    expect(screen.getByText("attention")).toBeInTheDocument();
    expect(screen.getByText("ffn")).toBeInTheDocument();
    expect(onUpdateNodeStats).toHaveBeenCalledWith("node-1", {
      params: 3072,
      isValid: true,
      previewErrors: [],
    });
  });

  it("surfaces backend validation errors and marks the node invalid", async () => {
    previewMock.mockResolvedValue({
      component_id: "gpt_block",
      valid: false,
      errors: ["Model width must be divisible by heads."],
      normalized_config: { d_model: 33, causal: true, activation: "gelu" },
      parameter_count: 0,
      parameter_breakdown: {},
    });
    const { onUpdateNodeStats } = renderInspector({
      config: { d_model: 33, causal: true, activation: "gelu" },
    });
    fireEvent.click(screen.getByRole("button", { name: /Validate & count exact parameters/i }));
    expect(await screen.findByText("Model width must be divisible by heads.")).toBeInTheDocument();
    expect(onUpdateNodeStats).toHaveBeenCalledWith("node-1", {
      isValid: false,
      previewErrors: ["Model width must be divisible by heads."],
    });
    expect(screen.queryByText("Valid")).not.toBeInTheDocument();
  });

  it("offers the parameter formula and exact validation on every node", () => {
    renderInspector();
    expect(screen.getByText("PARAMETER FORMULA")).toBeInTheDocument();
    expect(
      screen.getByRole("button", { name: /Validate & count exact parameters/i }),
    ).toBeInTheDocument();
    expect(screen.getByLabelText("Model width")).toBeInTheDocument();
    expect(screen.getByLabelText("Causal mask")).toBeInTheDocument();
    expect(screen.getByLabelText("Activation")).toBeInTheDocument();
  });

  it("renders every schema field, not only the first few", () => {
    const wide = component({
      id: "wide_block",
      name: "Wide Block",
      level: "architecture",
      level_label: "Architecture Block",
      category: "architecture_blocks",
      config_schema: [
        { key: "d_model", label: "Model width", type: "int", default: 32, min: 1, max: 4096, description: "Width." },
        { key: "n_heads", label: "Heads", type: "int", default: 4, min: 1, max: 64, description: "Heads." },
        { key: "eps", label: "Epsilon", type: "float", default: 1e-6, min: 0, max: 1, description: "Eps." },
        { key: "bias", label: "Bias", type: "bool", default: false, description: "Bias." },
        { key: "rope_theta", label: "RoPE theta", type: "float", default: 10000, min: 1, max: 1e7, description: "Theta." },
        { key: "window", label: "Window", type: "int", default: 0, min: 0, max: 4096, description: "Window." },
      ],
    });
    render(
      <ConfigInspector
        selectedNode={selectedNode({ componentId: "wide_block", config: {} })}
        componentCatalog={{ ...CATALOG, components: [wide] }}
        onUpdateNodeConfig={vi.fn()}
        onDeleteNode={vi.fn()}
        globalConfig={GLOBAL_CONFIG}
        onUpdateGlobalConfig={vi.fn()}
        onSaveNetwork={vi.fn()}
        onCloneNetwork={vi.fn()}
        onLoadTemplate={vi.fn()}
        templates={[]}
      />,
    );
    expect(screen.getByText("6 fields")).toBeInTheDocument();
    expect(screen.queryByText(/unlock in Advanced mode/)).not.toBeInTheDocument();
    expect(screen.getByLabelText("RoPE theta")).toBeInTheDocument();
    expect(screen.getByLabelText("Window")).toBeInTheDocument();
  });

  it("falls back to a raw config editor for nodes outside the registry", () => {
    renderInspector({ componentId: undefined, layerType: "MysteryBlock", config: { depth: 3, enabled: true } });
    expect(screen.getByText("MysteryBlock")).toBeInTheDocument();
    expect(screen.getByText("depth")).toBeInTheDocument();
    expect(screen.getByText("enabled")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Reset to catalog defaults" })).not.toBeInTheDocument();
  });

});

describe("ConfigInspector composed stages", () => {
  const STAGE_CATALOG: NetworkComponentCatalog = {
    ...CATALOG,
    components: [
      GPT_BLOCK,
      QKV,
      { ...QKV, id: "rmsnorm", name: "RMSNorm", stage_composable: true },
      { ...QKV, id: "dropout", name: "Dropout", stage_composable: true, default_config: { p: 0.1 } },
    ],
  };

  function renderWithStages(stages: { id: string; config: Record<string, any> }[]) {
    const onChangeNodeStages = vi.fn();
    const onChangeNodeOptions = vi.fn();
    render(
      <ConfigInspector
        selectedNode={selectedNode({ stages })}
        componentCatalog={STAGE_CATALOG}
        onUpdateNodeConfig={vi.fn()}
        onDeleteNode={vi.fn()}
        onChangeNodeStages={onChangeNodeStages}
        globalConfig={GLOBAL_CONFIG}
        onChangeNodeOptions={onChangeNodeOptions}
        onUpdateGlobalConfig={vi.fn()}
        onSaveNetwork={vi.fn()}
        onCloneNetwork={vi.fn()}
        onLoadTemplate={vi.fn()}
        templates={[]}
      />,
    );
    return { onChangeNodeStages, onChangeNodeOptions };
  }

  it("lists stages in order and reorders them", () => {
    const { onChangeNodeStages } = renderWithStages([
      { id: "rmsnorm", config: {} },
      { id: "dropout", config: { p: 0.1 } },
    ]);
    expect(screen.getByLabelText("Composed stages")).toBeInTheDocument();
    expect(screen.getAllByText("RMSNorm").length).toBeGreaterThan(0);
    expect(screen.getAllByText("Dropout").length).toBeGreaterThan(0);

    fireEvent.click(screen.getByRole("button", { name: "Move stage dropout up" }));
    expect(onChangeNodeStages).toHaveBeenCalledWith("node-1", [
      { id: "dropout", config: { p: 0.1 } },
      { id: "rmsnorm", config: {} },
    ]);
  });

  it("removes a stage and adds a picked one with catalog defaults", () => {
    const { onChangeNodeStages } = renderWithStages([{ id: "rmsnorm", config: {} }]);

    fireEvent.click(screen.getByRole("button", { name: "Remove stage rmsnorm" }));
    expect(onChangeNodeStages).toHaveBeenCalledWith("node-1", []);

    fireEvent.change(screen.getByLabelText("Stage component"), { target: { value: "dropout" } });
    fireEvent.click(screen.getByRole("button", { name: "Add" }));
    expect(onChangeNodeStages).toHaveBeenLastCalledWith("node-1", [
      { id: "rmsnorm", config: {} },
      { id: "dropout", config: { p: 0.1 } },
    ]);
  });

  it("edits a stage's own parameters", () => {
    const { onChangeNodeStages } = renderWithStages([{ id: "dropout", config: { p: 0.1 } }]);
    fireEvent.click(screen.getByRole("button", { name: "Edit stage dropout settings" }));

    const panel = screen.getByLabelText("Stage settings dropout");
    const width = within(panel).getByLabelText("Model width");
    fireEvent.change(width, { target: { value: "64" } });
    fireEvent.blur(width);

    expect(onChangeNodeStages).toHaveBeenLastCalledWith("node-1", [
      { id: "dropout", config: { p: 0.1, d_model: 64 } },
    ]);
  });

  it("offers residual control over the chain", () => {
    const { onChangeNodeOptions } = renderWithStages([{ id: "rmsnorm", config: {} }]);
    expect(screen.getByLabelText("Block options")).toBeInTheDocument();
    fireEvent.click(screen.getByLabelText("Residual connection"));
    expect(onChangeNodeOptions).toHaveBeenCalledWith("node-1", { residual: true });
  });
});

// @vitest-environment jsdom

import React from "react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { ComponentPalette, buildPaletteSections } from "./ComponentPalette";
import type {
  NetworkComponent,
  NetworkComponentCatalog,
  NetworkComponentCategory,
} from "@/types/api";

afterEach(cleanup);

function component(overrides: Partial<NetworkComponent> & Pick<NetworkComponent, "id" | "name" | "level" | "level_label" | "category">): NetworkComponent {
  return {
    icon: "Box",
    description: "A test component.",
    input_contract: "[B, S, D]",
    output_contract: "[B, S, D]",
    default_config: { d_model: 512 },
    config_schema: [{ key: "d_model", label: "d_model", type: "int", default: 512, description: "Width" }],
    validation: [],
    parameter_formula: "d_model^2",
    pytorch_reference: "test",
    factory: "test",
    children: [],
    expandable: false,
    has_parameters: true,
    serialization: {},
    training: true,
    inference: true,
    dtypes: ["float32"],
    devices: ["cpu"],
    dependencies: [],
    optional_dependencies: [],
    tags: [],
    notes: "",
    internal_options: {},
    legacy_layer_types: [],
    available: true,
    ...overrides,
  };
}

function category(
  id: string,
  name: string,
  order: number,
  icon: string,
  count: number,
): NetworkComponentCategory {
  return {
    id,
    name,
    icon,
    description: name + " components",
    order,
    count,
    level_counts: { layer: count, module: 0, architecture: 0 },
  };
}

const CATALOG: NetworkComponentCatalog = {
  version: "test",
  categories: [
    category("input_embeddings", "Input & Embeddings", 1, "LogIn", 1),
    category("attention", "Attention", 3, "Orbit", 1),
    category("normalization", "Normalization", 4, "Layers", 1),
    category("architecture_blocks", "Architecture Blocks", 14, "Boxes", 1),
  ],
  components: [
    component({
      id: "token_embedding",
      name: "Token Embedding",
      level: "layer",
      level_label: "Layer",
      category: "input_embeddings",
      legacy_layer_types: ["Embedding"],
      description: "Maps token IDs to dense vectors.",
      tags: ["embedding", "input"],
    } as any),
    component({
      id: "grouped_query_attention",
      name: "Grouped Query Attention",
      level: "layer",
      level_label: "Layer",
      category: "attention",
      legacy_layer_types: ["GQAAttention"],
      description: "Queries attend to grouped key/value heads.",
      tags: ["attention", "gqa"],
      default_config: { d_model: 512, n_heads: 8, n_kv_heads: 2 },
    }),
    component({
      id: "layernorm",
      name: "LayerNorm",
      level: "layer",
      level_label: "Layer",
      category: "normalization",
      legacy_layer_types: ["LayerNorm"],
      description: "Normalizes features.",
    }),
    component({
      id: "transformer_block",
      name: "Transformer Block",
      level: "architecture",
      level_label: "Architecture Block",
      category: "architecture_blocks",
      description: "A complete pre-norm transformer block.",
      tags: ["transformer", "block"],
      expandable: true,
      children: [
        { component_id: "layernorm", role: "pre-norm" },
        { component_id: "grouped_query_attention", role: "mixer" },
      ],
      default_config: { d_model: 512, n_heads: 8, n_kv_heads: 2, d_ff: 1280 },
    }),
  ],
  levels: [
    { id: "layer", label: "Layer" },
    { id: "module", label: "Module" },
    { id: "architecture", label: "Architecture Block" },
  ],
  optional_dependencies: {},
  unavailable: [],
  legacy_layer_types: { Embedding: "token_embedding", GQAAttention: "grouped_query_attention" },
  counts: { total: 4, layer: 3, module: 0, architecture: 1 },
};

describe("registry-backed block library", () => {
  it("builds one section per catalog category in backend order", () => {
    const sections = buildPaletteSections(CATALOG);
    const ids = sections.flatMap((section) => section.items.map((item) => item.id));

    expect(sections.map((section) => section.number)).toEqual(["01", "02", "03", "04"]);
    expect(sections.map((section) => section.label)).toEqual([
      "Input & Embeddings",
      "Attention",
      "Normalization",
      "Architecture Blocks",
    ]);
    expect(new Set(ids).size).toBe(4);
    expect(sections[1].items[0].layerType).toBe("GQAAttention");
  });

  it("renders one scrolling library without All or category tabs", () => {
    render(<ComponentPalette catalog={CATALOG} onAddNode={vi.fn()} />);

    expect(screen.queryByRole("button", { name: "All" })).toBeNull();
    expect(screen.getByText("4 components")).not.toBeNull();
    expect(screen.getByRole("heading", { name: "Input & Embeddings" })).not.toBeNull();
    expect(screen.getByRole("heading", { name: "Architecture Blocks" })).not.toBeNull();
    expect(screen.getByRole("button", { name: /Inspect Transformer Block/i })).not.toBeNull();
    expect(screen.getAllByText("Architecture Block").length).toBeGreaterThan(0);
  });

  it("searches across sections and adds the full registry default config", () => {
    const onAddNode = vi.fn();
    render(<ComponentPalette catalog={CATALOG} onAddNode={onAddNode} />);

    fireEvent.change(screen.getByLabelText("Search blocks"), {
      target: { value: "grouped" },
    });

    expect(screen.queryByRole("heading", { name: "Input & Embeddings" })).toBeNull();
    expect(screen.getByRole("heading", { name: "Attention" })).not.toBeNull();
    expect(screen.getByText("1 / 4")).not.toBeNull();

    fireEvent.click(screen.getByLabelText(/Add Grouped Query Attention/i));
    expect(onAddNode).toHaveBeenCalledWith(
      expect.objectContaining({
        id: "grouped_query_attention",
        level: "layer",
        levelLabel: "Layer",
        layerType: "GQAAttention",
        defaultConfig: { d_model: 512, n_heads: 8, n_kv_heads: 2 },
      }),
    );
  });

  it("expands architecture blocks to show internal layers and exact parameter preview", async () => {
    const onPreview = vi.fn().mockResolvedValue({
      component_id: "transformer_block",
      valid: true,
      errors: [],
      parameter_count: 12345,
      parameter_breakdown: { attention: 10000, norms: 345 },
    });

    render(
      <ComponentPalette catalog={CATALOG} onAddNode={vi.fn()} onPreview={onPreview} />,
    );

    fireEvent.click(screen.getByLabelText(/Inspect Transformer Block/i));

    expect(screen.getByText("INTERNAL LAYERS")).not.toBeNull();
    expect(screen.getByText("pre-norm")).not.toBeNull();
    expect(screen.getByText("mixer")).not.toBeNull();

    fireEvent.click(screen.getByRole("button", { name: /Count exact parameters/i }));
    await waitFor(() => expect(screen.getByText("12.3K")).not.toBeNull());
    expect(onPreview).toHaveBeenCalledWith(
      expect.objectContaining({ id: "transformer_block" }),
    );
    expect(screen.getByText("attention")).not.toBeNull();
  });

  it("shows a retry state when the registry cannot be loaded", () => {
    const onRetry = vi.fn();
    render(
      <ComponentPalette
        catalog={null}
        error="Backend unavailable"
        onAddNode={vi.fn()}
        onRetry={onRetry}
      />,
    );

    expect(screen.getByText("Block registry unavailable")).not.toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Retry" }));
    expect(onRetry).toHaveBeenCalled();
  });

  it("marks stage-composable primitives as attachable instead of preview-only", () => {
    const withStage = {
      ...CATALOG,
      components: CATALOG.components.map((entry) =>
        entry.id === "layernorm" ? { ...entry, stage_composable: true } : entry,
      ),
    };
    const sections = buildPaletteSections(withStage);
    const items = sections.flatMap((section) => section.items);
    const norm = items.find((item) => item.id === "layernorm");
    const embed = items.find((item) => item.id === "token_embedding");
    expect(norm?.stageComposable).toBe(true);
    expect(norm?.deployable).toBe(false);
    expect(embed?.stageComposable).toBe(false);

    render(<ComponentPalette catalog={withStage} onAddNode={vi.fn()} />);
    expect(screen.getByText("STAGE")).not.toBeNull();
    expect(screen.getAllByText("PREVIEW").length).toBeGreaterThan(0);
  });

  it("keeps Easy to trainable blocks and puts the switch in the library header", () => {
    const onModeChange = vi.fn();
    render(
      <ComponentPalette
        catalog={CATALOG}
        onAddNode={vi.fn()}
        mode="easy"
        onModeChange={onModeChange}
      />,
    );

    // Only the architecture block can train as a backbone, so it is the whole list.
    expect(screen.getByLabelText("Block Library mode")).not.toBeNull();
    expect(screen.getByRole("button", { name: "Easy" })).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByText("1 / 4 blocks")).not.toBeNull();
    expect(screen.queryByRole("heading", { name: "Input & Embeddings" })).toBeNull();
    expect(screen.getByRole("heading", { name: "Architecture Blocks" })).not.toBeNull();
    expect(screen.getByText("3 layers, stage modules and preview components wait in Advanced.")).not.toBeNull();

    fireEvent.click(screen.getByRole("button", { name: "Advanced" }));
    expect(onModeChange).toHaveBeenCalledWith("advanced");
  });

  it("says when a search only matches entries Easy hides", () => {
    render(
      <ComponentPalette catalog={CATALOG} onAddNode={vi.fn()} mode="easy" onModeChange={vi.fn()} />,
    );

    fireEvent.change(screen.getByLabelText("Search blocks"), { target: { value: "grouped" } });

    expect(screen.getByText("No components match this search.")).not.toBeNull();
    expect(screen.getByText("1 match is only in Advanced.")).not.toBeNull();
  });

  it("leaves the library untouched when no mode is wired up", () => {
    render(<ComponentPalette catalog={CATALOG} onAddNode={vi.fn()} />);
    expect(screen.queryByLabelText("Block Library mode")).toBeNull();
    expect(screen.getByText("4 components")).not.toBeNull();
  });
});

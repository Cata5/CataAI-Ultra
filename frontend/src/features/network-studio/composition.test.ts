import { describe, expect, it } from "vitest";
import {
  addStage,
  blockLayersPayload,
  blockOptionsFromLayersConfig,
  blockOptionsOf,
  moveStage,
  removeStage,
  stagesFromLayersConfig,
  stagesOf,
} from "./composition";

const block = {
  id: "blk",
  position: { x: 10, y: 20 },
  data: {
    componentId: "standard_ffn",
    componentLevel: "module",
    layerType: "StandardFFN",
    label: "FFN",
    config: { d_model: 32 },
    stages: [
      { id: "rmsnorm", config: {} },
      { id: "dropout", config: { p: 0.1 } },
    ],
  },
};

describe("block options", () => {
  it("defaults to no residual and unit scale", () => {
    expect(blockOptionsOf(block)).toEqual({ residual: false, residualScale: 1 });
    expect(blockOptionsOf(null)).toEqual({ residual: false, residualScale: 1 });
    expect(blockOptionsOf({ data: { residual: true, residualScale: -2 } })).toEqual({
      residual: true,
      residualScale: 1,
    });
  });

  it("carries the residual choice into the saved payload only when it is on", () => {
    const plain = blockLayersPayload([block]);
    expect(plain[0]).not.toHaveProperty("residual");
    expect(plain[0]).not.toHaveProperty("residualScale");

    const residualBlock = {
      ...block,
      data: { ...block.data, residual: true, residualScale: 0.5 },
    };
    const scaled = blockLayersPayload([residualBlock]);
    expect(scaled[0]).toMatchObject({ residual: true, residualScale: 0.5 });
    // The stage entries stay plain children.
    expect(scaled[1]).not.toHaveProperty("residual");
  });

  it("reads options back from a saved layers_config", () => {
    const restored = blockOptionsFromLayersConfig([
      { component_id: "standard_ffn", residual: true, residual_scale: 0.25 },
      { component_id: "transformer_block" },
      { component_id: "x", residual: true },
    ]);
    expect(restored).toEqual([
      { residual: true, residualScale: 0.25 },
      { residual: false, residualScale: 1 },
      { residual: true, residualScale: 1 },
    ]);
    expect(blockOptionsFromLayersConfig(undefined)).toEqual([]);
  });
});

describe("composition helpers", () => {
  it("reads stages of a node defensively", () => {
    expect(stagesOf(block).map((stage) => stage.id)).toEqual(["rmsnorm", "dropout"]);
    expect(stagesOf(null)).toEqual([]);
    expect(stagesOf({ data: { stages: "nope" } })).toEqual([]);
    expect(stagesOf({ data: { stages: [{}, { id: "" }] } })).toEqual([]);
  });

  it("adds, removes and reorders stages without mutating the input", () => {
    const stages = stagesOf(block);
    const added = addStage(stages, "activation_gelu", { approximate: "none" });
    expect(added.map((stage) => stage.id)).toEqual(["rmsnorm", "dropout", "activation_gelu"]);
    expect(stages).toHaveLength(2);
    expect(removeStage(added, 1).map((stage) => stage.id)).toEqual(["rmsnorm", "activation_gelu"]);
    expect(removeStage(added, 9)).toHaveLength(3);
    expect(moveStage(added, 0, 1).map((stage) => stage.id)).toEqual([
      "dropout",
      "rmsnorm",
      "activation_gelu",
    ]);
    expect(moveStage(added, 0, -1)).toBe(added);
  });

  it("emits stages as child entries next to their block", () => {
    const payload = blockLayersPayload([block]);
    expect(payload).toHaveLength(3);
    expect(payload[0]).toMatchObject({ id: "blk", componentId: "standard_ffn" });
    expect(payload[1]).toMatchObject({
      id: "blk:stage:0",
      componentId: "rmsnorm",
      componentLevel: "layer",
      parentId: "blk",
      parentOrder: 0,
    });
    expect(payload[2]).toMatchObject({ componentId: "dropout", parentOrder: 1 });
  });

  it("does not re-emit already expanded stage entries", () => {
    const child = { id: "s1", data: { componentId: "rmsnorm", parentId: "blk" } };
    expect(blockLayersPayload([child])).toEqual([]);
  });

  it("re-attaches stages from a saved layers_config", () => {
    const restored = stagesFromLayersConfig([
      { component_id: "standard_ffn", components: [{ id: "rmsnorm", config: {} }] },
      { component_id: "transformer_block" },
    ]);
    expect(restored[0].map((stage) => stage.id)).toEqual(["rmsnorm"]);
    expect(restored[1]).toEqual([]);
    expect(stagesFromLayersConfig(undefined)).toEqual([]);
  });
});
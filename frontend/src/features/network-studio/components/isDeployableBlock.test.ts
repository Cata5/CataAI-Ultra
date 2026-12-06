import { describe, expect, it } from "vitest";

import { isDeployableBlock } from "./ComponentPalette";

describe("isDeployableBlock", () => {
  it("accepts Architecture Blocks and Modules with a [B, S, D] contract", () => {
    expect(
      isDeployableBlock({
        level: "architecture",
        input_contract: "[B, S, D]",
        output_contract: "[B, S, D]",
      })
    ).toBe(true);
    expect(
      isDeployableBlock({
        level: "module",
        input_contract: "[B,S,D]",
        output_contract: "[B,S,D]",
      })
    ).toBe(true);
  });

  it("rejects layer primitives even when their contract matches", () => {
    expect(
      isDeployableBlock({
        level: "layer",
        input_contract: "[B, S, D]",
        output_contract: "[B, S, D]",
      })
    ).toBe(false);
  });

  it("rejects blocks whose contract changes the tensor shape", () => {
    expect(
      isDeployableBlock({
        level: "architecture",
        input_contract: "[B, S]",
        output_contract: "[B, S, D]",
      })
    ).toBe(false);
  });
});
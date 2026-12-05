import React from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { Playground } from "./components/Playground";
import { normalizeArchitecture, type AcademyConfig } from "./architecture";
import { api } from "@/services/api";

vi.mock("@/services/api", () => ({
  api: {
    validateNetwork: vi.fn(),
    saveNetwork: vi.fn(),
  },
}));

const miniGpt: AcademyConfig = {
  id: "mini_gpt_15m",
  name: "Mini GPT",
  architecture_family: "decoder_only",
  vocab_size: 12288,
  max_seq_len: 1024,
  d_model: 384,
  n_layers: 8,
  n_q: 6,
  n_kv: 6,
  d_h: 64,
  d_ff: 1152,
  norm_type: "layernorm",
  activation: "gelu",
  pos_encoding: "learned",
  use_local_conv: false,
  qk_norm: false,
  pre_norm: true,
  tie_word_embeddings: true,
  total_parameters: 16921344,
};

const arch = normalizeArchitecture(miniGpt);

beforeEach(() => {
  vi.mocked(api.validateNetwork).mockResolvedValue({ valid: true, issues: [], warnings: [] });
  vi.mocked(api.saveNetwork).mockResolvedValue({ id: "academy_test_draft" });
});

afterEach(() => {
  cleanup();
  vi.clearAllMocks();
});

describe("Playground", () => {
  it("recalculates the draft and saves it as a new registry entry without touching the base", async () => {
    const onSaved = vi.fn();
    const onNavigate = vi.fn();
    render(<Playground arch={arch} existingIds={["mini_gpt_15m"]} level="advanced" onSaved={onSaved} onNavigate={onNavigate} />);

    expect(screen.getByText("16.92M")).toBeInTheDocument();
    fireEvent.change(screen.getByRole("spinbutton", { name: /^d_model/ }), { target: { value: "576" } });
    fireEvent.change(screen.getByLabelText(/^New name/), { target: { value: "Academy Test Draft" } });
    fireEvent.change(screen.getByLabelText(/^New registry id/), { target: { value: "academy_test_draft" } });
    fireEvent.change(screen.getByRole("spinbutton", { name: /^n_layers/ }), { target: { value: "10" } });

    expect(screen.getByText("34.23M")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /Save as new architecture/i }));

    await waitFor(() => expect(api.saveNetwork).toHaveBeenCalledTimes(1));
    const payload = vi.mocked(api.saveNetwork).mock.calls[0][0] as AcademyConfig;
    expect(payload).toMatchObject({
      id: "academy_test_draft",
      name: "Academy Test Draft",
      architecture_family: "decoder_only",
      d_model: 576,
      d_h: 96,
      n_layers: 10,
    });
    expect(payload.id).not.toBe("mini_gpt_15m");
    expect(payload.total_parameters).toBe(payload.total_params);
    expect(payload.trainable_parameters).toBe(payload.total_parameters);
    expect(payload.trainable_params).toBe(payload.total_parameters);
    expect(payload.total_parameters).toBeGreaterThan(30_000_000);
    expect(onSaved).toHaveBeenCalledWith("academy_test_draft");
    expect(arch.id).toBe("mini_gpt_15m");
    expect(arch.dModel).toBe(384);
    expect(arch.nLayers).toBe(8);
  });

  it("blocks saving when the head split is invalid", async () => {
    render(<Playground arch={arch} existingIds={["mini_gpt_15m"]} level="beginner" onSaved={vi.fn()} onNavigate={vi.fn()} />);

    const nKv = screen.getAllByRole("spinbutton").find((input) => (input.closest("label")?.textContent || "").trim().startsWith("n_kv"));
    expect(nKv).toBeDefined();
    fireEvent.change(nKv!, { target: { value: "4" } });
    expect(await screen.findByText(/must be divisible by KV heads/i)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Save as new architecture/i })).toBeDisabled();
    expect(api.saveNetwork).not.toHaveBeenCalled();
  });
});

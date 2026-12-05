import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { act, cleanup, renderHook, waitFor } from "@testing-library/react";
import { useAcademyData } from "./useAcademyData";
import type { AcademyConfig } from "./architecture";
import { api } from "@/services/api";

vi.mock("@/services/api", () => ({
  api: {
    getNetworkTemplates: vi.fn(),
    listNetworks: vi.fn(),
    getNetwork: vi.fn(),
  },
}));

const templateA: AcademyConfig = { id: "general_causal_48m", name: "Causal LM 48.5M Baseline", architecture_family: "decoder_only", vocab_size: 12288, max_seq_len: 2048, d_model: 512, n_layers: 16, n_q: 8, n_kv: 2, d_h: 64, d_ff: 1280, norm_type: "rmsnorm", activation: "swiglu", pos_encoding: "rope", use_local_conv: true, conv_kernel_size: 4, qk_norm: true, pre_norm: true, tie_word_embeddings: true, total_parameters: 48531968 };
const customA: AcademyConfig = { ...templateA, id: "academy_e2e_draft", name: "Academy E2E Draft", d_model: 576, n_layers: 16, n_q: 8, n_kv: 2, d_h: 72, d_ff: 1280, total_parameters: 56052544, total_params: 56052544 };
const customB: AcademyConfig = { ...templateA, id: "mini_copy", name: "Mini Copy", max_seq_len: 1024, d_model: 384, n_layers: 8, n_q: 6, n_kv: 6, d_h: 64, d_ff: 1152, use_local_conv: false, qk_norm: false, conv_kernel_size: undefined, norm_type: "layernorm", activation: "gelu", pos_encoding: "learned", total_parameters: 16921344, total_params: 16921344 };

const summary = (config: AcademyConfig) => ({ id: config.id, name: config.name, architecture_family: config.architecture_family, d_model: config.d_model, n_layers: config.n_layers, total_parameters: config.total_parameters });

beforeEach(() => {
  vi.mocked(api.getNetworkTemplates).mockResolvedValue([templateA] as any);
  vi.mocked(api.listNetworks).mockResolvedValue([summary(templateA), summary(customA)] as any);
  vi.mocked(api.getNetwork).mockImplementation(async (id: string) => (id === customA.id ? customA : customB) as any);
});

afterEach(() => {
  cleanup();
  vi.clearAllMocks();
});

describe("useAcademyData", () => {
  it("keeps built-ins separate and loads full custom configs", async () => {
    const { result } = renderHook(() => useAcademyData());
    await waitFor(() => expect(result.current.loading).toBe(false));

    expect(result.current.templates).toHaveLength(1);
    expect(result.current.templates[0].id).toBe("general_causal_48m");
    expect(result.current.templates[0].knownParams).toBe(48531968);
    expect(result.current.templates[0].isCustom).toBe(false);
    expect(result.current.custom).toHaveLength(1);
    expect(result.current.custom[0].id).toBe("academy_e2e_draft");
    expect(result.current.custom[0].knownParams).toBe(56052544);
    expect(result.current.custom[0].isCustom).toBe(true);
    expect(result.current.error).toBeNull();
  });

  it("refreshes the custom list after a new architecture is saved", async () => {
    const { result } = renderHook(() => useAcademyData());
    await waitFor(() => expect(result.current.custom).toHaveLength(1));

    vi.mocked(api.listNetworks).mockResolvedValue([summary(templateA), summary(customA), summary(customB)] as any);
    await act(async () => { await result.current.refresh(); });

    await waitFor(() => expect(result.current.custom).toHaveLength(2));
    expect(result.current.custom.map((arch) => arch.id)).toEqual(["academy_e2e_draft", "mini_copy"]);
    expect(result.current.custom[1].knownParams).toBe(16921344);
    expect(result.current.refreshing).toBe(false);
  });

  it("keeps the last good list when a background refresh fails", async () => {
    const { result } = renderHook(() => useAcademyData());
    await waitFor(() => expect(result.current.custom).toHaveLength(1));

    vi.mocked(api.listNetworks).mockRejectedValueOnce(new Error("registry offline"));
    await act(async () => { await result.current.refresh(); });

    expect(result.current.custom).toHaveLength(1);
    expect(result.current.error).toBeNull();
  });
});

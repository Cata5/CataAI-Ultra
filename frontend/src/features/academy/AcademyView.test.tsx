import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { AcademyView } from "./AcademyView";

vi.mock("./useAcademyData", async () => {
  const { normalizeArchitecture } = await vi.importActual<typeof import("./architecture")>("./architecture");
  return {
  useAcademyData: () => ({
    templates: [normalizeArchitecture({
      id: "mini_gpt_15m", name: "Mini-GPT 15M", architecture_family: "decoder_only",
      vocab_size: 12288, max_seq_len: 1024, d_model: 384, n_layers: 8, n_q: 6, n_kv: 6, d_h: 64,
      d_ff: 1152, norm_type: "layernorm", activation: "gelu", pos_encoding: "learned",
      use_local_conv: false, qk_norm: false, pre_norm: true, tie_word_embeddings: true,
      total_parameters: 16921344,
    }, { isCustom: false })],
    custom: [], loading: false, refreshing: false, error: null, unavailable: [], refresh: vi.fn(),
  }),
  };
});

beforeEach(() => {
  window.history.replaceState(null, "", "/academy");
  window.localStorage.clear();
  Object.defineProperty(window, "matchMedia", {
    writable: true,
    value: vi.fn().mockImplementation((query: string) => ({
      matches: false, media: query, onchange: null,
      addEventListener: vi.fn(), removeEventListener: vi.fn(),
      addListener: vi.fn(), removeListener: vi.fn(), dispatchEvent: vi.fn(),
    })),
  });
  Object.defineProperty(window, "scrollTo", { writable: true, value: vi.fn() });
});

afterEach(() => {
  cleanup();
  window.history.replaceState(null, "", "/academy");
});

describe("AcademyView hash navigation", () => {
  it("switches tabs when the URL hash changes after mount", async () => {
    render(<AcademyView />);
    expect(screen.getByRole("tab", { name: /Overview/ })).toHaveAttribute("aria-selected", "true");

    act(() => {
      window.location.hash = "#compare";
      window.dispatchEvent(new HashChangeEvent("hashchange"));
    });

    expect(screen.getByRole("tab", { name: /Compare/ })).toHaveAttribute("aria-selected", "true");
    expect(screen.getByRole("tab", { name: /Overview/ })).toHaveAttribute("aria-selected", "false");
  });

  it("avoids smooth scrolling when reduced motion is requested", () => {
    vi.mocked(window.matchMedia).mockImplementation((query: string) => ({
      matches: query.includes("prefers-reduced-motion"), media: query, onchange: null,
      addEventListener: vi.fn(), removeEventListener: vi.fn(),
      addListener: vi.fn(), removeListener: vi.fn(), dispatchEvent: vi.fn(),
    }));
    render(<AcademyView />);
    fireEvent.click(screen.getByRole("tab", { name: /Compare/ }));
    expect(window.scrollTo).toHaveBeenCalledWith({ top: 0, behavior: "auto" });
  });

  it("opens a deep link on first load", () => {
    window.history.replaceState(null, "", "/academy#playground");
    render(<AcademyView />);
    expect(screen.getByRole("tab", { name: /Custom lab/ })).toHaveAttribute("aria-selected", "true");
  });
});

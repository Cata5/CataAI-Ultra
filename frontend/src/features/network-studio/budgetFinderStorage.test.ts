import { beforeEach, describe, expect, it, vi } from "vitest";
import {
  BUDGET_FINDER_STORAGE_KEY,
  DEFAULT_BUDGET_FINDER_SNAPSHOT,
  readBudgetFinderSnapshot,
  writeBudgetFinderSnapshot,
} from "@/features/network-studio/budgetFinderStorage";

describe("budgetFinderStorage", () => {
  beforeEach(() => {
    window.localStorage.clear();
  });

  it("returns the default target when nothing was saved", () => {
    expect(readBudgetFinderSnapshot()).toEqual(DEFAULT_BUDGET_FINDER_SNAPSHOT);
  });

  it("round-trips the target and the full recommendation plan", () => {
    const plan = {
      target_parameters: 100000000,
      config: { d_model: 512, n_layers: 24, n_q: 8, n_kv: 2 },
      candidates: [{ estimated_parameters: 100045952 }],
    };
    writeBudgetFinderSnapshot({
      target: "100M",
      plan,
      choice: 2,
      attentionType: "mqa",
      tolerancePercent: 1.5,
    });
    expect(readBudgetFinderSnapshot()).toEqual({
      target: "100M",
      plan,
      choice: 2,
      attentionType: "mqa",
      tolerancePercent: 1.5,
    });
  });

  it("survives malformed JSON without losing the default target", () => {
    window.localStorage.setItem(BUDGET_FINDER_STORAGE_KEY, "{not json");
    expect(readBudgetFinderSnapshot()).toEqual(DEFAULT_BUDGET_FINDER_SNAPSHOT);
  });

  it("ignores a blank saved target and a non-object plan", () => {
    window.localStorage.setItem(
      BUDGET_FINDER_STORAGE_KEY,
      JSON.stringify({ target: "   ", plan: "stale", choice: -3 })
    );
    expect(readBudgetFinderSnapshot()).toEqual(DEFAULT_BUDGET_FINDER_SNAPSHOT);
  });

  it("sanitises an unknown attention mode and out-of-range tolerance", () => {
    window.localStorage.setItem(
      BUDGET_FINDER_STORAGE_KEY,
      JSON.stringify({
        target: "3B",
        plan: null,
        choice: 0,
        attentionType: "not-a-mode",
        tolerancePercent: 90,
      })
    );
    expect(readBudgetFinderSnapshot()).toEqual({
      target: "3B",
      plan: null,
      choice: 0,
      attentionType: "auto",
      tolerancePercent: 2,
    });
  });

  it("does not throw when localStorage rejects the write", () => {
    const spy = vi
      .spyOn(Storage.prototype, "setItem")
      .mockImplementation(() => {
        throw new Error("QuotaExceededError");
      });
    expect(() =>
      writeBudgetFinderSnapshot({
        target: "48.5M",
        plan: null,
        choice: 0,
        attentionType: "auto",
        tolerancePercent: 2,
      })
    ).not.toThrow();
    spy.mockRestore();
  });
});

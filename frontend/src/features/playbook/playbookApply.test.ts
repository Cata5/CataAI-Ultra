import { describe, expect, it } from "vitest";
import type { PlaybookRecommendation } from "@/types/api";
import {
  applyPlanToDraft,
  buildApplyPlan,
  DRAFT_FIELDS,
  formatPlaybookValue,
  isActiveRunStatus,
} from "./playbookApply";

function card(patch: Record<string, number>, id = "test_rule"): PlaybookRecommendation {
  return {
    id,
    rule_id: id,
    title: "Test recommendation",
    severity: "warning",
    confidence: "medium",
    confirmation: "potential",
    category: "Optimization",
    summary: "A test card.",
    evidence: [],
    why: "Because the test says so.",
    actions: ["Change it."],
    expected_effect: "Fewer surprises.",
    references: [],
    scope: "preflight",
    issue_tags: [],
    apply: { label: "Apply the test value", patch, rationale: "Testing." },
  };
}

describe("playbook apply planning", () => {
  it("maps snake_case patches into persisted Training form fields", () => {
    const plan = buildApplyPlan(card({ grad_accum_steps: 2, val_interval: 250 }), { gradAccumSteps: 8, valInterval: 100 });
    expect(plan).not.toBeNull();
    expect(plan!.changes.map((change) => [change.field, change.from, change.to])).toEqual([
      ["gradAccumSteps", 8, 2],
      ["valInterval", 100, 250],
    ]);
  });

  it("keeps unsupported patch keys visible and blocks a partial apply", () => {
    const plan = buildApplyPlan(card({ weight_decay: 0.1, peak_lr: 0.0003 }), { peakLr: 0.001 });
    expect(plan!.unsupported).toEqual(["weight_decay"]);
    expect(plan!.changes).toHaveLength(1);
    expect(plan!.changes[0].field).toBe("peakLr");
  });

  it("collapses two aliases for the same Training field", () => {
    const plan = buildApplyPlan(card({ peak_lr: 0.0002, learning_rate: 0.0002 }), { peakLr: 0.001 });
    expect(plan!.changes).toHaveLength(1);
    expect(plan!.changes[0].to).toBe(0.0002);
  });

  it("applies changes without mutating the original draft", () => {
    const original = { peakLr: 0.001, microBatchSize: 4, nested: { keep: true } };
    const plan = buildApplyPlan(card({ peak_lr: 0.0003, micro_batch_size: 8 }), original)!;
    const next = applyPlanToDraft(original, plan);
    expect(next.peakLr).toBe(0.0003);
    expect(next.microBatchSize).toBe(8);
    expect(original.peakLr).toBe(0.001);
    expect(original.microBatchSize).toBe(4);
  });

  it("returns null when a card has no automatic patch", () => {
    expect(buildApplyPlan({ ...card({}), apply: null }, {})).toBeNull();
  });

  it("recognises every state that must not be edited while active", () => {
    for (const status of ["RUNNING", "STARTING", "PAUSING", "PAUSED", "STOPPING", "QUEUED"]) {
      expect(isActiveRunStatus(status)).toBe(true);
      expect(isActiveRunStatus(status.toLowerCase())).toBe(true);
    }
    expect(isActiveRunStatus("COMPLETED")).toBe(false);
    expect(isActiveRunStatus("FAILED")).toBe(false);
    expect(isActiveRunStatus(null)).toBe(false);
  });

  it("formats tiny and large values for a readable diff", () => {
    expect(formatPlaybookValue(0.0003)).toBe("3.00e-4");
    expect(formatPlaybookValue(1024)).toBe("1,024");
    expect(formatPlaybookValue(undefined)).toBe("not set");
  });

  it("only maps fields the Training page actually persists", () => {
    expect(DRAFT_FIELDS.grad_accum_steps.field).toBe("gradAccumSteps");
    expect(DRAFT_FIELDS.seq_len.field).toBe("seqLen");
    expect(DRAFT_FIELDS.weight_decay).toBeUndefined();
  });
});

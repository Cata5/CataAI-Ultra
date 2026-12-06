import { describe, expect, it } from "vitest";
import type { LessonAttempt } from "@/types/api";
import {
  compareAttempts,
  compactNumber,
  emptyDraft,
  filenameFor,
  payloadFromDraft,
} from "@/features/playbook/playbookUtils";

function attempt(overrides: Partial<LessonAttempt> = {}): LessonAttempt {
  return {
    label: "Attempt",
    outcome: "unknown",
    setup: {},
    observations: "",
    metrics_summary: {},
    ...overrides,
  };
}

describe("playbook utilities", () => {
  it("serializes a draft without inventing values that were not entered", () => {
    const draft = emptyDraft();
    draft.title = "Small corpus, large batch";
    draft.document.setup!.batch_size = "128";
    draft.tags = ["small-corpus"];

    const payload = payloadFromDraft(draft);

    expect(payload.title).toBe("Small corpus, large batch");
    expect(payload.document.setup.batch_size).toBe("128");
    expect(payload.document.setup.learning_rate).toBeUndefined();
    expect(payload.parameter_count).toBeNull();
    expect(payload.source_run_id).toBeNull();
    expect(payload.tags).toEqual(["small-corpus"]);
  });

  it("uses the captured setup parameter count when the summary field is blank", () => {
    const draft = emptyDraft();
    draft.document.setup!.parameter_count = "48,500,000";
    expect(payloadFromDraft(draft).parameter_count).toBe(48500000);
  });

  it("warns when a comparison changed several variables", () => {
    const result = compareAttempts(
      attempt({ setup: { batch_size: "32", learning_rate: "0.02" }, metrics_summary: { val_loss: 3.2 } }),
      attempt({ setup: { batch_size: "8", learning_rate: "0.01" }, metrics_summary: { val_loss: 2.8 } })
    );

    expect(result.changedCount).toBe(2);
    expect(result.metricChanges[0].delta).toBeCloseTo(-0.4);
    expect(result.warning).toContain("cannot show which change caused");
  });

  it("does not pretend a single change proves cause", () => {
    const result = compareAttempts(
      attempt({ setup: { batch_size: "32" } }),
      attempt({ setup: { batch_size: "8" } })
    );

    expect(result.changedCount).toBe(1);
    expect(result.warning).toContain("still not proof of cause");
  });

  it("formats export filenames and compact counts predictably", () => {
    expect(filenameFor("  Batch size: too large!  ", "markdown")).toBe("batch-size-too-large.md");
    expect(filenameFor("", "json")).toBe("lesson.json");
    expect(compactNumber(1_250_000)).toBe("1.3M");
    expect(compactNumber(undefined)).toBe("—");
  });
});

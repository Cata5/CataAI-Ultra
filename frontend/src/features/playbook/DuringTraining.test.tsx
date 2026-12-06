import { describe, expect, it } from "vitest";
import { render, screen } from "@testing-library/react";
import type { PlaybookAnalysis, PlaybookCatalog, PlaybookMetricsSummary } from "@/types/api";
import { DuringTraining } from "./DuringTraining";

const catalog: PlaybookCatalog = {
  schema_version: 1,
  categories: [],
  checklist: [],
  knowledge: [],
  severity_guide: [],
  evidence_guide: [],
};

const metrics = {
  points: 583,
  first_step: 1,
  last_step: 583,
  first_train_loss: 2.4,
  last_train_loss: 1.9,
  best_train_loss: 1.8,
  best_val_loss: 1.94,
  best_val_step: 560,
  last_val_loss: 1.95,
  last_val_step: 583,
  train_accuracy: null,
  val_accuracy: null,
  grad_norm: 1.1,
  max_grad_norm: 12.5,
  median_grad_norm: 0.9,
  vram_used_gb: 9.1,
  peak_vram_gb: 9.25,
  tok_per_sec: 15000,
  steps_per_second: null,
  last_timestamp: 1796556303,
  learning_rate: 0.0003,
  sched_phase: "cosine",
  sched_factor: 0.4,
  total_steps: 1000,
  progress_pct: 58.3,
  current_epoch: 0.5,
  target_epochs: 2,
  epoch_pct: 25,
  train_series: [[1, 2.4], [583, 1.9]],
  val_series: [[583, 1.95]],
  grad_series: [0.9, 1.1],
  tok_series: [14800, 15000],
} satisfies PlaybookMetricsSummary;

const analysis: PlaybookAnalysis = {
  schema_version: 1,
  generated_at: 1796556303,
  scope: "live",
  counts: { critical: 0, warning: 0, suggestion: 0, info: 0, confirmed: 0, potential: 0 },
  checklist_counts: { pass: 0, attention: 0, unknown: 0 },
  headline: "The recorded metrics are within the expected range.",
  checklist: [],
  recommendations: [],
  confirmed: [],
  potential: [],
  metrics,
  series: [
    { step: 1, train_loss: 2.4 },
    { step: 300, train_loss: 2.0 },
    { step: 583, train_loss: 1.9, val_loss: 1.95 },
  ],
  limitations: [],
  context: {
    task: "causal_lm",
    run_id: "run_test",
    run_name: "Test run",
    run_status: "COMPLETED",
    dataset_name: null,
    network_name: null,
    parameters: null,
    train_tokens: null,
    val_tokens: null,
    tokens_per_step: null,
    updates_per_epoch: null,
    total_steps: 1000,
    steps_source: "configured",
  },
  generated_by: "playbook-engine-v1",
};

describe("DuringTraining", () => {
  it("renders the metric summary fields the engine actually returns", () => {
    render(
      <DuringTraining
        analysis={analysis}
        catalog={catalog}
        loading={false}
        error={null}
        onRefresh={() => {}}
        runName="Test run"
        runStatus="COMPLETED"
        hasRun
        onOpenArticle={() => {}}
        onApply={() => {}}
        applyBlockedReason={null}
      />
    );
    expect(screen.getByText("583")).toBeInTheDocument();
    expect(screen.getByText("583 rows")).toBeInTheDocument();
    expect(screen.getByText("best 1.8000")).toBeInTheDocument();
    expect(screen.getByText("12.500")).toBeInTheDocument();
    expect(screen.getByText("9.25 GB")).toBeInTheDocument();
    expect(screen.getByText("15,000 tok/s")).toBeInTheDocument();
    expect(screen.getByText("epoch 0.50 / 2")).toBeInTheDocument();
    expect(screen.getByLabelText("Training and validation loss by step")).toBeInTheDocument();
  });
});

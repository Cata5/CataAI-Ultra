import React from "react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import type { PlaybookKnowledgeArticle, PlaybookRecommendation } from "@/types/api";
import { RecommendationCard } from "./RecommendationCard";

const card: PlaybookRecommendation = {
  id: "learning_rate_outlier",
  rule_id: "learning_rate_outlier",
  title: "Peak learning rate is outside the usual range",
  severity: "warning",
  confidence: "medium",
  confirmation: "potential",
  category: "Optimization",
  summary: "0.1 is high for a 15M-parameter model.",
  evidence: [{ label: "Peak LR", value: "0.1", source: "Training draft" }],
  why: "The configured rate is 100x the conservative starting point.",
  actions: ["Start at 3e-4, then tune after the first validation."],
  expected_effect: "Fewer early divergences.",
  references: ["lr_schedule"],
  scope: "preflight",
  issue_tags: ["lr"],
  apply: { label: "Use 3e-4", patch: { peak_lr: 0.0003 }, rationale: "Conservative." },
};

const knowledge: Record<string, PlaybookKnowledgeArticle> = {
  lr_schedule: {
    id: "lr_schedule",
    title: "Learning-rate schedules",
    category: "Optimization",
    summary: "How peak rate and warmup interact.",
    symptoms: [],
    likely_causes: [],
    diagnosis: [],
    fixes: [],
    prevention: "",
    beginner: "",
    advanced: "",
    metrics: [],
    references: [],
    tags: [],
    evidence: "general_best_practice",
  },
};

afterEach(() => cleanup());

describe("RecommendationCard", () => {
  it("shows severity and confidence immediately and reveals evidence on demand", () => {
    render(<RecommendationCard card={card} knowledge={knowledge} onOpenArticle={vi.fn()} onApply={vi.fn()} />);
    expect(screen.getByText("Warning")).toBeInTheDocument();
    expect(screen.getByText(/potential · medium confidence/i)).toBeInTheDocument();
    expect(screen.queryByText("Training draft")).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /Peak learning rate is outside/i }));
    expect(screen.getByText(/Training draft/)).toBeInTheDocument();
    expect(screen.getByText(/100x the conservative/i)).toBeInTheDocument();
    expect(screen.getByText(/Start at 3e-4/i)).toBeInTheDocument();
    expect(screen.getByText("Fewer early divergences.")).toBeInTheDocument();
  });

  it("opens a referenced knowledge-base article", () => {
    const onOpenArticle = vi.fn();
    render(<RecommendationCard card={card} knowledge={knowledge} onOpenArticle={onOpenArticle} onApply={vi.fn()} />);
    fireEvent.click(screen.getByRole("button", { name: /Peak learning rate is outside/i }));
    fireEvent.click(screen.getByRole("button", { name: "Learning-rate schedules" }));
    expect(onOpenArticle).toHaveBeenCalledWith("lr_schedule");
  });

  it("prevents apply while a run is active", () => {
    const onApply = vi.fn();
    render(
      <RecommendationCard
        card={card}
        knowledge={knowledge}
        onOpenArticle={vi.fn()}
        onApply={onApply}
        applyBlockedReason="Stop the active run first."
      />
    );
    fireEvent.click(screen.getByRole("button", { name: /Peak learning rate is outside/i }));
    const button = screen.getByRole("button", { name: /Preview apply/i });
    expect(button).toBeDisabled();
    expect(screen.getByText("Stop the active run first.")).toBeInTheDocument();
    fireEvent.click(button);
    expect(onApply).not.toHaveBeenCalled();
  });

  it("offers the diff preview when apply is allowed", () => {
    const onApply = vi.fn();
    render(<RecommendationCard card={card} knowledge={knowledge} onOpenArticle={vi.fn()} onApply={onApply} />);
    fireEvent.click(screen.getByRole("button", { name: /Peak learning rate is outside/i }));
    fireEvent.click(screen.getByRole("button", { name: /Preview apply/i }));
    expect(onApply).toHaveBeenCalledWith(card);
  });
});

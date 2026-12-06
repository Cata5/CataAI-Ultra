export const BUDGET_FINDER_STORAGE_KEY = "neuralfoundry.budgetFinder.v1";

export type BudgetAttentionMode = "auto" | "mha" | "gqa" | "mqa";

export type BudgetFinderSnapshot = {
  target: string;
  plan: Record<string, any> | null;
  choice: number;
  attentionType: BudgetAttentionMode;
  tolerancePercent: number;
};

export const DEFAULT_BUDGET_FINDER_SNAPSHOT: BudgetFinderSnapshot = {
  target: "48.5M",
  plan: null,
  choice: 0,
  attentionType: "auto",
  tolerancePercent: 2,
};

export function readBudgetFinderSnapshot(): BudgetFinderSnapshot {
  if (typeof window === "undefined") {
    return { ...DEFAULT_BUDGET_FINDER_SNAPSHOT };
  }
  try {
    const raw = window.localStorage.getItem(BUDGET_FINDER_STORAGE_KEY);
    if (!raw) return { ...DEFAULT_BUDGET_FINDER_SNAPSHOT };
    const parsed = JSON.parse(raw);
    if (!parsed || typeof parsed !== "object") {
      return { ...DEFAULT_BUDGET_FINDER_SNAPSHOT };
    }
    const target =
      typeof parsed.target === "string" && parsed.target.trim()
        ? parsed.target
        : DEFAULT_BUDGET_FINDER_SNAPSHOT.target;
    const plan =
      parsed.plan && typeof parsed.plan === "object" ? parsed.plan : null;
    const choice =
      Number.isInteger(parsed.choice) && parsed.choice >= 0 ? parsed.choice : 0;
    const attentionType: BudgetAttentionMode =
      parsed.attentionType === "mha" ||
      parsed.attentionType === "gqa" ||
      parsed.attentionType === "mqa"
        ? parsed.attentionType
        : "auto";
    const tolerancePercent =
      typeof parsed.tolerancePercent === "number" &&
      Number.isFinite(parsed.tolerancePercent) &&
      parsed.tolerancePercent >= 0 &&
      parsed.tolerancePercent <= 25
        ? parsed.tolerancePercent
        : DEFAULT_BUDGET_FINDER_SNAPSHOT.tolerancePercent;
    return { target, plan, choice, attentionType, tolerancePercent };
  } catch {
    return { ...DEFAULT_BUDGET_FINDER_SNAPSHOT };
  }
}

export function writeBudgetFinderSnapshot(snapshot: BudgetFinderSnapshot): void {
  if (typeof window === "undefined") return;
  try {
    window.localStorage.setItem(
      BUDGET_FINDER_STORAGE_KEY,
      JSON.stringify(snapshot)
    );
  } catch {
    // Private-mode quota failures must not break the editor.
  }
}

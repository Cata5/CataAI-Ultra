import type { PlaybookApply, PlaybookRecommendation } from "@/types/api";

export const TRAINING_DRAFT_KEY = "llm_maker_training_config_v4";
export const PLAYBOOK_SNAPSHOT_KEY = "llm_maker_playbook_apply_v1";

export type TrainingDraft = Record<string, any>;

export interface DraftFieldMap {
  field: string;
  label: string;
}

/** Only fields the Training form actually persists can be applied. */
export const DRAFT_FIELDS: Record<string, DraftFieldMap> = {
  micro_batch_size: { field: "microBatchSize", label: "Micro-batch size" },
  batch_size: { field: "microBatchSize", label: "Micro-batch size" },
  grad_accum_steps: { field: "gradAccumSteps", label: "Gradient accumulation" },
  seq_len: { field: "seqLen", label: "Sequence length" },
  peak_lr: { field: "peakLr", label: "Peak learning rate" },
  learning_rate: { field: "peakLr", label: "Peak learning rate" },
  warmup_steps: { field: "warmupSteps", label: "Warmup steps" },
  grad_clip: { field: "gradClip", label: "Gradient clipping" },
  val_interval: { field: "valInterval", label: "Validation interval" },
  checkpoint_interval: { field: "chkInterval", label: "Checkpoint interval" },
  total_steps: { field: "totalSteps", label: "Total steps" },
  target_epochs: { field: "targetEpochs", label: "Target epochs" },
};

export interface ApplyChange {
  field: string;
  label: string;
  from: unknown;
  to: unknown;
}

export interface ApplyPlan {
  label: string;
  rationale: string;
  changes: ApplyChange[];
  unsupported: string[];
}

export const ACTIVE_RUN_STATUSES = new Set([
  "RUNNING",
  "STARTING",
  "PAUSING",
  "PAUSED",
  "STOPPING",
  "QUEUED",
]);

export function isActiveRunStatus(status?: string | null): boolean {
  return Boolean(status && ACTIVE_RUN_STATUSES.has(status.toUpperCase()));
}

export function formatPlaybookValue(value: unknown): string {
  if (value === undefined || value === null || value === "") return "not set";
  if (typeof value === "number") {
    if (!Number.isFinite(value)) return String(value);
    if (value !== 0 && Math.abs(value) < 0.001) return value.toExponential(2);
    return Number.isInteger(value) ? value.toLocaleString() : String(Number(value.toPrecision(6)));
  }
  if (typeof value === "boolean") return value ? "on" : "off";
  return String(value);
}

/**
 * Maps a rule patch onto editable Training-form fields. Unknown keys are kept
 * visible as unsupported instead of silently dropping them.
 */
export function buildApplyPlan(
  card: PlaybookRecommendation,
  draft: TrainingDraft,
  apply: PlaybookApply | null = card.apply
): ApplyPlan | null {
  if (!apply || !apply.patch || Object.keys(apply.patch).length === 0) return null;
  const changes = new Map<string, ApplyChange>();
  const unsupported: string[] = [];
  for (const [key, value] of Object.entries(apply.patch)) {
    const mapping = DRAFT_FIELDS[key];
    if (!mapping) {
      unsupported.push(key);
      continue;
    }
    const next: ApplyChange = {
      field: mapping.field,
      label: mapping.label,
      from: draft[mapping.field],
      to: value,
    };
    if (changes.has(mapping.field)) {
      const existing = changes.get(mapping.field)!;
      changes.set(mapping.field, { ...existing, to: value });
    } else {
      changes.set(mapping.field, next);
    }
  }
  return {
    label: apply.label,
    rationale: apply.rationale || "A conservative starting point derived from the evidence above.",
    changes: Array.from(changes.values()),
    unsupported,
  };
}

export function applyPlanToDraft(draft: TrainingDraft, plan: ApplyPlan): TrainingDraft {
  const next = { ...draft };
  for (const change of plan.changes) next[change.field] = change.to;
  return next;
}

export function readTrainingDraft(): TrainingDraft {
  if (typeof window === "undefined") return {};
  try {
    const raw = window.localStorage.getItem(TRAINING_DRAFT_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw);
    return parsed && typeof parsed === "object" && !Array.isArray(parsed) ? parsed : {};
  } catch {
    return {};
  }
}

export function persistTrainingDraft(draft: TrainingDraft): void {
  if (typeof window === "undefined") return;
  window.localStorage.setItem(TRAINING_DRAFT_KEY, JSON.stringify(draft));
}

export interface AppliedPlanSnapshot {
  before: TrainingDraft;
  after: TrainingDraft;
  cardId: string;
  cardTitle: string;
  at: number;
  target: "next-draft";
}

export function readAppliedSnapshot(): AppliedPlanSnapshot | null {
  if (typeof window === "undefined") return null;
  try {
    const raw = window.localStorage.getItem(PLAYBOOK_SNAPSHOT_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw);
    return parsed && typeof parsed === "object" && parsed.before && parsed.after ? parsed : null;
  } catch {
    return null;
  }
}

export function writeAppliedSnapshot(snapshot: AppliedPlanSnapshot): void {
  if (typeof window === "undefined") return;
  window.localStorage.setItem(PLAYBOOK_SNAPSHOT_KEY, JSON.stringify(snapshot));
}

export function clearAppliedSnapshot(): void {
  if (typeof window === "undefined") return;
  window.localStorage.removeItem(PLAYBOOK_SNAPSHOT_KEY);
}

import type {
  LessonAttempt,
  LessonDocument,
  LessonEvidenceLevel,
  LessonOutcome,
  LessonRecord,
  LessonStatus,
} from "@/types/api";

export const LESSON_CATEGORIES = [
  "Dataset & Data Quality",
  "Model Architecture",
  "Training Configuration",
  "Learning Rate & Optimization",
  "Gradient Stability",
  "Overfitting & Underfitting",
  "GPU & Memory Optimization",
  "Tokenization",
  "Evaluation & Validation",
  "Other",
] as const;

export const ISSUE_OPTIONS = [
  { value: "small_dataset", label: "Small dataset" },
  { value: "large_batch", label: "Large batch" },
  { value: "data_quality", label: "Data quality" },
  { value: "data_leakage", label: "Data leakage" },
  { value: "overfitting", label: "Overfitting" },
  { value: "underfitting", label: "Underfitting" },
  { value: "exploding_gradients", label: "Exploding gradients" },
  { value: "vanishing_gradients", label: "Vanishing gradients" },
  { value: "high_grad_norm", label: "High gradient norm" },
  { value: "nan_loss", label: "NaN loss" },
  { value: "numerical_instability", label: "Numerical instability" },
  { value: "learning_rate", label: "Learning rate" },
  { value: "warmup", label: "Warmup" },
  { value: "optimization", label: "Optimization" },
  { value: "oom", label: "Out of memory" },
  { value: "slow_training", label: "Slow training" },
  { value: "tokenization", label: "Tokenization" },
  { value: "evaluation", label: "Evaluation" },
  { value: "training_instability", label: "Training instability" },
  { value: "other", label: "Other" },
] as const;

export const OUTCOME_LABELS: Record<LessonOutcome, string> = {
  success: "Worked",
  failure: "Did not work",
  mixed: "Partly worked",
  unknown: "Unknown",
};

export const STATUS_LABELS: Record<LessonStatus, string> = {
  draft: "Draft",
  published: "Published",
  archived: "Archived",
};

export const EVIDENCE_LABELS: Record<LessonEvidenceLevel, string> = {
  personal_observation: "Personal observation",
  repeated_pattern: "Repeated pattern",
  experimentally_validated: "Experimentally validated",
  best_practice: "General best practice",
};

export const EVIDENCE_HINTS: Record<LessonEvidenceLevel, string> = {
  personal_observation: "Seen in one experiment. Do not treat it as a rule yet.",
  repeated_pattern: "Seen in more than one experiment you ran.",
  experimentally_validated: "Tested with a comparison that supports the recommendation.",
  best_practice: "Established guidance, not a claim about your run.",
};

export const WORKED_LABELS: Record<string, string> = {
  yes: "Yes",
  no: "No",
  partly: "Partly",
  unknown: "Not sure",
};

export const SETUP_FIELDS: Array<{ key: string; label: string; placeholder?: string }> = [
  { key: "experiment_name", label: "Experiment name", placeholder: "e.g. tiny-lm-baseline" },
  { key: "dataset_name", label: "Dataset", placeholder: "Which corpus?" },
  { key: "dataset_size", label: "Dataset size", placeholder: "tokens or examples" },
  { key: "model_name", label: "Model", placeholder: "e.g. Tiny Transformer" },
  { key: "parameter_count", label: "Parameters", placeholder: "e.g. 48,500,000" },
  { key: "batch_size", label: "Batch size", placeholder: "Only if recorded" },
  { key: "grad_accumulation", label: "Grad accumulation", placeholder: "steps" },
  { key: "effective_batch_size", label: "Effective batch", placeholder: "batch × accumulation" },
  { key: "learning_rate", label: "Learning rate", placeholder: "e.g. 3e-4" },
  { key: "optimizer", label: "Optimizer", placeholder: "e.g. Muon + AdamW" },
  { key: "scheduler", label: "Scheduler", placeholder: "e.g. cosine" },
  { key: "weight_decay", label: "Weight decay", placeholder: "e.g. 0.1" },
  { key: "grad_clip", label: "Gradient clipping", placeholder: "e.g. 1.0" },
  { key: "sequence_length", label: "Sequence length", placeholder: "e.g. 1024" },
  { key: "precision", label: "Precision", placeholder: "e.g. bf16" },
  { key: "hardware", label: "Hardware observed", placeholder: "e.g. RTX 4060 8 GB" },
];

export interface LessonDraft {
  id?: string;
  title: string;
  description: string;
  category: string;
  status: LessonStatus;
  outcome: LessonOutcome;
  model_name: string;
  architecture: string;
  parameter_count: string;
  lesson_date: string;
  source_kind: string;
  source_run_id: string | null;
  tags: string[];
  issue_tags: string[];
  document: LessonDocument;
}

export function emptyDraft(): LessonDraft {
  return {
    title: "",
    description: "",
    category: "Training Configuration",
    status: "draft",
    outcome: "unknown",
    model_name: "",
    architecture: "",
    parameter_count: "",
    lesson_date: new Date().toISOString().slice(0, 10),
    source_kind: "manual",
    source_run_id: null,
    tags: [],
    issue_tags: [],
    document: {
      schema_version: 1,
      setup: {},
      observations: { symptoms: [], metric_evidence: [] },
      solution: { worked: "unknown" },
      takeaway: "",
      recommendations: [],
      attempts: [],
      field_sources: { setup: "manual", observations: "manual", solution: "manual" },
    },
  };
}

export function draftFromRecord(record: LessonRecord): LessonDraft {
  const doc = record.document || {};
  return {
    id: record.id,
    title: record.title || "",
    description: record.description || "",
    category: record.category || "Other",
    status: record.status,
    outcome: record.outcome,
    model_name: record.model_name || "",
    architecture: record.architecture || "",
    parameter_count:
      record.parameter_count === null || record.parameter_count === undefined
        ? ""
        : String(record.parameter_count),
    lesson_date: record.lesson_date || "",
    source_kind: record.source_kind || "manual",
    source_run_id: record.source_run_id || null,
    tags: record.tags || [],
    issue_tags: record.issue_tags || [],
    document: {
      ...doc,
      setup: { ...(doc.setup || {}) },
      observations: {
        ...(doc.observations || {}),
        symptoms: [...(doc.observations?.symptoms || [])],
        metric_evidence: [...(doc.observations?.metric_evidence || [])],
      },
      solution: { ...(doc.solution || {}), worked: doc.solution?.worked || "unknown" },
      recommendations: [...(doc.recommendations || [])],
      attempts: [...(doc.attempts || [])],
      field_sources: { ...(doc.field_sources || {}) },
    },
  };
}

export function draftFromSource(source: any): LessonDraft {
  const base = emptyDraft();
  const draft = source?.draft || {};
  const document = draft.document || {};
  return {
    ...base,
    title: draft.title || "",
    description: draft.description || "",
    category: draft.category || base.category,
    status: "draft",
    outcome: draft.outcome || "unknown",
    model_name: draft.model_name || "",
    architecture: draft.architecture || "",
    parameter_count:
      draft.parameter_count === null || draft.parameter_count === undefined
        ? ""
        : String(draft.parameter_count),
    lesson_date: new Date().toISOString().slice(0, 10),
    source_kind: "run",
    source_run_id: draft.source_run_id || null,
    tags: [...(draft.tags || [])],
    issue_tags: [...(draft.issue_tags || [])],
    document: {
      ...base.document,
      ...document,
      setup: { ...(document.setup || {}) },
      observations: {
        ...(document.observations || {}),
        symptoms: [...(document.observations?.symptoms || [])],
        metric_evidence: [...(document.observations?.metric_evidence || [])],
      },
      solution: { ...(document.solution || {}), worked: document.solution?.worked || "unknown" },
      recommendations: [...(document.recommendations || [])],
      attempts: [...(document.attempts || [])],
      field_sources: { ...(document.field_sources || {}) },
    },
  };
}

export function payloadFromDraft(draft: LessonDraft): Record<string, any> {
  const rawParams = draft.parameter_count || draft.document.setup?.parameter_count || "";
  const params = Number(String(rawParams).replace(/,/g, "").trim());
  return {
    title: draft.title.trim(),
    description: draft.description.trim(),
    category: draft.category,
    status: draft.status,
    outcome: draft.outcome,
    model_name: draft.model_name.trim(),
    architecture: draft.architecture.trim(),
    parameter_count: Number.isFinite(params) && params > 0 ? Math.round(params) : null,
    lesson_date: draft.lesson_date || null,
    source_kind: draft.source_kind,
    source_run_id: draft.source_run_id || null,
    tags: draft.tags,
    issue_tags: draft.issue_tags,
    document: draft.document,
  };
}

export function formatDate(value?: number | string | null): string {
  if (!value) return "—";
  const date =
    typeof value === "number" ? new Date(value > 1_000_000_000_000 ? value : value * 1000) : new Date(value);
  if (Number.isNaN(date.getTime())) return String(value);
  return date.toLocaleDateString(undefined, { year: "numeric", month: "short", day: "numeric" });
}

export function compactNumber(value?: number | null): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "—";
  if (Math.abs(value) >= 1_000_000_000) return (value / 1_000_000_000).toFixed(1).replace(/\.0$/, "") + "B";
  if (Math.abs(value) >= 1_000_000) return (value / 1_000_000).toFixed(1).replace(/\.0$/, "") + "M";
  if (Math.abs(value) >= 1_000) return (value / 1_000).toFixed(1).replace(/\.0$/, "") + "K";
  return String(value);
}

export function metricNumber(value?: number | null, digits = 4): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "—";
  return value.toLocaleString(undefined, { maximumFractionDigits: digits });
}

/** Same as metricNumber, but never attaches a unit to a missing value. */
export function metricNumberWithUnit(value?: number | null, digits = 2, unit = ""): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "—";
  return unit ? metricNumber(value, digits) + " " + unit : metricNumber(value, digits);
}

export function filenameFor(title: string, format: "markdown" | "json"): string {
  const slug = title
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-|-$/g, "")
    .slice(0, 70);
  return (slug || "lesson") + (format === "json" ? ".json" : ".md");
}

export function downloadText(filename: string, content: string, mime: string): void {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export interface AttemptComparison {
  changes: Array<{ field: string; before: string; after: string }>;
  metricChanges: Array<{ metric: string; before: string; after: string; delta: number | null }>;
  changedCount: number;
  warning: string;
}

const SETUP_LABELS: Record<string, string> = Object.fromEntries(
  SETUP_FIELDS.map((field) => [field.key, field.label])
);

export function compareAttempts(before?: LessonAttempt, after?: LessonAttempt): AttemptComparison {
  const changes: AttemptComparison["changes"] = [];
  if (before && after) {
    const keys = new Set([
      ...Object.keys(before.setup || {}),
      ...Object.keys(after.setup || {}),
    ]);
    keys.forEach((key) => {
      const b = String(before.setup?.[key] ?? "").trim();
      const a = String(after.setup?.[key] ?? "").trim();
      if (b !== a) {
        changes.push({ field: SETUP_LABELS[key] || key.replace(/_/g, " "), before: b || "not recorded", after: a || "not recorded" });
      }
    });
  }
  const metricChanges: AttemptComparison["metricChanges"] = [];
  if (before && after) {
    const keys = new Set([
      ...Object.keys(before.metrics_summary || {}),
      ...Object.keys(after.metrics_summary || {}),
    ]);
    keys.forEach((key) => {
      const b = before.metrics_summary?.[key];
      const a = after.metrics_summary?.[key];
      if (b === undefined && a === undefined) return;
      if (b === a) return;
      metricChanges.push({
        metric: key.replace(/_/g, " "),
        before: metricNumber(b, 4),
        after: metricNumber(a, 4),
        delta:
          typeof a === "number" && typeof b === "number" && Number.isFinite(a) && Number.isFinite(b)
            ? a - b
            : null,
      });
    });
  }
  const warning =
    changes.length === 0
      ? "No setup differences were recorded. Add the fields that changed before drawing a conclusion."
      : changes.length > 1
        ? "More than one variable changed, so this comparison cannot show which change caused the result. Treat it as an observation, not proof."
        : "Only one recorded setup field changed. That is useful context, but it is still not proof of cause.";
  return { changes, metricChanges, changedCount: changes.length, warning };
}

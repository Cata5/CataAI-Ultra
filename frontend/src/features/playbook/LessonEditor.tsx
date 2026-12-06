"use client";

import React, { useState } from "react";
import { ArrowLeft, Check, FlaskConical, Plus, Save, Sparkles, Trash2, TriangleAlert } from "lucide-react";
import { Button } from "@/components/ui/Button";
import { InlineAlert } from "@/components/ui/InlineAlert";
import {
  EVIDENCE_HINTS,
  EVIDENCE_LABELS,
  ISSUE_OPTIONS,
  LESSON_CATEGORIES,
  OUTCOME_LABELS,
  SETUP_FIELDS,
  WORKED_LABELS,
  compactNumber,
  metricNumber,
  metricNumberWithUnit,
  type LessonDraft,
} from "./playbookUtils";
import type { LessonAttempt, LessonEvidenceLevel, LessonOutcome } from "@/types/api";

interface LessonEditorProps {
  draft: LessonDraft;
  onChange: (draft: LessonDraft) => void;
  onSave: (status: "draft" | "published") => void;
  onCancel: () => void;
  saving: boolean;
  error?: string | null;
}

function Section({
  title,
  description,
  children,
  action,
  tone = "default",
}: {
  title: string;
  description?: string;
  children: React.ReactNode;
  action?: React.ReactNode;
  tone?: "default" | "captured";
}) {
  return (
    <section
      className={
        "rounded-lg border p-4 space-y-3 " +
        (tone === "captured"
          ? "border-[rgba(96,165,250,0.28)] bg-[rgba(96,165,250,0.035)]"
          : "border-[#333333] bg-[#202020]")
      }
    >
      <div className="flex items-start justify-between gap-3">
        <div>
          <h2 className="font-mono text-[11px] font-semibold uppercase tracking-wider text-[#F2F2F2]">
            {title}
          </h2>
          {description && <p className="mt-1 text-[11px] leading-relaxed text-[#737373]">{description}</p>}
        </div>
        {action}
      </div>
      {children}
    </section>
  );
}

function Field({
  label,
  hint,
  children,
  className = "",
}: {
  label: string;
  hint?: string;
  children: React.ReactNode;
  className?: string;
}) {
  return (
    <label className={"block space-y-1 " + className}>
      <span className="block text-[10px] font-mono uppercase tracking-wider text-[#A3A3A3]">{label}</span>
      {children}
      {hint && <span className="block text-[10px] leading-relaxed text-[#666666]">{hint}</span>}
    </label>
  );
}

function CommaListInput({
  value,
  onChange,
  placeholder,
}: {
  value: string[];
  onChange: (next: string[]) => void;
  placeholder?: string;
}) {
  const [text, setText] = useState(value.join(", "));
  return (
    <input
      className="input"
      value={text}
      placeholder={placeholder}
      onChange={(event) => setText(event.target.value)}
      onBlur={() => {
        const next = Array.from(
          new Set(
            text
              .split(",")
              .map((item) => item.trim())
              .filter(Boolean)
          )
        ).slice(0, 12);
        onChange(next);
        setText(next.join(", "));
      }}
    />
  );
}

function IssuePicker({
  selected,
  onToggle,
}: {
  selected: string[];
  onToggle: (value: string) => void;
}) {
  return (
    <div className="flex flex-wrap gap-1.5">
      {ISSUE_OPTIONS.map((issue) => {
        const active = selected.includes(issue.value);
        return (
          <button
            key={issue.value}
            type="button"
            onClick={() => onToggle(issue.value)}
            aria-pressed={active}
            className={
              "rounded border px-2 py-1 text-[10px] transition-colors " +
              (active
                ? "border-[#737373] bg-[#333333] text-[#F2F2F2]"
                : "border-[#333333] bg-[#1B1B1B] text-[#737373] hover:border-[#525252] hover:text-[#D4D4D4]")
            }
          >
            {issue.label}
          </button>
        );
      })}
    </div>
  );
}

export const LessonEditor: React.FC<LessonEditorProps> = ({
  draft,
  onChange,
  onSave,
  onCancel,
  saving,
  error,
}) => {
  const document = draft.document;
  const setup = document.setup || {};
  const observations = document.observations || {};
  const solution = document.solution || {};
  const auto = document.auto_context;
  const captured = document.field_sources?.setup === "run";

  const patch = (next: Partial<LessonDraft>) => onChange({ ...draft, ...next });
  const patchDocument = (next: Partial<typeof document>) =>
    onChange({ ...draft, document: { ...document, ...next } });
  const patchSetup = (key: string, value: string) =>
    patchDocument({ setup: { ...setup, [key]: value } });
  const patchObservations = (next: Partial<typeof observations>) =>
    patchDocument({ observations: { ...observations, ...next } });
  const patchSolution = (next: Partial<typeof solution>) =>
    patchDocument({ solution: { ...solution, ...next } });

  const toggleIssue = (value: string) =>
    patch({
      issue_tags: draft.issue_tags.includes(value)
        ? draft.issue_tags.filter((item) => item !== value)
        : [...draft.issue_tags, value].slice(0, 12),
    });

  const addRecommendation = () =>
    patchDocument({
      recommendations: [
        ...(document.recommendations || []),
        { text: "", evidence_level: "personal_observation", issue_tags: [] },
      ],
    });

  const patchRecommendation = (index: number, next: Record<string, any>) =>
    patchDocument({
      recommendations: (document.recommendations || []).map((item, i) =>
        i === index ? { ...item, ...next } : item
      ),
    });

  const addAttempt = () => {
    const attempts = document.attempts || [];
    const attempt: LessonAttempt = {
      label: "Attempt " + (attempts.length + 1),
      outcome: "unknown",
      setup: {},
      observations: "",
      metrics_summary: {},
    };
    patchDocument({ attempts: [...attempts, attempt] });
  };

  const patchAttempt = (index: number, next: Partial<LessonAttempt>) =>
    patchDocument({
      attempts: (document.attempts || []).map((item, i) => (i === index ? { ...item, ...next } : item)),
    });

  const removeAttempt = (index: number) =>
    patchDocument({ attempts: (document.attempts || []).filter((_, i) => i !== index) });

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="flex items-start gap-3">
          <button
            type="button"
            onClick={onCancel}
            className="icon-btn mt-0.5 h-7 w-7"
            aria-label="Back to lessons"
          >
            <ArrowLeft className="h-3.5 w-3.5" />
          </button>
          <div>
            <p className="font-mono text-[10px] uppercase tracking-[0.18em] text-[#737373]">
              {draft.id ? "Edit lesson" : draft.source_run_id ? "New lesson from run" : "New lesson"}
            </p>
            <h1 className="mt-1 text-lg font-semibold tracking-tight text-[#F2F2F2]">
              {draft.id ? "Refine what the experiment taught you" : "Write down what the experiment taught you"}
            </h1>
            {draft.source_run_id && (
              <p className="mt-1 text-[11px] text-[#737373]">
                Source run <span className="font-mono text-[#A3A3A3]">{draft.source_run_id}</span>
              </p>
            )}
          </div>
        </div>
        <div className="flex items-center gap-2">
          <Button variant="ghost" size="sm" onClick={onCancel} disabled={saving}>
            Cancel
          </Button>
          <Button variant="secondary" size="sm" onClick={() => onSave("draft")} loading={saving} icon={<Save className="h-3.5 w-3.5" />}>
            Save draft
          </Button>
          <Button variant="primary" size="sm" onClick={() => onSave("published")} loading={saving} icon={<Check className="h-3.5 w-3.5" />}>
            Publish
          </Button>
        </div>
      </div>

      {error && <InlineAlert tone="error" title="Could not save this lesson" message={error} />}

      <div className="grid grid-cols-1 gap-4 xl:grid-cols-[minmax(0,1fr)_340px]">
        <div className="space-y-4">
          <Section title="Basics" description="A title that states the lesson, not just the experiment name.">
            <Field label="Lesson title">
              <input
                className="input"
                value={draft.title}
                onChange={(event) => patch({ title: event.target.value })}
                placeholder="e.g. A 12K-token corpus needs a smaller batch and more epochs"
                maxLength={200}
              />
            </Field>
            <Field label="Short description" hint="Optional context for the lesson list.">
              <textarea
                className="input min-h-[64px] resize-y py-2"
                value={draft.description}
                onChange={(event) => patch({ description: event.target.value })}
                placeholder="What should a teammate know before opening this lesson?"
                maxLength={4000}
              />
            </Field>
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
              <Field label="Category">
                <select className="input" value={draft.category} onChange={(event) => patch({ category: event.target.value })}>
                  {LESSON_CATEGORIES.map((category) => (
                    <option key={category} value={category}>
                      {category}
                    </option>
                  ))}
                </select>
              </Field>
              <Field label="Outcome">
                <select
                  className="input"
                  value={draft.outcome}
                  onChange={(event) => patch({ outcome: event.target.value as LessonOutcome })}
                >
                  {Object.entries(OUTCOME_LABELS).map(([value, label]) => (
                    <option key={value} value={value}>
                      {label}
                    </option>
                  ))}
                </select>
              </Field>
              <Field label="Status">
                <select
                  className="input"
                  value={draft.status === "archived" ? "draft" : draft.status}
                  onChange={(event) => patch({ status: event.target.value as "draft" | "published" })}
                >
                  <option value="draft">Draft</option>
                  <option value="published">Published</option>
                </select>
              </Field>
            </div>
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              <Field label="Model" hint="Optional summary shown in the lesson list.">
                <input className="input" value={draft.model_name} onChange={(event) => patch({ model_name: event.target.value })} placeholder="e.g. Tiny Transformer" />
              </Field>
              <Field label="Architecture">
                <input className="input" value={draft.architecture} onChange={(event) => patch({ architecture: event.target.value })} placeholder="e.g. transformer" />
              </Field>
              <Field label="Parameters">
                <input className="input" value={draft.parameter_count} onChange={(event) => patch({ parameter_count: event.target.value })} placeholder="e.g. 48500000" inputMode="numeric" />
              </Field>
              <Field label="Lesson date">
                <input className="input" type="date" value={draft.lesson_date} onChange={(event) => patch({ lesson_date: event.target.value })} />
              </Field>
            </div>
            <Field label="Tags" hint="Comma separated. Tags help you find related lessons later.">
              <CommaListInput value={draft.tags} onChange={(tags) => patch({ tags })} placeholder="small-corpus, cosine, 8gb" />
            </Field>
            <Field label="Training issues" hint="Choose the signals this lesson is about. These power filters and related lessons.">
              <IssuePicker selected={draft.issue_tags} onToggle={toggleIssue} />
            </Field>
          </Section>

          <Section
            title="Experimental setup"
            description="Capture the setup that was actually used. Leave a field blank when it was not recorded."
            tone={captured ? "captured" : "default"}
            action={
              captured ? (
                <span className="inline-flex items-center gap-1 rounded border border-[rgba(96,165,250,0.3)] bg-[rgba(96,165,250,0.08)] px-2 py-0.5 text-[9px] font-mono uppercase tracking-wider text-[#93c5fd]">
                  <Sparkles className="h-3 w-3" /> Captured from run
                </span>
              ) : undefined
            }
          >
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-3">
              {SETUP_FIELDS.map((field) => (
                <Field key={field.key} label={field.label}>
                  <input
                    className="input"
                    value={(setup as Record<string, string | undefined>)[field.key] || ""}
                    onChange={(event) => patchSetup(field.key, event.target.value)}
                    placeholder={field.placeholder}
                  />
                </Field>
              ))}
            </div>
            <Field label="Setup notes">
              <textarea className="input min-h-[60px] resize-y py-2" value={setup.notes || ""} onChange={(event) => patchSetup("notes", event.target.value)} placeholder="Anything the fields above cannot express." />
            </Field>
          </Section>

          <Section title="The problem you observed">
            <Field label="What did you expect?">
              <textarea className="input min-h-[60px] resize-y py-2" value={observations.expected || ""} onChange={(event) => patchObservations({ expected: event.target.value })} placeholder="e.g. validation loss should fall smoothly for the first 2,000 steps" />
            </Field>
            <Field label="What actually happened?" hint="Describe the observation, not the explanation yet.">
              <textarea className="input min-h-[70px] resize-y py-2" value={observations.actual || ""} onChange={(event) => patchObservations({ actual: event.target.value })} placeholder="e.g. gradient norm jumped from 4 to 180 at step 30, then loss went to NaN" />
            </Field>
            <Field label="Symptoms" hint="One per line.">
              <textarea
                className="input min-h-[64px] resize-y py-2"
                value={(observations.symptoms || []).join("\n")}
                onChange={(event) => patchObservations({ symptoms: event.target.value.split("\n") })}
                placeholder={"gradient norm spike\nloss spike\nNaN at step 34"}
              />
            </Field>
            <Field label="Suspected cause" hint="This is a hypothesis, not a conclusion.">
              <textarea className="input min-h-[54px] resize-y py-2" value={observations.suspected_cause || ""} onChange={(event) => patchObservations({ suspected_cause: event.target.value })} placeholder="e.g. peak learning rate too high for this batch size" />
            </Field>

            <div className="space-y-2">
              <div className="flex items-center justify-between">
                <span className="text-[10px] font-mono uppercase tracking-wider text-[#A3A3A3]">Metric evidence</span>
                <button
                  type="button"
                  className="btn btn-ghost btn-sm"
                  onClick={() =>
                    patchObservations({
                      metric_evidence: [
                        ...(observations.metric_evidence || []),
                        { label: "", value: "", step: null },
                      ],
                    })
                  }
                >
                  <Plus className="h-3 w-3" /> Add evidence
                </button>
              </div>
              {(observations.metric_evidence || []).length === 0 ? (
                <p className="rounded border border-dashed border-[#333333] p-3 text-[11px] text-[#737373]">
                  No metric evidence added. Captured runs may prefill this from recorded metrics; otherwise keep it empty rather than inventing a number.
                </p>
              ) : (
                <div className="space-y-2">
                  {(observations.metric_evidence || []).map((evidence, index) => (
                    <div key={index} className="grid grid-cols-1 gap-2 sm:grid-cols-[minmax(0,1fr)_minmax(0,1fr)_100px_32px]">
                      <input className="input" value={evidence.label} onChange={(event) => {
                        const next = [...(observations.metric_evidence || [])];
                        next[index] = { ...evidence, label: event.target.value };
                        patchObservations({ metric_evidence: next });
                      }} placeholder="Metric" />
                      <input className="input" value={evidence.value} onChange={(event) => {
                        const next = [...(observations.metric_evidence || [])];
                        next[index] = { ...evidence, value: event.target.value };
                        patchObservations({ metric_evidence: next });
                      }} placeholder="Observed value" />
                      <input className="input" value={evidence.step ?? ""} onChange={(event) => {
                        const next = [...(observations.metric_evidence || [])];
                        const parsed = Number(event.target.value);
                        next[index] = { ...evidence, step: event.target.value === "" || !Number.isFinite(parsed) ? null : parsed };
                        patchObservations({ metric_evidence: next });
                      }} placeholder="Step" inputMode="numeric" />
                      <button type="button" className="icon-btn h-[30px] w-[30px]" aria-label="Remove evidence" onClick={() => patchObservations({ metric_evidence: (observations.metric_evidence || []).filter((_, i) => i !== index) })}>
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </Section>

          <Section title="What you changed and what happened">
            <Field label="Changes made">
              <textarea className="input min-h-[70px] resize-y py-2" value={solution.changes || ""} onChange={(event) => patchSolution({ changes: event.target.value })} placeholder="e.g. lowered Muon LR from 0.02 to 0.01 and clipped gradient norm at 1.0" />
            </Field>
            <Field label="Observed result">
              <textarea className="input min-h-[70px] resize-y py-2" value={solution.experiment_result || ""} onChange={(event) => patchSolution({ experiment_result: event.target.value })} placeholder="What did the next experiment show? Use recorded metrics where possible." />
            </Field>
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              <Field label="Did the change work?">
                <select className="input" value={solution.worked || "unknown"} onChange={(event) => patchSolution({ worked: event.target.value as any })}>
                  {Object.entries(WORKED_LABELS).map(([value, label]) => (
                    <option key={value} value={value}>{label}</option>
                  ))}
                </select>
              </Field>
              <Field label="If not, what would you try instead?">
                <input className="input" value={solution.alternative || ""} onChange={(event) => patchSolution({ alternative: event.target.value })} placeholder="Optional next hypothesis" />
              </Field>
            </div>
          </Section>

          <Section title="Key takeaway" description="One or two sentences you would tell the next person running this experiment.">
            <textarea className="input min-h-[90px] resize-y py-2" value={document.takeaway || ""} onChange={(event) => patchDocument({ takeaway: event.target.value })} placeholder="e.g. On a 12K-token corpus, a large batch hid the fact that the model was seeing the same examples repeatedly." />
          </Section>

          <Section
            title="Reusable insights"
            description="Separate what you saw from how strongly it is supported. One experiment is usually a personal observation, not a validated rule."
            action={<button type="button" className="btn btn-ghost btn-sm" onClick={addRecommendation}><Plus className="h-3 w-3" /> Add insight</button>}
          >
            {(document.recommendations || []).length === 0 ? (
              <p className="rounded border border-dashed border-[#333333] p-3 text-[11px] text-[#737373]">
                No reusable insight yet. Add one only when the lesson really gives you something to reuse.
              </p>
            ) : (
              <div className="space-y-3">
                {(document.recommendations || []).map((recommendation, index) => (
                  <div key={index} className="rounded border border-[#333333] bg-[#1B1B1B] p-3 space-y-2">
                    <div className="flex items-start gap-2">
                      <textarea className="input min-h-[58px] resize-y py-2" value={recommendation.text} onChange={(event) => patchRecommendation(index, { text: event.target.value })} placeholder="What should someone reuse?" />
                      <button type="button" className="icon-btn h-[30px] w-[30px] shrink-0" aria-label="Remove insight" onClick={() => patchDocument({ recommendations: (document.recommendations || []).filter((_, i) => i !== index) })}>
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>
                    <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                      <Field label="Evidence level" hint={EVIDENCE_HINTS[recommendation.evidence_level]}>
                        <select className="input" value={recommendation.evidence_level} onChange={(event) => patchRecommendation(index, { evidence_level: event.target.value as LessonEvidenceLevel })}>
                          {Object.entries(EVIDENCE_LABELS).map(([value, label]) => (
                            <option key={value} value={value}>{label}</option>
                          ))}
                        </select>
                      </Field>
                      <div className="space-y-1">
                        <span className="block text-[10px] font-mono uppercase tracking-wider text-[#A3A3A3]">Issue tags</span>
                        <IssuePicker
                          selected={recommendation.issue_tags || []}
                          onToggle={(value) => {
                            const current = recommendation.issue_tags || [];
                            patchRecommendation(index, {
                              issue_tags: current.includes(value)
                                ? current.filter((item) => item !== value)
                                : [...current, value],
                            });
                          }}
                        />
                      </div>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </Section>

          <Section
            title="Attempts and before / after"
            description="Record each attempt separately. Comparisons show what changed; they do not prove what caused the result."
            action={<button type="button" className="btn btn-ghost btn-sm" onClick={addAttempt}><Plus className="h-3 w-3" /> Add attempt</button>}
          >
            {(document.attempts || []).length === 0 ? (
              <p className="rounded border border-dashed border-[#333333] p-3 text-[11px] text-[#737373]">
                Add a failed attempt and a follow-up attempt to compare them side by side.
              </p>
            ) : (
              <div className="space-y-3">
                {(document.attempts || []).map((attempt, index) => (
                  <div key={index} className="rounded border border-[#333333] bg-[#1B1B1B] p-3 space-y-3">
                    <div className="flex flex-wrap items-end gap-2">
                      <div className="min-w-[160px] flex-1">
                        <Field label="Label">
                          <input className="input" value={attempt.label} onChange={(event) => patchAttempt(index, { label: event.target.value })} placeholder="Before / after" />
                        </Field>
                      </div>
                      <div className="min-w-[180px] flex-1">
                        <Field label="Run id (optional)">
                          <input className="input font-mono" value={attempt.run_id || ""} onChange={(event) => patchAttempt(index, { run_id: event.target.value || null })} placeholder="run_..." />
                        </Field>
                      </div>
                      <div className="w-[130px]">
                        <Field label="Outcome">
                          <select className="input" value={attempt.outcome} onChange={(event) => patchAttempt(index, { outcome: event.target.value as LessonOutcome })}>
                            {Object.entries(OUTCOME_LABELS).map(([value, label]) => (
                              <option key={value} value={value}>{label}</option>
                            ))}
                          </select>
                        </Field>
                      </div>
                      <button type="button" className="icon-btn h-[30px] w-[30px]" aria-label="Remove attempt" onClick={() => removeAttempt(index)}>
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>
                    {attempt.illustrative && (
                      <p className="text-[10px] text-[#facc15]">Illustrative attempt from an educational example. It is not a real run.</p>
                    )}
                    <Field label="Observations">
                      <textarea className="input min-h-[50px] resize-y py-2" value={attempt.observations || ""} onChange={(event) => patchAttempt(index, { observations: event.target.value })} placeholder="What happened in this attempt?" />
                    </Field>
                    <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                      <div className="space-y-2">
                        <div className="flex items-center justify-between">
                          <span className="text-[10px] font-mono uppercase tracking-wider text-[#A3A3A3]">Setup fields</span>
                          <button type="button" className="text-[10px] text-[#A3A3A3] hover:text-[#F2F2F2]" onClick={() => patchAttempt(index, { setup: { ...(attempt.setup || {}), "": "" } })}>
                            + field
                          </button>
                        </div>
                        {Object.entries(attempt.setup || {}).map(([key, value], pairIndex) => (
                          <div key={pairIndex} className="grid grid-cols-[minmax(0,110px)_minmax(0,1fr)_28px] gap-1.5">
                            <input
                              className="input font-mono text-[10px]"
                              value={key}
                              placeholder="field"
                              onChange={(event) => {
                                const entries = Object.entries(attempt.setup || {});
                                entries[pairIndex] = [event.target.value, value];
                                patchAttempt(index, { setup: Object.fromEntries(entries) });
                              }}
                            />
                            <input
                              className="input"
                              value={value}
                              placeholder="value"
                              onChange={(event) => patchAttempt(index, { setup: { ...(attempt.setup || {}), [key]: event.target.value } })}
                            />
                            <button
                              type="button"
                              className="icon-btn h-[30px] w-[28px]"
                              aria-label="Remove setup field"
                              onClick={() => {
                                const next = { ...(attempt.setup || {}) };
                                delete next[key];
                                patchAttempt(index, { setup: next });
                              }}
                            >
                              <Trash2 className="h-3 w-3" />
                            </button>
                          </div>
                        ))}
                      </div>
                      <div className="space-y-2">
                        <span className="text-[10px] font-mono uppercase tracking-wider text-[#A3A3A3]">Recorded metrics</span>
                        {Object.entries(attempt.metrics_summary || {}).length === 0 ? (
                          <p className="text-[10px] text-[#666666]">Metrics appear here when captured from a run.</p>
                        ) : (
                          Object.entries(attempt.metrics_summary || {}).map(([key, value]) => (
                            <div key={key} className="flex items-center justify-between gap-2 rounded border border-[#262626] px-2 py-1">
                              <span className="font-mono text-[10px] text-[#737373]">{key}</span>
                              <span className="font-mono text-[10px] text-[#D4D4D4]">{value}</span>
                            </div>
                          ))
                        )}
                      </div>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </Section>
        </div>

        <aside className="space-y-3">
          <div className="sticky top-0 space-y-3">
            <div className="rounded-lg border border-[#333333] bg-[#202020] p-3">
              <div className="flex items-center gap-2">
                <FlaskConical className="h-4 w-4 text-[#737373]" />
                <h2 className="font-mono text-[10px] font-semibold uppercase tracking-wider text-[#D4D4D4]">
                  Provenance
                </h2>
              </div>
              {draft.source_run_id ? (
                <div className="mt-2 space-y-2 text-[11px] text-[#A3A3A3]">
                  <p>
                    Captured from run <span className="font-mono text-[#F2F2F2]">{draft.source_run_id}</span>.
                  </p>
                  {auto && auto.run_available === false && (
                    <InlineAlert tone="warning" message="That run is no longer available. The captured snapshot stays in this lesson; it will not be rebuilt." />
                  )}
                  <p className="text-[10px] leading-relaxed text-[#737373]">
                    Automatic context is stored separately from your observations. Missing fields remain blank.
                  </p>
                </div>
              ) : (
                <p className="mt-2 text-[11px] leading-relaxed text-[#737373]">
                  This is a manually written lesson. You can also open a completed run and choose “Write lesson” to capture its recorded setup.
                </p>
              )}
            </div>

            {auto && (
              <div className="rounded-lg border border-[#333333] bg-[#1B1B1B] p-3 space-y-2">
                <div className="flex items-center justify-between gap-2">
                  <h3 className="font-mono text-[10px] font-semibold uppercase tracking-wider text-[#D4D4D4]">
                    Captured snapshot
                  </h3>
                  <span className="rounded border border-[#333333] px-1.5 py-0.5 text-[9px] font-mono uppercase text-[#737373]">
                    run data
                  </span>
                </div>
                <dl className="space-y-1.5 text-[10px]">
                  <div className="flex justify-between gap-2">
                    <dt className="text-[#737373]">Status</dt>
                    <dd className="font-mono text-[#D4D4D4]">{auto.status || "unknown"}</dd>
                  </div>
                  <div className="flex justify-between gap-2">
                    <dt className="text-[#737373]">Best val loss</dt>
                    <dd className="font-mono text-[#D4D4D4]">{metricNumber(auto.metrics_summary?.best_val_loss)}</dd>
                  </div>
                  <div className="flex justify-between gap-2">
                    <dt className="text-[#737373]">Max grad norm</dt>
                    <dd className="font-mono text-[#D4D4D4]">{metricNumber(auto.metrics_summary?.max_grad_norm, 3)}</dd>
                  </div>
                  <div className="flex justify-between gap-2">
                    <dt className="text-[#737373]">Peak VRAM</dt>
                    <dd className="font-mono text-[#D4D4D4]">{metricNumberWithUnit(auto.metrics_summary?.peak_vram_gb, 2, "GB")}</dd>
                  </div>
                  <div className="flex justify-between gap-2">
                    <dt className="text-[#737373]">Dataset tokens</dt>
                    <dd className="font-mono text-[#D4D4D4]">{compactNumber(auto.dataset?.token_count)}</dd>
                  </div>
                </dl>
                {!!auto.signals?.length && (
                  <div className="border-t border-[#262626] pt-2">
                    <p className="text-[9px] font-mono uppercase tracking-wider text-[#737373]">Descriptive signals</p>
                    <ul className="mt-1 space-y-1">
                      {auto.signals.slice(0, 5).map((signal) => (
                        <li key={signal.key} className="text-[10px] leading-relaxed text-[#A3A3A3]">
                          <span className="text-[#D4D4D4]">{signal.label}:</span> {signal.detail}
                        </li>
                      ))}
                    </ul>
                  </div>
                )}
                {!!auto.limitations?.length && (
                  <div className="border-t border-[#262626] pt-2">
                    <p className="flex items-center gap-1 text-[9px] font-mono uppercase tracking-wider text-[#facc15]">
                      <TriangleAlert className="h-3 w-3" /> Limitations
                    </p>
                    <ul className="mt-1 space-y-1">
                      {auto.limitations.slice(0, 3).map((item, index) => (
                        <li key={index} className="text-[10px] leading-relaxed text-[#737373]">{item}</li>
                      ))}
                    </ul>
                  </div>
                )}
              </div>
            )}
          </div>
        </aside>
      </div>

      <div className="flex items-center justify-between gap-3 border-t border-[#333333] pt-3">
        <p className="text-[10px] text-[#737373]">
          Publishing makes this lesson available as reusable knowledge. Drafts are still searchable.
        </p>
        <div className="flex items-center gap-2">
          <Button variant="ghost" size="sm" onClick={onCancel} disabled={saving}>Cancel</Button>
          <Button variant="secondary" size="sm" onClick={() => onSave("draft")} loading={saving}>Save draft</Button>
          <Button variant="primary" size="sm" onClick={() => onSave("published")} loading={saving}>Publish lesson</Button>
        </div>
      </div>
    </div>
  );
};

"use client";

import React, { useEffect, useMemo, useState } from "react";
import {
  Archive,
  ArrowLeft,
  Copy,
  FileJson,
  FileText,
  FlaskConical,
  GitCompareArrows,
  Info,
  Pencil,
  Trash2,
  TriangleAlert,
} from "lucide-react";
import { Button } from "@/components/ui/Button";
import { InlineAlert } from "@/components/ui/InlineAlert";
import type { LessonRecord } from "@/types/api";
import {
  EVIDENCE_HINTS,
  EVIDENCE_LABELS,
  ISSUE_OPTIONS,
  OUTCOME_LABELS,
  STATUS_LABELS,
  WORKED_LABELS,
  compareAttempts,
  compactNumber,
  formatDate,
  metricNumber,
} from "./playbookUtils";

interface LessonDetailProps {
  record: LessonRecord;
  onBack: () => void;
  onEdit: () => void;
  onDuplicate: () => void;
  onArchive: (archived: boolean) => void;
  onDelete: () => void;
  onExport: (format: "markdown" | "json") => void;
  onOpenRelated: (id: string) => void;
  busy?: boolean;
}

const EVIDENCE_TONE: Record<string, string> = {
  personal_observation: "border-[#525252] bg-[#262626] text-[#D4D4D4]",
  repeated_pattern: "border-[rgba(96,165,250,0.3)] bg-[rgba(96,165,250,0.08)] text-[#93c5fd]",
  experimentally_validated: "border-[rgba(74,222,128,0.3)] bg-[rgba(74,222,128,0.08)] text-[#4ade80]",
  best_practice: "border-[rgba(250,204,21,0.28)] bg-[rgba(250,204,21,0.07)] text-[#facc15]",
};

const OUTCOME_TONE: Record<string, string> = {
  success: "border-[rgba(74,222,128,0.3)] bg-[rgba(74,222,128,0.07)] text-[#4ade80]",
  failure: "border-[rgba(248,113,113,0.3)] bg-[rgba(248,113,113,0.07)] text-[#f87171]",
  mixed: "border-[rgba(250,204,21,0.28)] bg-[rgba(250,204,21,0.07)] text-[#facc15]",
  unknown: "border-[#404040] bg-[#262626] text-[#A3A3A3]",
};

const ISSUE_LABEL = Object.fromEntries(ISSUE_OPTIONS.map((issue) => [issue.value, issue.label]));

function Badge({ children, className = "" }: { children: React.ReactNode; className?: string }) {
  return (
    <span className={"inline-flex items-center rounded border px-1.5 py-0.5 text-[9px] font-mono uppercase tracking-wider " + className}>
      {children}
    </span>
  );
}

function EmptyLine({ children }: { children: React.ReactNode }) {
  return <p className="text-[11px] italic text-[#666666]">{children}</p>;
}

function Prose({ value }: { value?: string }) {
  if (!value?.trim()) return <EmptyLine>Not recorded.</EmptyLine>;
  return <p className="whitespace-pre-wrap text-[12px] leading-relaxed text-[#D4D4D4]">{value}</p>;
}

export const LessonDetail: React.FC<LessonDetailProps> = ({
  record,
  onBack,
  onEdit,
  onDuplicate,
  onArchive,
  onDelete,
  onExport,
  onOpenRelated,
  busy,
}) => {
  const document = record.document || {};
  const setup = document.setup || {};
  const observations = document.observations || {};
  const solution = document.solution || {};
  const attempts = document.attempts || [];
  const auto = document.auto_context;
  const [beforeIndex, setBeforeIndex] = useState(0);
  const [afterIndex, setAfterIndex] = useState(attempts.length > 1 ? 1 : 0);

  useEffect(() => {
    setBeforeIndex(0);
    setAfterIndex(attempts.length > 1 ? 1 : 0);
  }, [record.id, attempts.length]);

  const comparison = useMemo(
    () => compareAttempts(attempts[beforeIndex], attempts[afterIndex]),
    [attempts, beforeIndex, afterIndex]
  );

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="flex min-w-0 items-start gap-3">
          <button type="button" onClick={onBack} className="icon-btn mt-0.5 h-7 w-7 lg:hidden" aria-label="Back to lesson list">
            <ArrowLeft className="h-3.5 w-3.5" />
          </button>
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-1.5">
              <Badge className={OUTCOME_TONE[record.outcome]}>{OUTCOME_LABELS[record.outcome]}</Badge>
              <Badge className="border-[#404040] bg-[#262626] text-[#A3A3A3]">{STATUS_LABELS[record.status]}</Badge>
              {record.is_example && (
                <Badge className="border-[rgba(250,204,21,0.3)] bg-[rgba(250,204,21,0.08)] text-[#facc15]">
                  Educational example
                </Badge>
              )}
              {record.document?.adapted_from_example && (
                <Badge className="border-[rgba(250,204,21,0.24)] bg-[rgba(250,204,21,0.05)] text-[#d4a72c]">
                  Adapted from example
                </Badge>
              )}
            </div>
            <h1 className="mt-2 text-lg font-semibold leading-tight tracking-tight text-[#F2F2F2]">
              {record.title}
            </h1>
            <p className="mt-1 text-[11px] text-[#737373]">
              {record.category}
              {record.model_name ? " · " + record.model_name : ""}
              {record.lesson_date ? " · " + record.lesson_date : ""}
            </p>
          </div>
        </div>
        <div className="flex flex-wrap items-center gap-1.5">
          {!record.is_example && (
            <Button variant="secondary" size="sm" onClick={onEdit} icon={<Pencil className="h-3.5 w-3.5" />}>
              Edit
            </Button>
          )}
          <Button variant="secondary" size="sm" onClick={onDuplicate} disabled={busy} icon={<Copy className="h-3.5 w-3.5" />}>
            {record.is_example ? "Use as template" : "Duplicate"}
          </Button>
          <button type="button" onClick={() => onExport("markdown")} className="btn btn-ghost btn-sm" title="Export Markdown">
            <FileText className="h-3.5 w-3.5" /> .md
          </button>
          <button type="button" onClick={() => onExport("json")} className="btn btn-ghost btn-sm" title="Export JSON">
            <FileJson className="h-3.5 w-3.5" /> .json
          </button>
          {!record.is_example && (
            <>
              <button
                type="button"
                onClick={() => onArchive(record.status !== "archived")}
                className="btn btn-ghost btn-sm"
                disabled={busy}
                title={record.status === "archived" ? "Restore lesson" : "Archive lesson"}
              >
                <Archive className="h-3.5 w-3.5" />
                {record.status === "archived" ? "Restore" : "Archive"}
              </button>
              <button type="button" onClick={onDelete} className="btn btn-danger btn-sm" disabled={busy} title="Delete lesson">
                <Trash2 className="h-3.5 w-3.5" />
              </button>
            </>
          )}
        </div>
      </div>

      {record.is_example && (
        <InlineAlert tone="warning" title="This is an educational example, not training history">
          It exists to show how a lesson should be written. It is read-only and is excluded from your dashboard statistics. Use “Use as template” to create a real lesson from it.
        </InlineAlert>
      )}

      {record.source_run_id && (
        <div className="rounded-lg border border-[rgba(96,165,250,0.24)] bg-[rgba(96,165,250,0.035)] px-3 py-2.5">
          <div className="flex flex-wrap items-center gap-2 text-[11px]">
            <FlaskConical className="h-3.5 w-3.5 text-[#93c5fd]" />
            <span className="text-[#A3A3A3]">Captured from run</span>
            <span className="font-mono text-[#F2F2F2]">{record.source_run_id}</span>
            {record.source_run_available ? (
              <Badge className="border-[rgba(74,222,128,0.25)] bg-[rgba(74,222,128,0.06)] text-[#4ade80]">
                run available
              </Badge>
            ) : (
              <Badge className="border-[rgba(250,204,21,0.28)] bg-[rgba(250,204,21,0.06)] text-[#facc15]">
                run no longer available
              </Badge>
            )}
          </div>
          {!record.source_run_available && (
            <p className="mt-1.5 text-[10px] leading-relaxed text-[#737373]">
              The original run is gone or belongs to another workspace. The lesson keeps the snapshot captured when it was created; it does not reconstruct missing values.
            </p>
          )}
        </div>
      )}

      {record.document?.copied_from && (
        <p className="text-[10px] text-[#737373]">
          Copied from {record.document.copied_from.is_example ? "educational example" : "lesson"}{" "}
          <span className="text-[#A3A3A3]">{record.document.copied_from.title}</span>.
        </p>
      )}

      {record.description && (
        <p className="max-w-3xl whitespace-pre-wrap text-[12px] leading-relaxed text-[#A3A3A3]">
          {record.description}
        </p>
      )}

      <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
        <div className="rounded border border-[#333333] bg-[#202020] p-2.5">
          <p className="font-mono text-[9px] uppercase tracking-wider text-[#737373]">Parameters</p>
          <p className="mt-1 font-mono text-sm text-[#F2F2F2]">{compactNumber(record.parameter_count)}</p>
        </div>
        <div className="rounded border border-[#333333] bg-[#202020] p-2.5">
          <p className="font-mono text-[9px] uppercase tracking-wider text-[#737373]">Architecture</p>
          <p className="mt-1 truncate text-sm text-[#F2F2F2]">{record.architecture || "—"}</p>
        </div>
        <div className="rounded border border-[#333333] bg-[#202020] p-2.5">
          <p className="font-mono text-[9px] uppercase tracking-wider text-[#737373]">Attempts</p>
          <p className="mt-1 font-mono text-sm text-[#F2F2F2]">{attempts.length}</p>
        </div>
        <div className="rounded border border-[#333333] bg-[#202020] p-2.5">
          <p className="font-mono text-[9px] uppercase tracking-wider text-[#737373]">Insights</p>
          <p className="mt-1 font-mono text-sm text-[#F2F2F2]">{(document.recommendations || []).length}</p>
        </div>
      </div>

      {!!record.issue_tags.length && (
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="font-mono text-[9px] uppercase tracking-wider text-[#737373]">Issues</span>
          {record.issue_tags.map((issue) => (
            <Badge key={issue} className="border-[#404040] bg-[#1B1B1B] text-[#D4D4D4]">
              {ISSUE_LABEL[issue] || issue}
            </Badge>
          ))}
          {record.tags.map((tag) => (
            <Badge key={tag} className="border-[#333333] bg-transparent text-[#737373]">#{tag}</Badge>
          ))}
        </div>
      )}

      <div className="grid grid-cols-1 gap-4 xl:grid-cols-[minmax(0,1fr)_360px]">
        <div className="space-y-4">
          <section className="rounded-lg border border-[#333333] bg-[#202020] p-4">
            <h2 className="font-mono text-[10px] font-semibold uppercase tracking-wider text-[#D4D4D4]">The experiment</h2>
            <dl className="mt-3 space-y-2">
              {Object.entries({
                Dataset: setup.dataset_name,
                "Dataset size": setup.dataset_size,
                "Batch size": setup.batch_size,
                "Gradient accumulation": setup.grad_accumulation,
                "Effective batch": setup.effective_batch_size,
                "Learning rate": setup.learning_rate,
                Optimizer: setup.optimizer,
                Scheduler: setup.scheduler,
                "Weight decay": setup.weight_decay,
                "Gradient clipping": setup.grad_clip,
                "Sequence length": setup.sequence_length,
                Precision: setup.precision,
                "Hardware observed": setup.hardware,
              })
                .filter(([, value]) => value)
                .map(([label, value]) => (
                  <div key={label} className="flex items-baseline justify-between gap-3 border-b border-[#262626] pb-1.5">
                    <dt className="text-[10px] text-[#737373]">{label}</dt>
                    <dd className="text-right font-mono text-[11px] text-[#D4D4D4]">{value}</dd>
                  </div>
                ))}
            </dl>
            {!Object.values(setup).some(Boolean) && <div className="mt-2"><EmptyLine>No setup fields were recorded.</EmptyLine></div>}
            {setup.notes && <p className="mt-3 whitespace-pre-wrap border-t border-[#262626] pt-2 text-[11px] leading-relaxed text-[#A3A3A3]">{setup.notes}</p>}
          </section>

          <section className="rounded-lg border border-[#333333] bg-[#202020] p-4 space-y-4">
            <h2 className="font-mono text-[10px] font-semibold uppercase tracking-wider text-[#D4D4D4]">What happened</h2>
            <div>
              <h3 className="mb-1 font-mono text-[9px] uppercase tracking-wider text-[#737373]">Expected</h3>
              <Prose value={observations.expected} />
            </div>
            <div>
              <h3 className="mb-1 font-mono text-[9px] uppercase tracking-wider text-[#737373]">Actual</h3>
              <Prose value={observations.actual} />
            </div>
            {!!observations.symptoms?.filter(Boolean).length && (
              <div>
                <h3 className="mb-1 font-mono text-[9px] uppercase tracking-wider text-[#737373]">Symptoms</h3>
                <ul className="list-inside list-disc space-y-1 text-[11px] leading-relaxed text-[#D4D4D4]">
                  {observations.symptoms.filter(Boolean).map((symptom, index) => <li key={index}>{symptom}</li>)}
                </ul>
              </div>
            )}
            {observations.suspected_cause && (
              <div>
                <h3 className="mb-1 font-mono text-[9px] uppercase tracking-wider text-[#737373]">Suspected cause (hypothesis)</h3>
                <Prose value={observations.suspected_cause} />
              </div>
            )}
            {!!observations.metric_evidence?.length && (
              <div className="overflow-hidden rounded border border-[#333333]">
                <table className="w-full text-left text-[11px]">
                  <thead className="bg-[#1B1B1B] font-mono text-[9px] uppercase tracking-wider text-[#737373]">
                    <tr>
                      <th className="px-2.5 py-1.5">Metric</th>
                      <th className="px-2.5 py-1.5">Observed</th>
                      <th className="px-2.5 py-1.5 text-right">Step</th>
                    </tr>
                  </thead>
                  <tbody>
                    {observations.metric_evidence.map((evidence, index) => (
                      <tr key={index} className="border-t border-[#262626]">
                        <td className="px-2.5 py-1.5 text-[#A3A3A3]">{evidence.label}</td>
                        <td className="px-2.5 py-1.5 font-mono text-[#F2F2F2]">{evidence.value}</td>
                        <td className="px-2.5 py-1.5 text-right font-mono text-[#737373]">{evidence.step ?? "—"}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </section>

          <section className="rounded-lg border border-[#333333] bg-[#202020] p-4 space-y-3">
            <h2 className="font-mono text-[10px] font-semibold uppercase tracking-wider text-[#D4D4D4]">What changed</h2>
            <Prose value={solution.changes} />
            <div className="grid grid-cols-1 gap-3 border-t border-[#262626] pt-3 sm:grid-cols-[minmax(0,1fr)_180px]">
              <div>
                <h3 className="mb-1 font-mono text-[9px] uppercase tracking-wider text-[#737373]">Result</h3>
                <Prose value={solution.experiment_result} />
              </div>
              <div>
                <h3 className="mb-1 font-mono text-[9px] uppercase tracking-wider text-[#737373]">Did it work?</h3>
                <Badge className={solution.worked === "yes" ? OUTCOME_TONE.success : solution.worked === "no" ? OUTCOME_TONE.failure : OUTCOME_TONE.mixed}>
                  {WORKED_LABELS[solution.worked || "unknown"]}
                </Badge>
              </div>
            </div>
            {solution.alternative && (
              <div className="rounded border border-[#333333] bg-[#1B1B1B] p-2.5">
                <h3 className="mb-1 font-mono text-[9px] uppercase tracking-wider text-[#737373]">What to try instead</h3>
                <Prose value={solution.alternative} />
              </div>
            )}
          </section>

          <section className="rounded-lg border border-[rgba(212,212,212,0.18)] bg-[#242424] p-4">
            <h2 className="font-mono text-[10px] font-semibold uppercase tracking-wider text-[#D4D4D4]">Key takeaway</h2>
            <p className="mt-2 whitespace-pre-wrap text-[13px] leading-relaxed text-[#F2F2F2]">
              {document.takeaway?.trim() || "No takeaway written yet."}
            </p>
          </section>

          <section className="rounded-lg border border-[#333333] bg-[#202020] p-4">
            <div className="flex items-center justify-between gap-2">
              <h2 className="font-mono text-[10px] font-semibold uppercase tracking-wider text-[#D4D4D4]">Reusable insights</h2>
              <span className="text-[9px] text-[#737373]">Evidence is labeled, not implied</span>
            </div>
            {(document.recommendations || []).length === 0 ? (
              <div className="mt-3"><EmptyLine>No reusable insight recorded.</EmptyLine></div>
            ) : (
              <div className="mt-3 space-y-2">
                {(document.recommendations || []).map((recommendation, index) => (
                  <div key={recommendation.id || index} className="rounded border border-[#333333] bg-[#1B1B1B] p-3">
                    <div className="flex flex-wrap items-center gap-1.5">
                      <Badge className={EVIDENCE_TONE[recommendation.evidence_level] || EVIDENCE_TONE.personal_observation}>
                        {EVIDENCE_LABELS[recommendation.evidence_level] || recommendation.evidence_level}
                      </Badge>
                      {(recommendation.issue_tags || []).map((issue) => (
                        <Badge key={issue} className="border-[#333333] bg-transparent text-[#737373]">{ISSUE_LABEL[issue] || issue}</Badge>
                      ))}
                    </div>
                    <p className="mt-2 text-[12px] leading-relaxed text-[#D4D4D4]">{recommendation.text}</p>
                    <p className="mt-1.5 text-[9px] leading-relaxed text-[#666666]">{EVIDENCE_HINTS[recommendation.evidence_level]}</p>
                  </div>
                ))}
              </div>
            )}
          </section>

          {attempts.length > 0 && (
            <section className="rounded-lg border border-[#333333] bg-[#202020] p-4">
              <div className="flex items-center gap-2">
                <GitCompareArrows className="h-4 w-4 text-[#737373]" />
                <h2 className="font-mono text-[10px] font-semibold uppercase tracking-wider text-[#D4D4D4]">Attempts and comparison</h2>
              </div>
              <div className="mt-3 grid grid-cols-1 gap-2 sm:grid-cols-2">
                <div>
                  <label className="mb-1 block font-mono text-[9px] uppercase tracking-wider text-[#737373]">Before</label>
                  <select className="input" value={beforeIndex} onChange={(event) => setBeforeIndex(Number(event.target.value))}>
                    {attempts.map((attempt, index) => <option key={index} value={index}>{attempt.label}</option>)}
                  </select>
                </div>
                <div>
                  <label className="mb-1 block font-mono text-[9px] uppercase tracking-wider text-[#737373]">After</label>
                  <select className="input" value={afterIndex} onChange={(event) => setAfterIndex(Number(event.target.value))}>
                    {attempts.map((attempt, index) => <option key={index} value={index}>{attempt.label}</option>)}
                  </select>
                </div>
              </div>

              <div className="mt-3 grid grid-cols-1 gap-2 sm:grid-cols-2">
                {[attempts[beforeIndex], attempts[afterIndex]].map((attempt, index) => attempt && (
                  <div key={index} className="rounded border border-[#333333] bg-[#1B1B1B] p-2.5">
                    <div className="flex flex-wrap items-center gap-1.5">
                      <span className="text-[11px] font-medium text-[#F2F2F2]">{attempt.label}</span>
                      <Badge className={OUTCOME_TONE[attempt.outcome]}>{OUTCOME_LABELS[attempt.outcome]}</Badge>
                      {attempt.illustrative && <Badge className="border-[rgba(250,204,21,0.28)] bg-[rgba(250,204,21,0.06)] text-[#facc15]">illustrative</Badge>}
                      {attempt.run_id && <Badge className={attempt.run_available ? "border-[#404040] text-[#A3A3A3]" : "border-[rgba(250,204,21,0.25)] text-[#facc15]"}>{attempt.run_available ? "run linked" : "run unavailable"}</Badge>}
                    </div>
                    {attempt.run_id && <p className="mt-1 font-mono text-[9px] text-[#737373]">{attempt.run_id}</p>}
                    {attempt.observations && <p className="mt-1.5 whitespace-pre-wrap text-[10px] leading-relaxed text-[#A3A3A3]">{attempt.observations}</p>}
                    {!!Object.keys(attempt.setup || {}).length && (
                      <dl className="mt-2 space-y-1">
                        {Object.entries(attempt.setup || {}).map(([key, value]) => (
                          <div key={key} className="flex justify-between gap-2 text-[9px]">
                            <dt className="text-[#737373]">{key.replace(/_/g, " ")}</dt>
                            <dd className="font-mono text-[#D4D4D4]">{value}</dd>
                          </div>
                        ))}
                      </dl>
                    )}
                    {!!Object.keys(attempt.metrics_summary || {}).length && (
                      <dl className="mt-2 space-y-1 border-t border-[#262626] pt-1.5">
                        {Object.entries(attempt.metrics_summary || {}).map(([key, value]) => (
                          <div key={key} className="flex justify-between gap-2 text-[9px]">
                            <dt className="text-[#737373]">{key.replace(/_/g, " ")}</dt>
                            <dd className="font-mono text-[#D4D4D4]">{metricNumber(value)}</dd>
                          </div>
                        ))}
                      </dl>
                    )}
                  </div>
                ))}
              </div>

              <div className="mt-3 rounded border border-[#333333] bg-[#1B1B1B] p-3">
                <h3 className="font-mono text-[9px] uppercase tracking-wider text-[#737373]">What changed</h3>
                {comparison.changes.length === 0 ? (
                  <p className="mt-1 text-[11px] text-[#737373]">No setup differences were recorded between these attempts.</p>
                ) : (
                  <div className="mt-2 overflow-hidden rounded border border-[#333333]">
                    <table className="w-full text-left text-[10px]">
                      <thead className="bg-[#242424] font-mono uppercase tracking-wider text-[#737373]">
                        <tr><th className="px-2 py-1.5">Field</th><th className="px-2 py-1.5">Before</th><th className="px-2 py-1.5">After</th></tr>
                      </thead>
                      <tbody>
                        {comparison.changes.map((change) => (
                          <tr key={change.field} className="border-t border-[#262626]">
                            <td className="px-2 py-1.5 text-[#A3A3A3]">{change.field}</td>
                            <td className="px-2 py-1.5 font-mono text-[#D4D4D4]">{change.before}</td>
                            <td className="px-2 py-1.5 font-mono text-[#D4D4D4]">{change.after}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
                {comparison.metricChanges.length > 0 && (
                  <div className="mt-2 overflow-hidden rounded border border-[#333333]">
                    <table className="w-full text-left text-[10px]">
                      <thead className="bg-[#242424] font-mono uppercase tracking-wider text-[#737373]">
                        <tr><th className="px-2 py-1.5">Recorded metric</th><th className="px-2 py-1.5">Before</th><th className="px-2 py-1.5">After</th><th className="px-2 py-1.5 text-right">Δ</th></tr>
                      </thead>
                      <tbody>
                        {comparison.metricChanges.map((metric) => (
                          <tr key={metric.metric} className="border-t border-[#262626]">
                            <td className="px-2 py-1.5 capitalize text-[#A3A3A3]">{metric.metric}</td>
                            <td className="px-2 py-1.5 font-mono text-[#D4D4D4]">{metric.before}</td>
                            <td className="px-2 py-1.5 font-mono text-[#D4D4D4]">{metric.after}</td>
                            <td className={"px-2 py-1.5 text-right font-mono " + (metric.delta === null ? "text-[#737373]" : metric.delta < 0 ? "text-[#4ade80]" : "text-[#f87171]")}>
                              {metric.delta === null ? "—" : (metric.delta > 0 ? "+" : "") + metricNumber(metric.delta)}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
                <p className="mt-2 flex items-start gap-1.5 text-[9px] leading-relaxed text-[#facc15]">
                  <TriangleAlert className="mt-0.5 h-3 w-3 shrink-0" />
                  {comparison.warning}
                </p>
              </div>
            </section>
          )}

          {!!record.related?.length && (
            <section className="rounded-lg border border-[#333333] bg-[#202020] p-4">
              <h2 className="font-mono text-[10px] font-semibold uppercase tracking-wider text-[#D4D4D4]">Related lessons</h2>
              <div className="mt-2 space-y-1.5">
                {record.related.map((related) => (
                  <button key={related.id} type="button" onClick={() => onOpenRelated(related.id)} className="flex w-full items-start justify-between gap-3 rounded border border-transparent px-2 py-1.5 text-left hover:border-[#333333] hover:bg-[#262626]">
                    <span className="min-w-0">
                      <span className="block truncate text-[11px] text-[#D4D4D4]">{related.title}</span>
                      <span className="block text-[9px] text-[#737373]">{related.relation}</span>
                    </span>
                    {related.is_example && <Badge className="shrink-0 border-[rgba(250,204,21,0.25)] text-[#facc15]">example</Badge>}
                  </button>
                ))}
              </div>
            </section>
          )}
        </div>

        <aside className="space-y-3">
          {auto && (
            <div className="rounded-lg border border-[rgba(96,165,250,0.24)] bg-[rgba(96,165,250,0.03)] p-3">
              <div className="flex items-center justify-between gap-2">
                <h2 className="font-mono text-[10px] font-semibold uppercase tracking-wider text-[#93c5fd]">Captured from run</h2>
                <Badge className="border-[rgba(96,165,250,0.28)] bg-[rgba(96,165,250,0.06)] text-[#93c5fd]">automatic</Badge>
              </div>
              <p className="mt-1.5 text-[9px] leading-relaxed text-[#737373]">
                Recorded values, separate from what you wrote. Missing fields were not invented.
              </p>
              <dl className="mt-2 space-y-1.5 text-[10px]">
                {[
                  ["Run", auto.run_id],
                  ["Status", auto.status],
                  ["Dataset", auto.dataset?.name],
                  ["Dataset tokens", auto.dataset?.token_count !== undefined ? compactNumber(auto.dataset?.token_count) : undefined],
                  ["Dataset samples", auto.dataset?.sample_count !== undefined ? compactNumber(auto.dataset?.sample_count) : undefined],
                  ["Best val loss", auto.metrics_summary?.best_val_loss !== undefined ? metricNumber(auto.metrics_summary.best_val_loss) : undefined],
                  ["Final train loss", auto.metrics_summary?.last_train_loss !== undefined ? metricNumber(auto.metrics_summary.last_train_loss) : undefined],
                  ["Max grad norm", auto.metrics_summary?.max_grad_norm !== undefined ? metricNumber(auto.metrics_summary.max_grad_norm, 3) : undefined],
                  ["Peak VRAM", auto.metrics_summary?.peak_vram_gb !== undefined ? metricNumber(auto.metrics_summary.peak_vram_gb, 2) + " GB" : undefined],
                  ["Steps recorded", auto.metrics_summary?.first_step !== undefined ? String(auto.metrics_summary.first_step) + " → " + String(auto.metrics_summary.last_step) : undefined],
                ]
                  .filter(([, value]) => value !== undefined && value !== null && value !== "")
                  .map(([label, value]) => (
                    <div key={String(label)} className="flex justify-between gap-2">
                      <dt className="text-[#737373]">{label}</dt>
                      <dd className="max-w-[170px] truncate text-right font-mono text-[#D4D4D4]" title={String(value)}>{value}</dd>
                    </div>
                  ))}
              </dl>
              {auto.dataset && auto.dataset.file_available === false && (
                <p className="mt-2 rounded border border-[rgba(250,204,21,0.24)] bg-[rgba(250,204,21,0.05)] px-2 py-1.5 text-[9px] leading-relaxed text-[#facc15]">
                  Dataset files are not currently available on disk. The recorded metadata is kept, but it cannot be re-read.
                </p>
              )}
              {!!auto.signals?.length && (
                <div className="mt-3 border-t border-[rgba(96,165,250,0.18)] pt-2">
                  <p className="font-mono text-[9px] uppercase tracking-wider text-[#737373]">Descriptive signals</p>
                  <ul className="mt-1 space-y-1">
                    {auto.signals.map((signal) => (
                      <li key={signal.key} className="text-[10px] leading-relaxed text-[#A3A3A3]">
                        <span className="text-[#D4D4D4]">{signal.label}:</span> {signal.detail}
                      </li>
                    ))}
                  </ul>
                  <p className="mt-1 text-[9px] italic text-[#666666]">Signals describe recorded values. They are not a diagnosis or proof of cause.</p>
                </div>
              )}
              {!!auto.log_excerpt?.length && (
                <details className="mt-3 border-t border-[rgba(96,165,250,0.18)] pt-2">
                  <summary className="cursor-pointer font-mono text-[9px] uppercase tracking-wider text-[#737373]">Log excerpt</summary>
                  <pre className="mt-1 max-h-40 overflow-auto whitespace-pre-wrap rounded bg-[#141414] p-2 font-mono text-[9px] leading-relaxed text-[#A3A3A3]">{auto.log_excerpt.join("\n")}</pre>
                </details>
              )}
              {!!auto.limitations?.length && (
                <div className="mt-3 border-t border-[rgba(96,165,250,0.18)] pt-2">
                  <p className="flex items-center gap-1 font-mono text-[9px] uppercase tracking-wider text-[#facc15]"><TriangleAlert className="h-3 w-3" /> Limitations</p>
                  <ul className="mt-1 list-inside list-disc space-y-1 text-[9px] leading-relaxed text-[#737373]">
                    {auto.limitations.map((limitation, index) => <li key={index}>{limitation}</li>)}
                  </ul>
                </div>
              )}
            </div>
          )}

          <div className="rounded-lg border border-[#333333] bg-[#202020] p-3">
            <h2 className="font-mono text-[10px] font-semibold uppercase tracking-wider text-[#D4D4D4]">Record</h2>
            <dl className="mt-2 space-y-1.5 text-[10px]">
              <div className="flex justify-between gap-2"><dt className="text-[#737373]">Created</dt><dd className="text-[#A3A3A3]">{formatDate(record.created_at)}</dd></div>
              <div className="flex justify-between gap-2"><dt className="text-[#737373]">Updated</dt><dd className="text-[#A3A3A3]">{formatDate(record.updated_at)}</dd></div>
              <div className="flex justify-between gap-2"><dt className="text-[#737373]">Revisions</dt><dd className="font-mono text-[#A3A3A3]">{record.revision_count ?? 1}</dd></div>
              <div className="flex justify-between gap-2"><dt className="text-[#737373]">Source</dt><dd className="text-[#A3A3A3]">{record.source_kind === "run" ? "training run" : record.source_kind}</dd></div>
            </dl>
          </div>

          <div className="rounded-lg border border-[#333333] bg-[#1B1B1B] p-3">
            <div className="flex items-start gap-2">
              <Info className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#737373]" />
              <p className="text-[10px] leading-relaxed text-[#737373]">
                A lesson records what one experiment taught you. A repeated pattern is stronger than a single failure, and an experimentally validated recommendation is stronger still.
              </p>
            </div>
          </div>
        </aside>
      </div>
    </div>
  );
};

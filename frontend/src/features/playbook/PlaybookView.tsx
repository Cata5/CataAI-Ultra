"use client";

import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  BookOpenCheck,
  CheckCircle2,
  FlaskConical,
  Layers,
  Plus,
  RefreshCw,
  Search,
  Sparkles,
  Target,
  XCircle,
} from "lucide-react";
import { api } from "@/services/api";
import { Button } from "@/components/ui/Button";
import { ConfirmDialog } from "@/components/ui/ConfirmDialog";
import { EmptyState } from "@/components/ui/EmptyState";
import { InlineAlert } from "@/components/ui/InlineAlert";
import { LoadingState } from "@/components/ui/LoadingState";
import { MetricCard } from "@/components/ui/MetricCard";
import type { LessonFilters, LessonListResponse, LessonRecord, LessonSummary } from "@/types/api";
import { LessonDetail } from "./LessonDetail";
import { LessonEditor } from "./LessonEditor";
import { InsightsPanel } from "./InsightsPanel";
import {
  ISSUE_OPTIONS,
  OUTCOME_LABELS,
  type LessonDraft,
  downloadText,
  draftFromRecord,
  draftFromSource,
  emptyDraft,
  payloadFromDraft,
} from "./playbookUtils";

type ViewMode = "all" | "mine" | "examples";
type Mode = "browse" | "create" | "edit";

const ISSUE_LABEL = Object.fromEntries(ISSUE_OPTIONS.map((issue) => [issue.value, issue.label]));
const OUTCOME_TONE: Record<string, string> = {
  success: "border-[rgba(74,222,128,0.3)] bg-[rgba(74,222,128,0.07)] text-[#4ade80]",
  failure: "border-[rgba(248,113,113,0.3)] bg-[rgba(248,113,113,0.07)] text-[#f87171]",
  mixed: "border-[rgba(250,204,21,0.28)] bg-[rgba(250,204,21,0.07)] text-[#facc15]",
  unknown: "border-[#404040] bg-[#262626] text-[#A3A3A3]",
};

function SummaryBadge({ children, className = "" }: { children: React.ReactNode; className?: string }) {
  return (
    <span className={"inline-flex items-center rounded border px-1.5 py-0.5 text-[8px] font-mono uppercase tracking-wider " + className}>
      {children}
    </span>
  );
}

function LessonCard({
  lesson,
  active,
  onClick,
  onTag,
}: {
  lesson: LessonSummary;
  active: boolean;
  onClick: () => void;
  onTag: (tag: string) => void;
}) {
  return (
    <article
      className={
        "group cursor-pointer rounded-lg border p-3 transition-colors " +
        (active
          ? "border-[#525252] bg-[#262626]"
          : "border-[#333333] bg-[#202020] hover:border-[#404040] hover:bg-[#242424]")
      }
      onClick={onClick}
    >
      <div className="flex flex-wrap items-center gap-1.5">
        <SummaryBadge className={OUTCOME_TONE[lesson.outcome]}>{OUTCOME_LABELS[lesson.outcome]}</SummaryBadge>
        {lesson.status === "draft" && <SummaryBadge className="border-[#404040] text-[#A3A3A3]">draft</SummaryBadge>}
        {lesson.status === "archived" && <SummaryBadge className="border-[#404040] text-[#737373]">archived</SummaryBadge>}
        {lesson.is_example && (
          <SummaryBadge className="border-[rgba(250,204,21,0.3)] bg-[rgba(250,204,21,0.07)] text-[#facc15]">
            educational example
          </SummaryBadge>
        )}
        {lesson.source_kind === "run" && (
          <span className="ml-auto inline-flex items-center gap-1 text-[9px] text-[#737373]" title={"Captured from " + lesson.source_run_id}>
            <FlaskConical className="h-3 w-3" />
          </span>
        )}
      </div>
      <h3 className="mt-1.5 text-[12px] font-medium leading-snug text-[#F2F2F2]">{lesson.title}</h3>
      {lesson.takeaway && <p className="mt-1 line-clamp-2 text-[10px] leading-relaxed text-[#A3A3A3]">{lesson.takeaway}</p>}
      <div className="mt-2 flex flex-wrap items-center gap-x-2 gap-y-1 text-[9px] text-[#737373]">
        <span className="truncate">{lesson.category}</span>
        {lesson.model_name && <span className="truncate">· {lesson.model_name}</span>}
        <span>· {lesson.recommendation_count || 0} insights</span>
        {!!lesson.attempt_count && <span>· {lesson.attempt_count} attempts</span>}
      </div>
      {!!lesson.tags.length && (
        <div className="mt-1.5 flex flex-wrap gap-1">
          {lesson.tags.slice(0, 4).map((tag) => (
            <button
              key={tag}
              type="button"
              className="rounded border border-[#333333] px-1.5 py-0.5 text-[8px] text-[#737373] hover:border-[#525252] hover:text-[#D4D4D4]"
              onClick={(event) => {
                event.stopPropagation();
                onTag(tag);
              }}
            >
              #{tag}
            </button>
          ))}
        </div>
      )}
    </article>
  );
}

export const PlaybookView: React.FC<{ embedded?: boolean }> = ({ embedded = false }) => {
  const [filters, setFilters] = useState<LessonFilters>({});
  const [search, setSearch] = useState("");
  const [debouncedSearch, setDebouncedSearch] = useState("");
  const [viewMode, setViewMode] = useState<ViewMode>("all");
  const [includeArchived, setIncludeArchived] = useState(false);
  const [response, setResponse] = useState<LessonListResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [listError, setListError] = useState<string | null>(null);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [record, setRecord] = useState<LessonRecord | null>(null);
  const [recordLoading, setRecordLoading] = useState(false);
  const [mode, setMode] = useState<Mode>("browse");
  const [draft, setDraft] = useState<LessonDraft>(() => emptyDraft());
  const [saving, setSaving] = useState(false);
  const [busy, setBusy] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [showInsights, setShowInsights] = useState(false);
  const [sourceLoading, setSourceLoading] = useState(false);
  const [refreshKey, setRefreshKey] = useState(0);
  const [isRefreshing, setIsRefreshing] = useState(false);
  const handledInitial = useRef(false);
  const recordRequest = useRef(0);

  const syncUrl = useCallback(
    (query = "") => {
      const tab = embedded ? "tab=notes" : "";
      const qs = [tab, query].filter(Boolean).join("&");
      window.history.replaceState(null, "", qs ? "/playbook?" + qs : "/playbook");
    },
    [embedded],
  );

  useEffect(() => {
    const timer = window.setTimeout(() => setDebouncedSearch(search.trim()), 250);
    return () => window.clearTimeout(timer);
  }, [search]);

  useEffect(() => {
    if (!notice) return;
    const timer = window.setTimeout(() => setNotice(null), 5000);
    return () => window.clearTimeout(timer);
  }, [notice]);

  const effectiveFilters = useMemo<LessonFilters>(() => ({
    ...filters,
    q: debouncedSearch,
    include_examples: viewMode !== "mine",
    examples_only: viewMode === "examples",
    include_archived: includeArchived,
    limit: 500,
  }), [filters, debouncedSearch, viewMode, includeArchived]);

  const loadList = useCallback(async (showSpinner = false) => {
    if (showSpinner) setIsRefreshing(true);
    try {
      const next = await api.listLessons(effectiveFilters);
      setResponse(next);
      setListError(null);
    } catch (err) {
      setListError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
      setIsRefreshing(false);
    }
  }, [effectiveFilters]);

  useEffect(() => {
    setLoading(true);
    loadList();
  }, [loadList, refreshKey]);

  const openLesson = useCallback(async (id: string, updateUrl = true) => {
    setMode("browse");
    setSelectedId(id);
    setRecordLoading(true);
    setActionError(null);
    const request = ++recordRequest.current;
    try {
      const next = await api.getLesson(id);
      if (request !== recordRequest.current) return;
      setRecord(next);
      if (updateUrl) syncUrl("lesson=" + encodeURIComponent(id));
      if (window.matchMedia("(max-width: 1023px)").matches) {
        window.requestAnimationFrame(() => window.scrollTo({ top: 0, behavior: "smooth" }));
      }
    } catch (err) {
      if (request !== recordRequest.current) return;
      setActionError(err instanceof Error ? err.message : String(err));
    } finally {
      if (request === recordRequest.current) setRecordLoading(false);
    }
  }, []);

  useEffect(() => {
    if (handledInitial.current) return;
    handledInitial.current = true;
    const params = new URLSearchParams(window.location.search);
    const fromRun = params.get("from_run");
    const lessonId = params.get("lesson");
    if (fromRun) {
      setSourceLoading(true);
      setMode("create");
      api
        .getLessonSource(fromRun)
        .then((source) => {
          setDraft(draftFromSource(source));
          setRecord(null);
          setSelectedId(null);
          syncUrl("from_run=" + encodeURIComponent(fromRun));
        })
        .catch((err) => {
          setActionError(err instanceof Error ? err.message : String(err));
          setNotice("Could not capture the run. You can still write a manual lesson.");
          setDraft(emptyDraft());
          setMode("create");
        })
        .finally(() => setSourceLoading(false));
    } else if (lessonId) {
      openLesson(lessonId);
    }
  }, [openLesson, syncUrl]);

  useEffect(() => {
    if (mode !== "browse" || record || selectedId || !response?.lessons.length) return;
    if (handledInitial.current && new URLSearchParams(window.location.search).get("from_run")) return;
    if (window.matchMedia("(min-width: 1024px)").matches) {
      openLesson(response.lessons[0].id);
    }
  }, [response, mode, record, selectedId, openLesson]);

  const refresh = () => {
    setRefreshKey((value) => value + 1);
  };

  const startNew = () => {
    setMode("create");
    setRecord(null);
    setSelectedId(null);
    setDraft(emptyDraft());
    setActionError(null);
    syncUrl();
  };

  const startEdit = () => {
    if (!record || record.is_example) return;
    setDraft(draftFromRecord(record));
    setMode("edit");
    setActionError(null);
  };

  const cancelEditor = () => {
    setMode("browse");
    if (selectedId) openLesson(selectedId, false);
    else if (record) setRecord(record);
  };

  const saveLesson = async (status: "draft" | "published") => {
    setSaving(true);
    setActionError(null);
    try {
      const nextDraft = { ...draft, status };
      const payload = payloadFromDraft(nextDraft);
      const saved = draft.id
        ? await api.updateLesson(draft.id, payload)
        : await api.createLesson(payload);
      setRecord(saved);
      setSelectedId(saved.id);
      setDraft(draftFromRecord(saved));
      setMode("browse");
      setNotice(status === "published" ? "Lesson published. It is now part of your playbook." : "Draft saved.");
      syncUrl("lesson=" + encodeURIComponent(saved.id));
      refresh();
    } catch (err) {
      setActionError(err instanceof Error ? err.message : String(err));
    } finally {
      setSaving(false);
    }
  };

  const duplicateLesson = async () => {
    if (!record) return;
    setBusy(true);
    setActionError(null);
    try {
      const copy = await api.duplicateLesson(record.id);
      setRecord(copy);
      setSelectedId(copy.id);
      setMode("browse");
      setNotice("Created an editable copy.");
      syncUrl("lesson=" + encodeURIComponent(copy.id));
      refresh();
    } catch (err) {
      setActionError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const archiveLesson = async (archived: boolean) => {
    if (!record) return;
    setBusy(true);
    setActionError(null);
    try {
      const updated = await api.archiveLesson(record.id, archived);
      setRecord(updated);
      setNotice(archived ? "Lesson archived." : "Lesson restored.");
      refresh();
    } catch (err) {
      setActionError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const deleteLesson = async () => {
    if (!record) return;
    setBusy(true);
    setActionError(null);
    try {
      await api.deleteLesson(record.id);
      setConfirmDelete(false);
      setRecord(null);
      setSelectedId(null);
      setNotice("Lesson deleted.");
      syncUrl();
      refresh();
    } catch (err) {
      setActionError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const exportLesson = async (format: "markdown" | "json") => {
    if (!record) return;
    setBusy(true);
    setActionError(null);
    try {
      const result = await api.exportLesson(record.id, format);
      downloadText(
        result.filename,
        result.content,
        format === "json" ? "application/json" : "text/markdown"
      );
      setNotice("Export downloaded.");
    } catch (err) {
      setActionError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const setFilter = (key: keyof LessonFilters, value: string) => {
    setFilters((prev) => ({ ...prev, [key]: value }));
  };

  const clearFilters = () => {
    setFilters({});
    setSearch("");
    setDebouncedSearch("");
    setViewMode("all");
    setIncludeArchived(false);
  };

  const activeFilterCount =
    Object.entries(filters).filter(([, value]) => Boolean(value)).length +
    (search.trim() ? 1 : 0) +
    (includeArchived ? 1 : 0) +
    (viewMode !== "all" ? 1 : 0);

  const stats = response?.stats;
  const lessons = response?.lessons || [];
  const realLessons = lessons.filter((lesson) => !lesson.is_example);
  const exampleLessons = lessons.filter((lesson) => lesson.is_example);
  const facets = response?.facets;

  const renderLessonList = (items: LessonSummary[]) => (
    <div className="space-y-2">
      {items.map((lesson) => (
        <LessonCard
          key={lesson.id}
          lesson={lesson}
          active={lesson.id === selectedId}
          onClick={() => openLesson(lesson.id)}
          onTag={(tag) => setFilter("tag", tag)}
        />
      ))}
    </div>
  );

  if (mode === "create" || mode === "edit") {
    if (sourceLoading) return <LoadingState message="Capturing recorded run values..." hint="Reading the run row, metrics, dataset metadata, and any matching log lines." />;
    return (
      <div className="space-y-3">
        <LessonEditor
          draft={draft}
          onChange={setDraft}
          onSave={saveLesson}
          onCancel={cancelEditor}
          saving={saving}
          error={actionError}
        />
      </div>
    );
  }

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          {!embedded && <p className="font-mono text-[9px] uppercase tracking-[0.22em] text-[#737373]">Training Playbook</p>}
          <h1 className="mt-1 text-xl font-semibold tracking-tight text-[#F2F2F2]">{embedded ? "Field Notes" : "Lessons Learned"}</h1>
          <p className="mt-1 max-w-2xl text-[11px] leading-relaxed text-[#A3A3A3]">
            {embedded
              ? "Turn experiments into reusable evidence. Separate general best practice from verified runs and personal hypotheses."
              : "Every training run should produce more than a model. It should produce knowledge."}
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-1.5">
          <Button variant="secondary" size="sm" onClick={() => setShowInsights(true)} icon={<BookOpenCheck className="h-3.5 w-3.5" />}>
            Reusable insights
          </Button>
          <button type="button" onClick={() => { setLoading(true); loadList(true); }} className="btn btn-ghost btn-sm" disabled={isRefreshing} title="Refresh lessons">
            <RefreshCw className={"h-3.5 w-3.5 " + (isRefreshing ? "animate-spin" : "")} /> Refresh
          </button>
          <Button variant="primary" size="sm" onClick={startNew} icon={<Plus className="h-3.5 w-3.5" />}>
            New lesson
          </Button>
        </div>
      </div>

      {notice && <InlineAlert tone="success" message={notice} onDismiss={() => setNotice(null)} />}
      {actionError && <InlineAlert tone="error" title="Lesson action failed" message={actionError} onDismiss={() => setActionError(null)} />}
      {listError && <InlineAlert tone="error" title="Could not load the playbook" message={listError} action={<button type="button" className="btn btn-secondary btn-sm" onClick={refresh}>Retry</button>} />}

      <div className="grid grid-cols-2 gap-2 lg:grid-cols-4">
        <MetricCard
          title="Documented experiments"
          value={stats?.documented_experiments ?? 0}
          subtitle="unique runs or manual references"
          icon={<FlaskConical className="h-3.5 w-3.5" />}
          loading={loading}
          hint="Unique training runs referenced by lessons, plus manual lessons that do not cite a run."
        />
        <MetricCard
          title="Successful experiments"
          value={stats?.successful_experiments ?? 0}
          subtitle="with a successful lesson outcome"
          icon={<CheckCircle2 className="h-3.5 w-3.5" />}
          loading={loading}
        />
        <MetricCard
          title="Failed experiments"
          value={stats?.failed_experiments ?? 0}
          subtitle="kept as useful evidence"
          icon={<XCircle className="h-3.5 w-3.5" />}
          loading={loading}
        />
        <MetricCard
          title="Lessons created"
          value={stats?.lessons_created ?? 0}
          subtitle={(stats?.published ?? 0) + " published · " + (stats?.drafts ?? 0) + " drafts"}
          icon={<Layers className="h-3.5 w-3.5" />}
          loading={loading}
        />
      </div>

      {(stats?.top_problems?.length || stats?.examples) && (
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="inline-flex items-center gap-1 font-mono text-[9px] uppercase tracking-wider text-[#737373]">
            <Target className="h-3 w-3" /> Recurring problems
          </span>
          {(stats?.top_problems || []).map((problem) => (
            <button
              key={problem.issue}
              type="button"
              onClick={() => setFilter("issue", problem.issue)}
              className={"rounded border px-1.5 py-0.5 text-[9px] transition-colors " + (filters.issue === problem.issue ? "border-[#737373] bg-[#333333] text-[#F2F2F2]" : "border-[#333333] bg-[#1B1B1B] text-[#A3A3A3] hover:border-[#525252]")}
            >
              {ISSUE_LABEL[problem.issue] || problem.issue} <span className="font-mono text-[#737373]">{problem.count}</span>
            </button>
          ))}
          {!!stats?.examples && (
            <button
              type="button"
              onClick={() => { clearFilters(); setViewMode("examples"); }}
              className="ml-auto inline-flex items-center gap-1 rounded border border-[rgba(250,204,21,0.24)] px-1.5 py-0.5 text-[9px] text-[#facc15] hover:bg-[rgba(250,204,21,0.05)]"
            >
              <Sparkles className="h-3 w-3" /> {stats.examples} educational examples, kept separate
            </button>
          )}
        </div>
      )}

      <div className="rounded-lg border border-[#333333] bg-[#1B1B1B] p-2.5">
        <div className="grid grid-cols-1 gap-2 lg:grid-cols-[minmax(220px,1.4fr)_auto_170px_150px_140px]">
          <div className="relative">
            <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[#737373]" />
            <input
              className="input pl-8"
              value={search}
              onChange={(event) => setSearch(event.target.value)}
              placeholder="Search title, setup, takeaway, symptoms..."
              aria-label="Search lessons"
            />
          </div>
          <div className="flex rounded border border-[#333333] bg-[#141414] p-0.5">
            {([
              ["all", "All"],
              ["mine", "My lessons"],
              ["examples", "Examples"],
            ] as Array<[ViewMode, string]>).map(([value, label]) => (
              <button
                key={value}
                type="button"
                onClick={() => setViewMode(value)}
                className={"rounded px-2 py-1 text-[10px] transition-colors " + (viewMode === value ? "bg-[#333333] text-[#F2F2F2]" : "text-[#737373] hover:text-[#D4D4D4]")}
              >
                {label}
              </button>
            ))}
          </div>
          <select className="input" value={filters.category || ""} onChange={(event) => setFilter("category", event.target.value)} aria-label="Filter by category">
            <option value="">All categories</option>
            {(facets?.categories?.length ? facets.categories.map((item) => item.value) : []).map((category) => (
              <option key={category} value={category}>{category}</option>
            ))}
          </select>
          <select className="input" value={filters.outcome || ""} onChange={(event) => setFilter("outcome", event.target.value)} aria-label="Filter by outcome">
            <option value="">Any outcome</option>
            {Object.entries(OUTCOME_LABELS).map(([value, label]) => <option key={value} value={value}>{label}</option>)}
          </select>
          <select className="input" value={filters.status || ""} onChange={(event) => setFilter("status", event.target.value)} aria-label="Filter by status">
            <option value="">Any status</option>
            <option value="draft">Draft</option>
            <option value="published">Published</option>
            <option value="archived">Archived</option>
          </select>
        </div>
        <div className="mt-2 flex flex-wrap items-center gap-2">
          <select className="input max-w-[190px]" value={filters.model || ""} onChange={(event) => setFilter("model", event.target.value)} aria-label="Filter by model">
            <option value="">Any model</option>
            {(facets?.models || []).map((item) => <option key={item.value} value={item.value}>{item.value} ({item.count})</option>)}
          </select>
          <select className="input max-w-[190px]" value={filters.architecture || ""} onChange={(event) => setFilter("architecture", event.target.value)} aria-label="Filter by architecture">
            <option value="">Any architecture</option>
            {(facets?.architectures || []).map((item) => <option key={item.value} value={item.value}>{item.value} ({item.count})</option>)}
          </select>
          <select className="input max-w-[190px]" value={filters.issue || ""} onChange={(event) => setFilter("issue", event.target.value)} aria-label="Filter by training issue">
            <option value="">Any training issue</option>
            {(facets?.issues || []).map((item) => <option key={item.value} value={item.value}>{ISSUE_LABEL[item.value] || item.value} ({item.count})</option>)}
          </select>
          <label className="inline-flex cursor-pointer items-center gap-1.5 text-[10px] text-[#A3A3A3]">
            <input type="checkbox" checked={includeArchived} onChange={(event) => setIncludeArchived(event.target.checked)} className="accent-[#A3A3A3]" />
            Include archived
          </label>
          {filters.tag && (
            <button type="button" onClick={() => setFilter("tag", "")} className="inline-flex items-center gap-1 rounded border border-[#404040] bg-[#262626] px-1.5 py-0.5 text-[9px] text-[#D4D4D4]">
              #{filters.tag} <span aria-hidden="true">×</span>
            </button>
          )}
          {activeFilterCount > 0 && (
            <button type="button" onClick={clearFilters} className="text-[10px] text-[#737373] underline decoration-dotted underline-offset-2 hover:text-[#F2F2F2]">
              Clear {activeFilterCount} filter{activeFilterCount === 1 ? "" : "s"}
            </button>
          )}
          <span className="ml-auto font-mono text-[9px] text-[#737373]">
            {response ? response.total + " lesson" + (response.total === 1 ? "" : "s") : "—"}
          </span>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-[360px_minmax(0,1fr)]">
        <section className={"min-w-0 " + (record ? "hidden lg:block" : "")}>
          <div className="lg:sticky lg:top-2 lg:max-h-[calc(100vh-180px)] lg:overflow-y-auto lg:pr-1">
            {loading ? (
              <LoadingState message="Loading lessons..." />
            ) : lessons.length === 0 ? (
              <EmptyState
                icon={<BookOpenCheck className="h-5 w-5" />}
                title={activeFilterCount ? "No lessons match" : "No lessons yet"}
                description={
                  activeFilterCount
                    ? "Clear the filters or search a different term."
                    : "Write down what a training run taught you. Start with a completed or failed run, or write a manual lesson."
                }
                action={
                  activeFilterCount ? (
                    <button type="button" className="btn btn-secondary btn-sm" onClick={clearFilters}>Clear filters</button>
                  ) : (
                    <Button variant="primary" size="sm" onClick={startNew} icon={<Plus className="h-3.5 w-3.5" />}>Write the first lesson</Button>
                  )
                }
              />
            ) : (
              <div className="space-y-4">
                {(viewMode !== "examples") && (
                  <div>
                    <div className="mb-1.5 flex items-center justify-between">
                      <h2 className="font-mono text-[9px] uppercase tracking-wider text-[#737373]">My lessons</h2>
                      <span className="font-mono text-[9px] text-[#525252]">{realLessons.length}</span>
                    </div>
                    {realLessons.length ? renderLessonList(realLessons) : (
                      <div className="rounded border border-dashed border-[#333333] p-3 text-[10px] leading-relaxed text-[#737373]">
                        No personal lessons in this view. A run is not a lesson until you write down what it taught you.
                      </div>
                    )}
                  </div>
                )}
                {(viewMode !== "mine") && exampleLessons.length > 0 && (
                  <div>
                    <div className="mb-1.5 flex items-center gap-2">
                      <h2 className="font-mono text-[9px] uppercase tracking-wider text-[#facc15]">Educational examples</h2>
                      <span className="font-mono text-[9px] text-[#525252]">{exampleLessons.length}</span>
                    </div>
                    <p className="mb-1.5 text-[9px] leading-relaxed text-[#737373]">
                      Illustrations of good lesson structure. They are not real training history and are excluded from statistics.
                    </p>
                    {renderLessonList(exampleLessons)}
                  </div>
                )}
              </div>
            )}
          </div>
        </section>

        <section className="min-w-0">
          {recordLoading ? (
            <LoadingState message="Loading lesson..." />
          ) : record ? (
            <div className="rounded-lg border border-[#333333] bg-[#1B1B1B] p-4">
              <LessonDetail
                record={record}
                onBack={() => { setRecord(null); setSelectedId(null); syncUrl(); }}
                onEdit={startEdit}
                onDuplicate={duplicateLesson}
                onArchive={archiveLesson}
                onDelete={() => setConfirmDelete(true)}
                onExport={exportLesson}
                onOpenRelated={openLesson}
                busy={busy}
              />
            </div>
          ) : (
            <EmptyState
              icon={<AlertTriangle className="h-5 w-5" />}
              title="Select a lesson"
              description="Choose a lesson from the list to read the setup, the evidence, and what was reusable."
              className="lg:mt-0"
            />
          )}
        </section>
      </div>

      <ConfirmDialog
        isOpen={confirmDelete}
        title="Delete this lesson?"
        message="This removes the lesson and its revision history. Captured runs and datasets are not deleted. This cannot be undone."
        confirmLabel="Delete lesson"
        loading={busy}
        onConfirm={deleteLesson}
        onCancel={() => setConfirmDelete(false)}
      />

      <InsightsPanel isOpen={showInsights} onClose={() => setShowInsights(false)} onOpenLesson={(id) => openLesson(id)} />
    </div>
  );
};

"use client";

import React, { useEffect, useMemo, useState } from "react";
import { BookOpen, Search, Stethoscope, Wrench } from "lucide-react";
import type { PlaybookCatalog, PlaybookKnowledgeArticle } from "@/types/api";
import { EmptyState } from "@/components/ui/EmptyState";
import { InlineAlert } from "@/components/ui/InlineAlert";
import { LoadingState } from "@/components/ui/LoadingState";

const EVIDENCE_LABEL: Record<string, string> = {
  general_best_practice: "General best practice",
  verified_experiment: "Verified experiment",
  repeated_pattern: "Repeated pattern",
  personal_observation: "Personal observation",
  hypothesis: "Hypothesis to test",
};

function ArticleSection({ title, items }: { title: string; items: string[] }) {
  if (!items || items.length === 0) return null;
  return (
    <section>
      <h4 className="font-mono text-[8px] uppercase tracking-[0.16em] text-[#737373]">{title}</h4>
      <ul className="mt-1 space-y-1">
        {items.map((item, index) => (
          <li key={item + index} className="flex gap-2 text-[10px] leading-relaxed text-[#D4D4D4]">
            <span className="mt-[5px] h-1 w-1 shrink-0 rounded-full bg-[#5f5f5f]" aria-hidden="true" />
            <span>{item}</span>
          </li>
        ))}
      </ul>
    </section>
  );
}

interface TroubleshootingProps {
  catalog: PlaybookCatalog | null;
  loading: boolean;
  error: string | null;
  focusArticleId: string | null;
  onFocusHandled: () => void;
  onRetry: () => void;
}

export function Troubleshooting({ catalog, loading, error, focusArticleId, onFocusHandled, onRetry }: TroubleshootingProps) {
  const [query, setQuery] = useState("");
  const [category, setCategory] = useState("");
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const articles = catalog?.knowledge || [];

  useEffect(() => {
    if (!focusArticleId) return;
    setSelectedId(focusArticleId);
    setQuery("");
    setCategory("");
    onFocusHandled();
  }, [focusArticleId, onFocusHandled]);

  useEffect(() => {
    if (!selectedId && articles.length > 0) setSelectedId(articles[0].id);
  }, [articles, selectedId]);

  const filtered = useMemo(() => {
    const terms = query.trim().toLowerCase().split(/\s+/).filter(Boolean);
    return articles.filter((article) => {
      if (category && article.category !== category) return false;
      if (terms.length === 0) return true;
      const haystack = [
        article.title,
        article.summary,
        article.category,
        article.beginner,
        article.advanced,
        ...article.symptoms,
        ...article.likely_causes,
        ...article.tags,
      ].join(" ").toLowerCase();
      return terms.every((term) => haystack.includes(term));
    });
  }, [articles, category, query]);

  const selected: PlaybookKnowledgeArticle | null = useMemo(
    () => articles.find((article) => article.id === selectedId) || filtered[0] || null,
    [articles, filtered, selectedId]
  );

  if (!catalog && loading) return <LoadingState message="Loading the troubleshooting index…" hint="Twenty-four articles across ten categories, stored with the app." />;
  if (!catalog && error) {
    return <InlineAlert tone="error" title="Could not load the knowledge base" message={error} action={<button type="button" className="btn btn-secondary btn-sm" onClick={onRetry}>Retry</button>} />;
  }
  if (!catalog) return null;

  return (
    <div className="space-y-3">
      <div>
        <p className="font-mono text-[9px] uppercase tracking-[0.22em] text-[#737373]">Troubleshooting</p>
        <h2 className="mt-1 text-lg font-semibold tracking-tight text-[#F2F2F2]">Field manual</h2>
        <p className="mt-1 max-w-2xl text-[11px] leading-relaxed text-[#A3A3A3]">
          Symptoms, likely causes, diagnosis, fixes, and prevention for the failures NeuralFoundry can actually
          observe. Articles are versioned with the app; no external model is queried.
        </p>
      </div>

      <div className="panel space-y-2 p-3">
        <label className="relative block">
          <span className="sr-only">Search the knowledge base</span>
          <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[#5f5f5f]" />
          <input
            className="input w-full pl-8 text-[11px]"
            placeholder="Search symptoms, causes, tags…"
            value={query}
            onChange={(event) => setQuery(event.target.value)}
          />
        </label>
        <div className="flex flex-wrap gap-1">
          <button
            type="button"
            onClick={() => setCategory("")}
            className={"rounded border px-1.5 py-0.5 text-[9px] " + (category === "" ? "border-[#737373] bg-[#333333] text-[#F2F2F2]" : "border-[#333333] bg-[#1b1b1b] text-[#A3A3A3] hover:border-[#525252]")}
          >
            All categories
          </button>
          {catalog.categories.map((item) => (
            <button
              key={item}
              type="button"
              onClick={() => setCategory(category === item ? "" : item)}
              className={"rounded border px-1.5 py-0.5 text-[9px] " + (category === item ? "border-[#737373] bg-[#333333] text-[#F2F2F2]" : "border-[#333333] bg-[#1b1b1b] text-[#A3A3A3] hover:border-[#525252]")}
            >
              {item}
            </button>
          ))}
        </div>
        <p className="font-mono text-[8px] uppercase tracking-wider text-[#5f5f5f]">
          {filtered.length} of {articles.length} articles
        </p>
      </div>

      <div className="grid gap-3 lg:grid-cols-[minmax(220px,0.8fr)_minmax(0,1.8fr)]">
        <section className="panel max-h-[65vh] overflow-y-auto">
          {filtered.length === 0 ? (
            <div className="p-3 text-[10px] text-[#737373]">No article matches that search. Try a symptom such as “loss” or “VRAM”.</div>
          ) : (
            <ul className="divide-y divide-[#2a2a2a]">
              {filtered.map((article) => (
                <li key={article.id}>
                  <button
                    type="button"
                    onClick={() => setSelectedId(article.id)}
                    className={"block w-full px-3 py-2 text-left transition-colors " + (selected?.id === article.id ? "bg-[#262626]" : "hover:bg-[#242424]")}
                  >
                    <span className="block text-[10px] font-medium leading-snug text-[#D4D4D4]">{article.title}</span>
                    <span className="mt-0.5 block font-mono text-[8px] uppercase tracking-wider text-[#5f5f5f]">{article.category}</span>
                  </button>
                </li>
              ))}
            </ul>
          )}
        </section>

        <section className="panel min-w-0 p-3">
          {!selected ? (
            <EmptyState icon={<BookOpen className="h-5 w-5" />} title="Select an article" description="Choose a symptom from the index to see diagnosis and fixes." />
          ) : (
            <article className="space-y-3">
              <div>
                <p className="font-mono text-[8px] uppercase tracking-[0.16em] text-[#737373]">{selected.category}</p>
                <div className="mt-1 flex flex-wrap items-center gap-1.5">
                  <h3 className="text-sm font-semibold leading-snug text-[#F2F2F2]">{selected.title}</h3>
                  <span className="rounded border border-[#404040] bg-[#262626] px-1.5 py-0.5 font-mono text-[8px] uppercase tracking-wider text-[#A3A3A3]">
                    {EVIDENCE_LABEL[selected.evidence] || selected.evidence.replaceAll("_", " ")}
                  </span>
                </div>
                <p className="mt-1 text-[10px] leading-relaxed text-[#A3A3A3]">{selected.summary}</p>
              </div>

              <ArticleSection title="Symptoms" items={selected.symptoms} />

              <div className="grid gap-3 sm:grid-cols-2">
                <ArticleSection title="Likely causes" items={selected.likely_causes} />
                <ArticleSection title="Diagnosis" items={selected.diagnosis} />
              </div>

              <div className="rounded border border-[#333333] bg-[#1b1b1b] p-2">
                <p className="flex items-center gap-1.5 font-mono text-[8px] uppercase tracking-[0.16em] text-[#737373]">
                  <Wrench className="h-3 w-3" /> Fixes
                </p>
                <ol className="mt-1 space-y-1">
                  {selected.fixes.map((fix, index) => (
                    <li key={fix + index} className="flex gap-2 text-[10px] leading-relaxed text-[#D4D4D4]">
                      <span className="font-mono text-[9px] text-[#5f5f5f]">{String(index + 1).padStart(2, "0")}</span>
                      <span>{fix}</span>
                    </li>
                  ))}
                </ol>
              </div>

              <section>
                <h4 className="font-mono text-[8px] uppercase tracking-[0.16em] text-[#737373]">Prevention</h4>
                <p className="mt-1 text-[10px] leading-relaxed text-[#D4D4D4]">{selected.prevention}</p>
              </section>

              <div className="grid gap-2 sm:grid-cols-2">
                <div className="rounded border border-[#333333] bg-[#202020] p-2">
                  <p className="font-mono text-[8px] uppercase tracking-[0.16em] text-[#737373]">Beginner</p>
                  <p className="mt-1 text-[10px] leading-relaxed text-[#D4D4D4]">{selected.beginner}</p>
                </div>
                <div className="rounded border border-[#333333] bg-[#202020] p-2">
                  <p className="font-mono text-[8px] uppercase tracking-[0.16em] text-[#737373]">Advanced</p>
                  <p className="mt-1 text-[10px] leading-relaxed text-[#D4D4D4]">{selected.advanced}</p>
                </div>
              </div>

              {selected.metrics.length > 0 && (
                <div>
                  <p className="flex items-center gap-1.5 font-mono text-[8px] uppercase tracking-[0.16em] text-[#737373]">
                    <Stethoscope className="h-3 w-3" /> Metrics to inspect
                  </p>
                  <div className="mt-1 flex flex-wrap gap-1">
                    {selected.metrics.map((metric) => (
                      <span key={metric} className="rounded border border-[#333333] bg-[#1b1b1b] px-1.5 py-0.5 font-mono text-[8px] text-[#A3A3A3]">{metric}</span>
                    ))}
                  </div>
                </div>
              )}

              {selected.references.length > 0 && (
                <div>
                  <p className="font-mono text-[8px] uppercase tracking-[0.16em] text-[#737373]">References</p>
                  <ul className="mt-1 space-y-0.5">
                    {selected.references.map((reference) => (
                      <li key={reference} className="break-all text-[9px] leading-relaxed text-[#8a8a8a]">{reference}</li>
                    ))}
                  </ul>
                </div>
              )}
            </article>
          )}
        </section>
      </div>
    </div>
  );
}

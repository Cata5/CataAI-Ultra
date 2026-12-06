"use client";

import dynamic from "next/dynamic";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ArrowUpRight,
  Boxes,
  ChevronDown,
  FlaskConical,
  GitCompare,
  GraduationCap,
  RefreshCw,
  TriangleAlert,
} from "lucide-react";
import styles from "./academy.module.css";
import { SECTION_INTROS, type ExplanationLevel } from "./content";
import type { NormalizedArchitecture } from "./architecture";
import { useAcademyData } from "./useAcademyData";
import type { AcademyTab, LibraryFilter } from "./types";
import { ArchitectureLibrary } from "./components/ArchitectureLibrary";
import { OverviewView } from "./components/OverviewView";
import { Segmented } from "./components/shared";

const ExplainerWorkbench = dynamic(() => import("./explainer/components/ExplainerWorkbench").then((module) => module.ExplainerWorkbench), { ssr: false, loading: () => <ViewLoading label="Preparing the explainer" /> });
const AcademyTransformer = dynamic(() => import("./flow/AcademyTransformer").then((module) => module.AcademyTransformer), { ssr: false, loading: () => <ViewLoading label="Preparing the transformer" /> });
const AttentionLab = dynamic(() => import("./components/AttentionLab").then((module) => module.AttentionLab), { ssr: false, loading: () => <ViewLoading label="Preparing the attention lab" /> });
const Playground = dynamic(() => import("./components/Playground").then((module) => module.Playground), { ssr: false, loading: () => <ViewLoading label="Opening the custom lab" /> });
const CompareView = dynamic(() => import("./components/CompareView").then((module) => module.CompareView), { ssr: false, loading: () => <ViewLoading label="Building the comparison" /> });

const RECENT_KEY = "nf-academy-recent";
const LEVEL_KEY = "nf-academy-level";
const COMPARE_KEY = "nf-academy-compare";
const TABS: { id: AcademyTab; label: string }[] = [
  { id: "home", label: "Overview" },
  { id: "explainer", label: "Explainer" },
  { id: "walkthrough", label: "Walkthrough" },
  { id: "attention", label: "Attention" },
  { id: "playground", label: "Custom lab" },
  { id: "compare", label: "Compare" },
];

function readStored<T>(key: string, fallback: T): T {
  try {
    const raw = window.localStorage.getItem(key);
    return raw ? JSON.parse(raw) as T : fallback;
  } catch {
    return fallback;
  }
}

function joinClasses(...values: Array<string | false | null | undefined>): string {
  return values.filter(Boolean).join(" ");
}

function architectureSummary(arch: NormalizedArchitecture | null): string {
  if (!arch) return "Open the library to pick a real saved model";
  const params = arch.knownParams ? (arch.knownParams / 1_000_000).toFixed(2) + "M params" : "parameters unavailable";
  return arch.architectureLabel + " · " + arch.nLayers + " layers · " + params;
}

function ViewLoading({ label }: { label: string }) {
  return <div className={styles.viewLoading}><span className={styles.loadingRule} /><span>{label}…</span></div>;
}

function NoArchitectures({ error, onRetry }: { error: string | null; onRetry: () => void }) {
  return (
    <div className={styles.emptyState}>
      <Boxes size={22} />
      <div>
        <h2>No architectures available</h2>
        <p>{error ? "Start the NeuralFoundry backend, then retry the registry." : "The registry returned no templates. Academy will not invent example architectures."}</p>
      </div>
      <button type="button" className={styles.secondaryButton} onClick={onRetry}>Retry registry</button>
    </div>
  );
}

export function AcademyView() {
  const { templates, custom, loading, refreshing, error, unavailable, refresh } = useAcademyData();
  const [tab, setTab] = useState<AcademyTab>("home");
  const [level, setLevel] = useState<ExplanationLevel>("beginner");
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [recentIds, setRecentIds] = useState<string[]>([]);
  const [compareIds, setCompareIds] = useState<string[]>([]);
  const [notice, setNotice] = useState<string | null>(null);
  const [libraryOpen, setLibraryOpen] = useState(false);
  const [libraryFilter, setLibraryFilter] = useState<LibraryFilter>("all");
  const compareReady = useRef(false);

  const all = useMemo(() => [...templates, ...custom], [templates, custom]);
  const existingIds = useMemo(() => all.map((arch) => arch.id), [all]);
  const selected = all.find((arch) => arch.id === selectedId) || all[0] || null;

  const navigate = useCallback((next: AcademyTab) => {
    setTab(next);
    setLibraryOpen(false);
    try { window.history.replaceState(null, "", "#" + next); } catch { /* history is optional */ }
    const reduceMotion = typeof window.matchMedia === "function" && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    window.scrollTo({ top: 0, behavior: reduceMotion ? "auto" : "smooth" });
  }, []);

  const remember = useCallback((id: string) => {
    setSelectedId(id);
    setRecentIds((current) => [id, ...current.filter((item) => item !== id)].slice(0, 5));
  }, []);

  const select = useCallback((id: string) => {
    remember(id);
    setLibraryOpen(false);
    navigate("home");
  }, [navigate, remember]);

  const openLibrary = useCallback((filter: LibraryFilter = "all") => {
    setLibraryFilter(filter);
    setLibraryOpen(true);
  }, []);

  const showNotice = useCallback((message: string) => { setNotice(message); }, []);

  useEffect(() => {
    const syncHash = () => {
      const hash = window.location.hash.replace("#", "");
      if (hash === "explore") {
        setTab("home");
        setLibraryFilter("all");
        setLibraryOpen(true);
        return;
      }
      if (TABS.some((item) => item.id === hash)) setTab(hash as AcademyTab);
    };
    syncHash();
    setLevel(readStored<ExplanationLevel>(LEVEL_KEY, "beginner"));
    const storedRecent = readStored<string[]>(RECENT_KEY, []);
    if (Array.isArray(storedRecent)) setRecentIds(storedRecent.filter((id) => typeof id === "string").slice(0, 5));
    window.addEventListener("hashchange", syncHash);
    return () => window.removeEventListener("hashchange", syncHash);
  }, []);

  useEffect(() => {
    if (!all.length) return;
    setSelectedId((current) => current && all.some((arch) => arch.id === current) ? current : recentIds[0] || all[0].id);
  }, [all, recentIds]);

  useEffect(() => {
    if (!all.length || compareReady.current) return;
    compareReady.current = true;
    const saved = readStored<string[]>(COMPARE_KEY, []);
    const valid = Array.isArray(saved) ? saved.filter((id) => all.some((arch) => arch.id === id)).slice(0, 4) : [];
    const filled = [...valid];
    for (const arch of all) {
      if (filled.length >= 2) break;
      if (!filled.includes(arch.id)) filled.push(arch.id);
    }
    setCompareIds(filled);
  }, [all]);

  useEffect(() => { try { window.localStorage.setItem(LEVEL_KEY, JSON.stringify(level)); } catch { /* storage is optional */ } }, [level]);
  useEffect(() => { try { window.localStorage.setItem(RECENT_KEY, JSON.stringify(recentIds)); } catch { /* storage is optional */ } }, [recentIds]);
  useEffect(() => { try { window.localStorage.setItem(COMPARE_KEY, JSON.stringify(compareIds)); } catch { /* storage is optional */ } }, [compareIds]);
  useEffect(() => {
    if (!notice) return;
    const timer = window.setTimeout(() => setNotice(null), 4500);
    return () => window.clearTimeout(timer);
  }, [notice]);

  const toggleCompare = (id: string) => {
    if (compareIds.includes(id)) {
      setCompareIds(compareIds.filter((item) => item !== id));
      return;
    }
    if (compareIds.length >= 4) {
      showNotice("Compare holds four architectures. Remove one before adding another.");
      return;
    }
    setCompareIds([...compareIds, id]);
  };

  const openPlayground = (arch: NormalizedArchitecture) => {
    remember(arch.id);
    navigate("playground");
  };

  const onSaved = useCallback((id: string) => {
    showNotice("Saved " + id + " as a new architecture. The library will show it after refresh.");
    void refresh();
  }, [refresh, showNotice]);

  return (
    <div className={styles.academy}>
      <header className={styles.pageHeader}>
        <div className={styles.headerIdentity}>
          <div className={styles.brandMark}><GraduationCap size={19} strokeWidth={1.8} /></div>
          <div className={styles.headerText}>
            <h1 className={styles.pageTitle}>Academy</h1>
            <p className={styles.pageSub}>A working cutaway of the architectures in your registry — token to logit.</p>
          </div>
        </div>
        <div className={styles.headerTools}>
          <div className={styles.liveStatus} title={error || undefined}>
            <span className={joinClasses(styles.statusDot, error ? styles.statusOffline : loading || refreshing ? styles.statusDotBusy : undefined)} />
            {error ? "registry offline" : loading ? "loading registry" : refreshing ? "syncing registry" : "registry live"}
          </div>
          <Segmented label="Explanation level" value={level} options={[{ value: "beginner", label: "Beginner" }, { value: "advanced", label: "Advanced" }]} onChange={setLevel} />
          <button type="button" className={styles.iconButton} onClick={() => void refresh()} aria-label="Refresh architecture registry" title="Refresh registry"><RefreshCw size={14} className={refreshing ? styles.spinning : undefined} /></button>
        </div>
      </header>

      <section className={styles.architectureBar} aria-label="Selected architecture">
        <button type="button" className={styles.architectureSelector} onClick={() => openLibrary("all")} aria-haspopup="dialog" aria-expanded={libraryOpen}>
          <span className={styles.architectureGlyph}><Boxes size={16} /></span>
          <span className={styles.architectureText}>
            <small>Current architecture</small>
            <strong>{selected?.name || (loading ? "Reading registry…" : "Choose an architecture")}</strong>
            <span>{architectureSummary(selected)}</span>
          </span>
          <span className={styles.architectureBadge}>{selected?.isCustom ? "yours" : selected ? "built-in" : "library"}</span>
          <ChevronDown size={15} className={styles.architectureChevron} />
        </button>
        <div className={styles.architectureActions}>
          <button type="button" className={styles.secondaryButton} onClick={() => openLibrary("all")}><Boxes size={13} /> Library <b>{all.length || ""}</b></button>
          <button type="button" className={styles.secondaryButton} onClick={() => navigate("compare")}><GitCompare size={13} /> Compare <b>{compareIds.length}/4</b></button>
          {selected && <button type="button" className={styles.primaryButton} onClick={() => openPlayground(selected)}><FlaskConical size={13} /> Open in Lab <ArrowUpRight size={12} /></button>}
        </div>
      </section>

      <nav className={styles.tabs} role="tablist" aria-label="Academy sections">
        {TABS.map((item) => (
          <button key={item.id} type="button" role="tab" aria-selected={tab === item.id} className={joinClasses(styles.tab, tab === item.id ? styles.tabActive : undefined)} onClick={() => navigate(item.id)}>
            {item.label}
          </button>
        ))}
      </nav>

      {error && <div className={styles.registryBanner}><TriangleAlert size={15} /><div><strong>The registry API is not answering.</strong><span>{error} Academy can still explain concepts, but saved architectures cannot be listed until the backend is available.</span></div><button type="button" className={styles.secondaryButton} onClick={() => void refresh()}>Retry</button></div>}
      {!error && unavailable.length > 0 && <div className={styles.warningBanner}><TriangleAlert size={14} /><span>{unavailable.length === 1 ? unavailable[0] + " could not be loaded from the registry and is omitted." : unavailable.length + " architectures could not be loaded from the registry and are omitted."}</span></div>}

      <main className={styles.stage}>
        {tab === "home" && selected && (
          <OverviewView arch={selected} level={level} compareIds={compareIds} onNavigate={navigate} onOpenLab={openPlayground} onOpenLibrary={() => openLibrary("all")} onToggleCompare={toggleCompare} />
        )}
        {tab !== "home" && loading && !all.length && <ViewLoading label="Reading the architecture registry" />}
        {tab !== "explainer" && !selected && !loading && <NoArchitectures error={error} onRetry={() => void refresh()} />}
        {tab === "explainer" && <ExplainerWorkbench />}
        {tab === "walkthrough" && selected && <AcademyTransformer arch={selected} />}
        {tab === "attention" && selected && <AttentionLab arch={selected} architectures={all} level={level} onSelectArchitecture={remember} />}
        {tab === "playground" && selected && <Playground key={selected.id} arch={selected} existingIds={existingIds} level={level} onSaved={onSaved} onNavigate={navigate} />}
        {tab === "compare" && all.length > 0 && <CompareView architectures={all} compareIds={compareIds} level={level} onToggleCompare={toggleCompare} onOpenArchitecture={(id) => { remember(id); navigate("home"); }} />}
      </main>

      <footer className={styles.academyFooter}>
        <div><GraduationCap size={13} /> NeuralFoundry Academy</div>
        <p>{SECTION_INTROS[tab]} <span>Counts and shapes come from the live registry. Explanations are educational; no trained weights are loaded.</span></p>
        <span className={styles.footerSource}>registry-backed</span>
      </footer>

      <ArchitectureLibrary
        open={libraryOpen}
        templates={templates}
        custom={custom}
        selectedId={selected?.id || null}
        compareIds={compareIds}
        initialFilter={libraryFilter}
        onClose={() => setLibraryOpen(false)}
        onSelect={select}
        onToggleCompare={toggleCompare}
        onOpenLab={(arch) => { setLibraryOpen(false); openPlayground(arch); }}
      />

      {notice && <div className={styles.toast} role="status"><span>{notice}</span><button type="button" onClick={() => setNotice(null)} aria-label="Dismiss message">×</button></div>}
    </div>
  );
}

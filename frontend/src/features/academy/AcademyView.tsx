"use client";

import dynamic from "next/dynamic";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  BookOpen,
  Boxes,
  Eye,
  FlaskConical,
  GitCompare,
  GraduationCap,
  RefreshCw,
  Route,
  TriangleAlert,
} from "lucide-react";
import styles from "./academy.module.css";
import { SECTION_INTROS, type ExplanationLevel } from "./content";
import type { NormalizedArchitecture } from "./architecture";
import { useAcademyData } from "./useAcademyData";
import { HomeView, type AcademyTab } from "./components/HomeView";
import { Badge, Segmented } from "./components/shared";

const ArchitectureExplorer = dynamic(() => import("./components/ArchitectureExplorer").then((module) => module.ArchitectureExplorer), { ssr: false, loading: () => <ViewLoading label="Opening the architecture explorer" /> });
const Walkthrough = dynamic(() => import("./components/Walkthrough").then((module) => module.Walkthrough), { ssr: false, loading: () => <ViewLoading label="Loading the walkthrough" /> });
const AttentionLab = dynamic(() => import("./components/AttentionLab").then((module) => module.AttentionLab), { ssr: false, loading: () => <ViewLoading label="Preparing the attention lab" /> });
const Playground = dynamic(() => import("./components/Playground").then((module) => module.Playground), { ssr: false, loading: () => <ViewLoading label="Opening the custom lab" /> });
const CompareView = dynamic(() => import("./components/CompareView").then((module) => module.CompareView), { ssr: false, loading: () => <ViewLoading label="Building the comparison" /> });

const RECENT_KEY = "nf-academy-recent";
const LEVEL_KEY = "nf-academy-level";
const COMPARE_KEY = "nf-academy-compare";
const TABS: { id: AcademyTab; label: string; icon: typeof BookOpen; hint: string }[] = [
  { id: "home", label: "Overview", icon: BookOpen, hint: "Start here" },
  { id: "explore", label: "Architectures", icon: Boxes, hint: "Real registry configs" },
  { id: "walkthrough", label: "Walkthrough", icon: Route, hint: "Text to prediction" },
  { id: "attention", label: "Attention", icon: Eye, hint: "Query–key matrix" },
  { id: "playground", label: "Custom lab", icon: FlaskConical, hint: "Draft a new shape" },
  { id: "compare", label: "Compare", icon: GitCompare, hint: "Up to four side by side" },
];

function readStored<T>(key: string, fallback: T): T {
  try {
    const raw = window.localStorage.getItem(key);
    return raw ? JSON.parse(raw) as T : fallback;
  } catch {
    return fallback;
  }
}

function ViewLoading({ label }: { label: string }) {
  return <div className={styles.viewLoading}><span className={styles.loadingRule} /><span>{label}…</span></div>;
}

export function AcademyView() {
  const { templates, custom, loading, refreshing, error, unavailable, refresh } = useAcademyData();
  const [tab, setTab] = useState<AcademyTab>("home");
  const [level, setLevel] = useState<ExplanationLevel>("beginner");
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [recentIds, setRecentIds] = useState<string[]>([]);
  const [compareIds, setCompareIds] = useState<string[]>([]);
  const [notice, setNotice] = useState<string | null>(null);
  const compareReady = useRef(false);

  const all = useMemo(() => [...templates, ...custom], [templates, custom]);
  const existingIds = useMemo(() => all.map((arch) => arch.id), [all]);
  const selected = all.find((arch) => arch.id === selectedId) || all[0] || null;
  const recent = recentIds.map((id) => all.find((arch) => arch.id === id)).filter((arch): arch is NormalizedArchitecture => Boolean(arch));

  const navigate = useCallback((next: AcademyTab) => {
    setTab(next);
    try { window.history.replaceState(null, "", `#${next}`); } catch { /* history is optional */ }
    const reduceMotion = typeof window.matchMedia === "function" && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    window.scrollTo({ top: 0, behavior: reduceMotion ? "auto" : "smooth" });
  }, []);

  const remember = useCallback((id: string) => {
    setSelectedId(id);
    setRecentIds((current) => [id, ...current.filter((item) => item !== id)].slice(0, 5));
  }, []);

  const select = useCallback((id: string) => { remember(id); navigate("explore"); }, [navigate, remember]);

  const showNotice = useCallback((message: string) => { setNotice(message); }, []);

  useEffect(() => {
    const syncHash = () => {
      const hash = window.location.hash.replace("#", "");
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
    showNotice(`Saved ${id} as a new architecture. Explorer will show it after refresh.`);
    void refresh();
  }, [refresh, showNotice]);

  return (
    <div className={styles.academy}>
      <header className={styles.masthead}>
        <div className={styles.brand}>
          <div className={styles.brandMark}><GraduationCap size={22} strokeWidth={1.7} /></div>
          <div className={styles.brandText}>
            <div className={styles.brandLine}><h1 className={styles.brandName}>Academy</h1><span className={styles.brandEdition}>NeuralFoundry · vol. 01</span></div>
            <div className={styles.brandSub}>The architectures you build, explained from the tensor up.</div>
          </div>
        </div>
        <div className={styles.mastheadMeta}>
          <div className={styles.liveStatus} title={error || undefined}>
            <span className={`${styles.statusDot} ${error ? styles.statusOffline : loading || refreshing ? styles.statusDotBusy : ""}`} />
            {error ? "registry offline" : loading ? "loading registry" : refreshing ? "syncing registry" : "registry live"}
          </div>
          <Segmented label="Explanation level" value={level} options={[{ value: "beginner", label: "Beginner" }, { value: "advanced", label: "Advanced" }]} onChange={setLevel} />
          <button type="button" className={styles.iconButton} onClick={() => void refresh()} aria-label="Refresh architecture registry" title="Refresh registry"><RefreshCw size={14} className={refreshing ? styles.spinning : undefined} /></button>
        </div>
      </header>

      <nav className={styles.tabs} role="tablist" aria-label="Academy sections">
        {TABS.map((item) => {
          const Icon = item.icon;
          return (
            <button key={item.id} type="button" role="tab" aria-selected={tab === item.id} className={tab === item.id ? `${styles.tab} ${styles.tabActive}` : styles.tab} onClick={() => navigate(item.id)}>
              <Icon size={14} />
              <span>{item.label}</span>
              {item.id === "explore" && custom.length > 0 && <b className={styles.tabCount}>{custom.length}</b>}
            </button>
          );
        })}
      </nav>

      {error && <div className={styles.registryBanner}><TriangleAlert size={15} /><div><strong>The registry API is not answering.</strong><span>{error} Academy can still explain concepts, but saved architectures cannot be listed until the backend is available.</span></div><button type="button" className={styles.secondaryButton} onClick={() => void refresh()}>Retry</button></div>}
      {!error && unavailable.length > 0 && <div className={styles.warningBanner}><TriangleAlert size={14} /><span>{unavailable.length === 1 ? `${unavailable[0]} could not be loaded from the registry and is omitted.` : `${unavailable.length} architectures could not be loaded from the registry and are omitted.`}</span></div>}

      <main className={styles.stage}>
        {tab === "home" && <HomeView templates={templates} custom={custom} recent={recent} loading={loading} onNavigate={navigate} onSelect={select} />}

        {tab !== "home" && loading && !all.length && <ViewLoading label="Reading the architecture registry" />}
        {tab !== "home" && !loading && !all.length && <div className={styles.empty}><Boxes size={24} /><h3>No architectures available</h3><p>{error ? "Start the NeuralFoundry backend, then retry the registry." : "The registry returned no templates. Academy will not invent example architectures."}</p><button type="button" className={styles.secondaryButton} onClick={() => void refresh()}>Retry</button></div>}

        {tab === "explore" && all.length > 0 && <ArchitectureExplorer templates={templates} custom={custom} selectedId={selected?.id || null} onSelect={remember} compareIds={compareIds} onToggleCompare={toggleCompare} onOpenPlayground={openPlayground} />}
        {tab === "walkthrough" && selected && <Walkthrough arch={selected} architectures={all} level={level} onSelectArchitecture={remember} onNavigate={navigate} />}
        {tab === "attention" && selected && <AttentionLab arch={selected} architectures={all} level={level} onSelectArchitecture={remember} />}
        {tab === "playground" && selected && <Playground key={selected.id} arch={selected} existingIds={existingIds} level={level} onSaved={onSaved} onNavigate={navigate} />}
        {tab === "compare" && all.length > 0 && <CompareView architectures={all} compareIds={compareIds} level={level} onToggleCompare={toggleCompare} onOpenArchitecture={(id) => { remember(id); navigate("explore"); }} />}
      </main>

      <footer className={styles.academyFooter}>
        <div><GraduationCap size={13} /> NeuralFoundry Academy</div>
        <p>{SECTION_INTROS[tab]} <span>Counts and shapes come from the live registry. Explanations are educational; no trained weights are loaded.</span></p>
        <Badge tone="neutral">v1 · field notes</Badge>
      </footer>

      {notice && <div className={styles.toast} role="status"><span>{notice}</span><button type="button" onClick={() => setNotice(null)} aria-label="Dismiss message">×</button></div>}
    </div>
  );
}

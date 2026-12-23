"use client";

import { useEffect, useState } from "react";
import dynamic from "next/dynamic";
import { GraduationCap } from "lucide-react";
import { useAgentContext } from "@/features/agent/AgentContext";
import type { AcademyModuleId } from "./explainer/explainerApi";
import styles from "./academy.module.css";

const ExplainerWorkbench = dynamic(
  () => import("./explainer/components/ExplainerWorkbench").then((module) => module.ExplainerWorkbench),
  {
    ssr: false,
    loading: () => (
      <div className={styles.viewLoading}>
        <span className={styles.loadingRule} />
        <span>Preparing the Transformer explainer…</span>
      </div>
    ),
  },
);

export interface AcademyModule {
  id: AcademyModuleId;
  badge: string;
  title: string;
  subtitle: string;
  diff: string;
  tags: string[];
}

const ACADEMY_MODULES: AcademyModule[] = [
  {
    id: "classic-transformer",
    badge: "Lesson 1 · GPT-2",
    title: "Classic Transformer",
    subtitle: "Autoregressive decoder-only architecture (GPT-2 Small · 12L · MHA · LayerNorm · GELU).",
    diff: "Baseline causal decoder: predicts one next token left-to-right using a learned position table, full 1:1 MHA, LayerNorm, and a 1-branch GELU MLP.",
    tags: ["Causal Decoder", "W_P", "LayerNorm", "12Q/12KV MHA", "GELU"],
  },
  {
    id: "modern-decoder",
    badge: "Lesson 2 · SmolLM2",
    title: "Modern Decoder",
    subtitle: "Modern Llama-style decoder evolution (SmolLM2-135M · 30L · RoPE · RMSNorm · GQA 9Q/3KV · SwiGLU).",
    diff: "Replaces 4 GPT-2 blocks in place: drops W_P for RoPE rotation, swaps LayerNorm for RMSNorm, compresses KV cache 3× with GQA, and upgrades GELU to 2-branch SwiGLU.",
    tags: ["RoPE", "RMSNorm", "9Q/3KV GQA (3× KV)", "SwiGLU"],
  },
  {
    id: "encoder-decoder",
    badge: "Lesson 3 · Flan-T5",
    title: "Encoder–Decoder & Cross-Attention",
    subtitle: "Dual-stream seq2seq Transformer (Flan-T5-Small · 6L Enc + 6L Dec · Bidirectional Enc · Cross-Attention · GeGLU).",
    diff: "Splits reading from writing: a bidirectional Encoder reads the whole source prompt (no causal mask), while a causal Decoder writes the output by querying the Encoder via rectangular Cross-Attention.",
    tags: ["Bidirectional Enc", "Causal Dec", "Cross-Attn (Dec→Enc)", "GeGLU"],
  },
];

const ACADEMY_MODULE_STORAGE_KEY = "nf_academy_module";

export function AcademyView() {
  const [activeId, setActiveId] = useState<AcademyModuleId>(() => {
    if (typeof window === "undefined") return "classic-transformer";
    const saved = window.localStorage.getItem(ACADEMY_MODULE_STORAGE_KEY);
    if (saved === "modern-decoder" || saved === "encoder-decoder") return saved;
    return "classic-transformer";
  });
  const activeModule = ACADEMY_MODULES.find((m) => m.id === activeId) ?? ACADEMY_MODULES[0];
  const { setPageContextSection } = useAgentContext();

  useEffect(() => {
    setPageContextSection("academy", {
      active_lesson_id: activeModule.id,
      active_lesson_title: activeModule.title,
      architecture: activeModule.subtitle,
    });
    return () => setPageContextSection("academy", undefined);
  }, [activeModule.id, activeModule.title, activeModule.subtitle, setPageContextSection]);

  useEffect(() => {
    const onNavigate = (ev: Event) => {
      const detail = (ev as CustomEvent<{ lesson?: string }>).detail;
      const next = detail?.lesson;
      if (next === "classic-transformer" || next === "modern-decoder" || next === "encoder-decoder") {
        setActiveId(next);
      }
    };
    window.addEventListener("nf:academy-navigate", onNavigate);
    return () => window.removeEventListener("nf:academy-navigate", onNavigate);
  }, []);

  const handleSelectModule = (nextId: AcademyModuleId) => {
    setActiveId(nextId);
    try {
      window.localStorage.setItem(ACADEMY_MODULE_STORAGE_KEY, nextId);
    } catch {
      // ignore storage errors
    }
  };

  return (
    <div className={styles.academy}>
      <header className={styles.pageHeader}>
        <div className={styles.headerIdentity}>
          <div className={styles.brandMark}>
            <GraduationCap size={19} strokeWidth={1.8} />
          </div>
          <div className={styles.headerText}>
            <h1 className={styles.pageTitle}>Academy · {activeModule.title}</h1>
            <p className={styles.pageSub}>{activeModule.subtitle}</p>
          </div>
        </div>

        <nav
          aria-label="Academy lessons"
          className="flex items-center gap-1.5 p-1 rounded-xl bg-[var(--bg-secondary)] border border-[var(--border-default)]"
        >
          {ACADEMY_MODULES.map((mod) => {
            const isSelected = mod.id === activeModule.id;
            return (
              <button
                key={mod.id}
                type="button"
                aria-pressed={isSelected}
                onClick={() => handleSelectModule(mod.id)}
                className={`px-3 py-1.5 rounded-lg text-[12.5px] font-medium transition-colors ${
                  isSelected
                    ? "bg-[var(--bg-card)] text-[var(--text-primary)] shadow-sm border border-[var(--border-default)]"
                    : "text-[var(--text-secondary)] hover:text-[var(--text-primary)] border border-transparent"
                }`}
              >
                {mod.badge}
              </button>
            );
          })}
        </nav>
      </header>

      <section
        aria-label="Lesson comparison"
        className="grid grid-cols-1 md:grid-cols-3 gap-2.5"
      >
        {ACADEMY_MODULES.map((mod) => {
          const isSelected = mod.id === activeModule.id;
          return (
            <button
              key={mod.id}
              type="button"
              onClick={() => handleSelectModule(mod.id)}
              className={`text-left p-3.5 rounded-xl border transition-colors flex flex-col gap-1.5 ${
                isSelected
                  ? "bg-[var(--bg-card)] border-[var(--border-strong)] shadow-sm"
                  : "bg-[var(--bg-secondary)] border-[var(--border-default)] opacity-80 hover:opacity-100 hover:border-[var(--border-strong)]"
              }`}
            >
              <div className="flex items-center justify-between gap-2">
                <span className="text-[12.5px] font-semibold text-[var(--text-primary)]">
                  {mod.badge} · {mod.title}
                </span>
                {isSelected ? (
                  <span className="text-[10.5px] font-medium px-2 py-0.5 rounded-full bg-[var(--accent-soft)] text-[var(--accent)]">
                    Active
                  </span>
                ) : null}
              </div>
              <p className="text-[12px] leading-relaxed text-[var(--text-secondary)] m-0">
                {mod.diff}
              </p>
              <div className="flex flex-wrap gap-1 pt-0.5">
                {mod.tags.map((tag) => (
                  <span key={tag} className="tech-badge text-[10.5px]">
                    {tag}
                  </span>
                ))}
              </div>
            </button>
          );
        })}
      </section>

      <main className={styles.stage}>
        <ExplainerWorkbench key={activeModule.id} moduleId={activeModule.id} />
      </main>

      <footer className={styles.academyFooter}>
        <div>
          <GraduationCap size={13} /> NeuralFoundry Academy
        </div>
        <p>
          {activeModule.id === "modern-decoder"
            ? "Interactive forward-pass walkthrough of the modern Llama-style decoder (RoPE, RMSNorm, GQA, SwiGLU)."
            : activeModule.id === "encoder-decoder"
              ? "Interactive forward-pass walkthrough of Encoder–Decoder seq2seq attention (Bidirectional Encoder + Cross-Attention Decoder)."
              : "Interactive forward-pass walkthrough of the classic decoder-only Transformer."}
        </p>
        <span className={styles.footerSource}>{activeModule.id}</span>
      </footer>
    </div>
  );
}

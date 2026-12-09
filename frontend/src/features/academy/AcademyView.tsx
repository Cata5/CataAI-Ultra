"use client";

import dynamic from "next/dynamic";
import { GraduationCap } from "lucide-react";
import styles from "./academy.module.css";

const ExplainerWorkbench = dynamic(
  () => import("./explainer/components/ExplainerWorkbench").then((module) => module.ExplainerWorkbench),
  {
    ssr: false,
    loading: () => (
      <div className={styles.viewLoading}>
        <span className={styles.loadingRule} />
        <span>Preparing the Classic Transformer explainer…</span>
      </div>
    ),
  },
);

export interface AcademyModule {
  id: string;
  title: string;
  subtitle: string;
}

const ACTIVE_MODULE: AcademyModule = {
  id: "classic-transformer",
  title: "Classic Transformer",
  subtitle: "Autoregressive decoder-only architecture (GPT-2 style) — from tokens to next-token prediction.",
};

export function AcademyView() {
  return (
    <div className={styles.academy}>
      <header className={styles.pageHeader}>
        <div className={styles.headerIdentity}>
          <div className={styles.brandMark}>
            <GraduationCap size={19} strokeWidth={1.8} />
          </div>
          <div className={styles.headerText}>
            <h1 className={styles.pageTitle}>Academy · {ACTIVE_MODULE.title}</h1>
            <p className={styles.pageSub}>{ACTIVE_MODULE.subtitle}</p>
          </div>
        </div>
      </header>

      <main className={styles.stage}>
        <ExplainerWorkbench />
      </main>

      <footer className={styles.academyFooter}>
        <div>
          <GraduationCap size={13} /> NeuralFoundry Academy
        </div>
        <p>
          Interactive forward-pass walkthrough of the classic decoder-only Transformer.
        </p>
        <span className={styles.footerSource}>classic-transformer</span>
      </footer>
    </div>
  );
}

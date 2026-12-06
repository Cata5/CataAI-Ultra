"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { Boxes, Check, FlaskConical, GitCompare, Search, X } from "lucide-react";
import styles from "../academy.module.css";
import { formatMB, formatParamCount, type NormalizedArchitecture } from "../architecture";
import type { LibraryFilter } from "../types";
import { Badge, MiniStack } from "./shared";

interface ArchitectureLibraryProps {
  open: boolean;
  templates: NormalizedArchitecture[];
  custom: NormalizedArchitecture[];
  selectedId: string | null;
  compareIds: string[];
  initialFilter?: LibraryFilter;
  onClose: () => void;
  onSelect: (id: string) => void;
  onToggleCompare: (id: string) => void;
  onOpenLab: (arch: NormalizedArchitecture) => void;
}

const FILTERS: { value: LibraryFilter; label: string }[] = [
  { value: "all", label: "All" },
  { value: "built-in", label: "Built-in" },
  { value: "yours", label: "Mine" },
];

export function ArchitectureLibrary({
  open,
  templates,
  custom,
  selectedId,
  compareIds,
  initialFilter = "all",
  onClose,
  onSelect,
  onToggleCompare,
  onOpenLab,
}: ArchitectureLibraryProps) {
  const [filter, setFilter] = useState<LibraryFilter>(initialFilter);
  const [query, setQuery] = useState("");
  const searchRef = useRef<HTMLInputElement>(null);
  const all = useMemo(() => [...templates, ...custom], [templates, custom]);

  useEffect(() => {
    if (!open) return;
    setFilter(initialFilter);
    setQuery("");
    const timer = window.setTimeout(() => searchRef.current?.focus(), 40);
    return () => window.clearTimeout(timer);
  }, [open, initialFilter]);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") onClose();
    };
    document.addEventListener("keydown", onKeyDown);
    return () => document.removeEventListener("keydown", onKeyDown);
  }, [open, onClose]);

  const filtered = useMemo(() => {
    const needle = query.trim().toLowerCase();
    return all.filter((arch) => {
      if (filter === "built-in" && arch.isCustom) return false;
      if (filter === "yours" && !arch.isCustom) return false;
      if (!needle) return true;
      return `${arch.name} ${arch.id} ${arch.familyLabel} ${arch.architectureLabel}`.toLowerCase().includes(needle);
    });
  }, [all, filter, query]);

  if (!open || typeof document === "undefined") return null;

  return createPortal(
    <div className={styles.libraryOverlay} onMouseDown={(event) => { if (event.target === event.currentTarget) onClose(); }}>
      <section className={styles.libraryDialog} role="dialog" aria-modal="true" aria-labelledby="academy-library-title">
        <header className={styles.libraryTop}>
          <div className={styles.libraryHeading}>
            <span className={styles.libraryMark}><Boxes size={17} /></span>
            <div>
              <h2 id="academy-library-title" className={styles.libraryTitle}>Architecture library</h2>
              <p className={styles.libraryDescription}>Every preview below is read from the NeuralFoundry registry. No mock models.</p>
            </div>
          </div>
          <button type="button" className={styles.libraryClose} onClick={onClose} aria-label="Close architecture library"><X size={17} /></button>
        </header>

        <div className={styles.libraryToolbar}>
          <label className={styles.librarySearch}>
            <Search size={14} aria-hidden="true" />
            <input
              ref={searchRef}
              type="search"
              value={query}
              onChange={(event) => setQuery(event.target.value)}
              placeholder="Search by name, family or id"
              aria-label="Search architectures"
            />
          </label>
          <div className={styles.libraryFilters} role="group" aria-label="Filter architectures">
            {FILTERS.map((item) => (
              <button
                key={item.value}
                type="button"
                className={filter === item.value ? styles.libraryFilterActive : styles.libraryFilter}
                aria-pressed={filter === item.value}
                onClick={() => setFilter(item.value)}
              >
                {item.label}
                <span>{item.value === "built-in" ? templates.length : item.value === "yours" ? custom.length : all.length}</span>
              </button>
            ))}
          </div>
        </div>

        <div className={styles.libraryGrid}>
          {filtered.map((arch) => {
            const inCompare = compareIds.includes(arch.id);
            const selected = arch.id === selectedId;
            return (
              <article key={arch.id} className={`${styles.libraryCard} ${selected ? styles.libraryCardActive : ""}`}>
                <button type="button" className={styles.libMain} onClick={() => { onSelect(arch.id); onClose(); }}>
                  <div className={styles.libTop}>
                    <div className={styles.libTopText}>
                      <span className={styles.libName}>{arch.name}</span>
                      <span className={styles.libFamily}>{arch.familyLabel}</span>
                    </div>
                    <Badge tone={arch.isCustom ? "green" : "neutral"}>{arch.isCustom ? "yours" : "built-in"}</Badge>
                  </div>
                  <div className={styles.libPreview}>
                    <MiniStack arch={arch} maxLayers={5} />
                  </div>
                  <p className={styles.libDescription}>{arch.description}</p>
                  <div className={styles.libMeta}>
                    <span><b>{formatParamCount(arch.knownParams)}</b> params</span>
                    <span><b>{arch.nLayers}</b> layers</span>
                    <span><b>{arch.attentionMode === "none" ? "—" : `${arch.nQ}:${arch.nKv}`}</b> {arch.attentionMode === "none" ? "attention-free" : arch.attentionMode.toUpperCase()}</span>
                    <span><b>{formatMB(arch.memory.kvCacheMB(4096))}</b> KV @ 4K</span>
                  </div>
                </button>
                <footer className={styles.libActions}>
                  <span className={styles.libSelected}>{selected ? <><Check size={12} /> selected</> : arch.implementationLabel}</span>
                  <div className={styles.libActionButtons}>
                    <button type="button" className={inCompare ? styles.libCompareActive : styles.libCompare} onClick={() => onToggleCompare(arch.id)} aria-pressed={inCompare}>
                      <GitCompare size={12} /> {inCompare ? "In compare" : "Compare"}
                    </button>
                    <button type="button" className={styles.libCompare} onClick={() => onOpenLab(arch)}>
                      <FlaskConical size={12} /> Lab
                    </button>
                  </div>
                </footer>
              </article>
            );
          })}
          {filtered.length === 0 && (
            <div className={styles.libraryEmpty}>
              <Search size={18} />
              <strong>No architecture matches that search.</strong>
              <span>Try a family name like “encoder”, or clear the filter.</span>
            </div>
          )}
        </div>

        <footer className={styles.libraryFooter}>
          <span>{filtered.length} of {all.length} registry entries</span>
          <span>Built-ins and your saved architectures live in the same registry.</span>
        </footer>
      </section>
    </div>,
    document.body,
  );
}

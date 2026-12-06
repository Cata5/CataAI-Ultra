"use client";

import React, { useMemo, useState } from "react";
import {
  AlertCircle,
  ArrowDownToLine,
  ArrowRight,
  Box,
  Boxes,
  Calculator,
  ChartNoAxesColumn,
  ChartNoAxesColumnIncreasing,
  Check,
  ChevronDown,
  Combine,
  Database,
  Dot,
  Forward,
  GitBranch,
  GitMerge,
  Grid3x3,
  KeyRound,
  Layers,
  Link,
  Loader2,
  LogIn,
  LogOut,
  MapPin,
  Minimize2,
  Minus,
  MoveRight,
  Network,
  Orbit,
  Plus,
  Repeat,
  RotateCw,
  Route,
  Scaling,
  ScanLine,
  Search,
  Shield,
  Sigma,
  Split,
  SplitSquareHorizontal,
  Tags,
  ToggleRight,
  Waves,
  X,
  Zap,
  type LucideIcon,
} from "lucide-react";
import { cn, formatParamCount } from "@/lib/utils";
import { librarySectionsForMode, countEntries, hiddenInEasy, type StudioMode } from "../mode";
import { ModeSwitch } from "./ModeSwitch";
import type {
  ComponentLevel,
  NetworkComponentCatalog,
  NetworkComponentCategory,
  NetworkComponentPreview,
} from "@/types/api";

export interface PaletteChild {
  componentId: string;
  name: string;
  level: ComponentLevel;
  levelLabel: string;
  role: string;
}

export interface PaletteItem {
  id: string;
  name: string;
  description: string;
  level: ComponentLevel;
  levelLabel: string;
  category: string;
  categoryName: string;
  icon: string;
  layerType: string;
  defaultConfig: Record<string, any>;
  inputContract: string;
  outputContract: string;
  parameterFormula: string;
  tags: string[];
  notes: string;
  deployable: boolean;
  /** Runs as a stage inside a block (not a standalone backbone block). */
  stageComposable: boolean;
  children: PaletteChild[];
}

/**
 * Mirrors the backend rule (registry.layers_config_from_canvas): only
 * Architecture Blocks and Modules whose contract is [B, S, D] -> [B, S, D] can
 * become an executable backbone layer. Everything else is preview-only, and
 * saying so here is what keeps the palette from advertising features training
 * cannot execute.
 */
export function isDeployableBlock(component: {
  level: string;
  input_contract?: string;
  output_contract?: string;
}): boolean {
  const normalize = (value: string | undefined) =>
    (value || "").replace(/[ \t\r\n]+/g, "").toLowerCase();
  return (
    (component.level === "architecture" || component.level === "module") &&
    normalize(component.input_contract) === "[b,s,d]" &&
    normalize(component.output_contract) === "[b,s,d]"
  );
}

export interface PaletteSection {
  id: string;
  number: string;
  label: string;
  icon: string;
  description: string;
  items: PaletteItem[];
}

interface ComponentPaletteProps {
  catalog: NetworkComponentCatalog | null;
  loading?: boolean;
  error?: string | null;
  onRetry?: () => void;
  onAddNode: (item: PaletteItem) => void;
  onPreview?: (item: PaletteItem) => Promise<NetworkComponentPreview>;
  /** Easy lists trainable blocks only; Advanced lists the whole registry. */
  mode?: StudioMode;
  onModeChange?: (mode: StudioMode) => void;
}

export const PALETTE_ICONS: Record<string, LucideIcon> = {
  ArrowDownToLine,
  ArrowRight,
  Box,
  Boxes,
  ChartNoAxesColumn,
  ChartNoAxesColumnIncreasing,
  Combine,
  Database,
  Dot,
  Forward,
  GitBranch,
  GitMerge,
  Grid3x3,
  KeyRound,
  Layers,
  Link,
  LogIn,
  LogOut,
  MapPin,
  Minimize2,
  Minus,
  MoveRight,
  Network,
  Orbit,
  Repeat,
  RotateCw,
  Route,
  Scaling,
  ScanLine,
  Search,
  Shield,
  Sigma,
  Split,
  SplitSquareHorizontal,
  Tags,
  ToggleRight,
  Waves,
  X,
  Zap,
};

const LEVEL_STYLES: Record<ComponentLevel, { badge: string; rule: string }> = {
  layer: {
    badge: "border-[#3f3f3f] bg-[#242424] text-[#a3a3a3]",
    rule: "bg-[#525252]",
  },
  module: {
    badge: "border-[#164e63] bg-[#082f49]/70 text-[#67e8f9]",
    rule: "bg-[#22d3ee]",
  },
  architecture: {
    badge: "border-[#78350f] bg-[#451a03]/70 text-[#fbbf24]",
    rule: "bg-[#f59e0b]",
  },
};

function PaletteGlyph({ name, className }: { name: string; className?: string }) {
  const Icon = PALETTE_ICONS[name] || Box;
  return <Icon className={className} aria-hidden="true" />;
}

function categoryFor(
  catalog: NetworkComponentCatalog,
  componentCategory: string,
): NetworkComponentCategory | undefined {
  return catalog.categories.find((category) => category.id === componentCategory);
}

export function buildPaletteSections(catalog: NetworkComponentCatalog | null): PaletteSection[] {
  if (!catalog) return [];
  const componentsById = new Map(catalog.components.map((component) => [component.id, component]));
  const byCategory = new Map<string, PaletteItem[]>();

  for (const component of catalog.components) {
    const category = categoryFor(catalog, component.category);
    if (!category) continue;
    const childItems: PaletteChild[] = (component.children || []).map((child) => {
      const resolved = componentsById.get(child.component_id);
      return {
        componentId: child.component_id,
        name: resolved?.name || child.component_id,
        level: resolved?.level || "layer",
        levelLabel: resolved?.level_label || "Layer",
        role: child.role,
      };
    });
    const item: PaletteItem = {
      id: component.id,
      name: component.name,
      description: component.description,
      level: component.level,
      levelLabel: component.level_label,
      category: component.category,
      categoryName: category.name,
      icon: component.icon,
      layerType: component.legacy_layer_types[0] || component.id,
      defaultConfig: { ...component.default_config },
      inputContract: component.input_contract,
      outputContract: component.output_contract,
      parameterFormula: component.parameter_formula,
      tags: component.tags || [],
      notes: component.notes || "",
      deployable: isDeployableBlock(component),
      stageComposable: Boolean(component.stage_composable),
      children: childItems,
    };
    const group = byCategory.get(component.category) || [];
    group.push(item);
    byCategory.set(component.category, group);
  }

  return catalog.categories
    .slice()
    .sort((a, b) => a.order - b.order)
    .map((category, index) => ({
      id: category.id,
      number: String(index + 1).padStart(2, "0"),
      label: category.name,
      icon: category.icon,
      description: category.description,
      items: byCategory.get(category.id) || [],
    }))
    .filter((section) => section.items.length > 0);
}

export const ComponentPalette: React.FC<ComponentPaletteProps> = ({
  catalog,
  loading = false,
  error = null,
  onRetry,
  onAddNode,
  onPreview,
  mode = "advanced",
  onModeChange,
}) => {
  const [query, setQuery] = useState("");
  const [expanded, setExpanded] = useState<string | null>(null);
  const [previews, setPreviews] = useState<Record<string, NetworkComponentPreview>>({});
  const [previewBusy, setPreviewBusy] = useState<string | null>(null);
  const [previewError, setPreviewError] = useState<string | null>(null);

  const sections = useMemo(() => buildPaletteSections(catalog), [catalog]);
  const totalCount = catalog?.counts.total ?? 0;
  const needle = query.trim().toLowerCase();

  // Search always runs over the whole registry, then the mode decides what is listed.
  const matchedSections = useMemo(() => {
    if (!needle) return sections;
    return sections
      .map((section) => {
        const categoryMatch =
          section.label.toLowerCase().includes(needle) ||
          section.description.toLowerCase().includes(needle);
        const items = categoryMatch
          ? section.items
          : section.items.filter((item) =>
              [item.name, item.description, item.id, item.levelLabel, ...item.tags]
                .join(" ")
                .toLowerCase()
                .includes(needle),
            );
        return { ...section, items };
      })
      .filter((section) => section.items.length > 0);
  }, [needle, sections]);

  const librarySections = useMemo(() => librarySectionsForMode(sections, mode), [sections, mode]);
  const visibleSections = useMemo(
    () => librarySectionsForMode(matchedSections, mode),
    [matchedSections, mode],
  );

  const displayedCount = countEntries(visibleSections);
  const libraryCount = countEntries(librarySections);
  const hiddenMatches = mode === "easy" ? hiddenInEasy(matchedSections) : 0;
  const hiddenTotal = hiddenInEasy(sections);
  const searching = needle.length > 0;
  const easy = mode === "easy";

  const toggleExpanded = (id: string) => {
    setExpanded((current) => (current === id ? null : id));
    setPreviewError(null);
  };

  const runPreview = async (item: PaletteItem) => {
    if (!onPreview || previewBusy) return;
    setPreviewBusy(item.id);
    setPreviewError(null);
    try {
      const result = await onPreview(item);
      setPreviews((current) => ({ ...current, [item.id]: result }));
      if (!result.valid && result.errors.length > 0) {
        setPreviewError(result.errors.join(" "));
      }
    } catch (cause: any) {
      setPreviewError(cause?.message || "Could not calculate this component.");
    } finally {
      setPreviewBusy(null);
    }
  };

  return (
    <aside
      className="w-72 shrink-0 h-full min-h-0 bg-[#1a1a1a] border border-[#333333] rounded-lg flex flex-col overflow-hidden"
      aria-label="Block Library"
    >
      <div className="p-3 border-b border-[#2a2a2a] shrink-0">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5 min-w-0">
            <Layers className="w-3.5 h-3.5 shrink-0 text-[#a3a3a3]" aria-hidden="true" />
            <h2 className="text-xs font-semibold text-[#f2f2f2] tracking-tight whitespace-nowrap">
              Block Library
            </h2>
          </div>
          {onModeChange ? (
            <ModeSwitch mode={mode} onChange={onModeChange} className="shrink-0" />
          ) : null}
        </div>
        <p className="mt-1 text-[10px] leading-relaxed text-[#737373]">
          {easy
            ? "Easy: the blocks that train as a backbone. The rest of the studio is unchanged."
            : "Advanced: every layer, stage module and preview component in the registry."}
        </p>

        <div className="relative mt-2.5">
          <Search
            className="w-3.5 h-3.5 absolute left-2.5 top-1/2 -translate-y-1/2 text-[#737373]"
            aria-hidden="true"
          />
          <input
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            placeholder={easy ? "Search blocks, tags..." : "Search blocks, layers, tags..."}
            aria-label="Search blocks"
            className="w-full h-8 rounded border border-[#333333] bg-[#141414] pl-8 pr-8 text-[11px] text-[#e5e5e5] placeholder:text-[#5c5c5c] focus:outline-none focus:border-[#525252]"
          />
          {query && (
            <button
              type="button"
              onClick={() => setQuery("")}
              className="absolute right-1.5 top-1/2 -translate-y-1/2 p-1 rounded text-[#737373] hover:text-[#e5e5e5] hover:bg-[#262626]"
              aria-label="Clear search"
            >
              <X className="w-3 h-3" />
            </button>
          )}
        </div>

        <div className="mt-2 flex items-center justify-between text-[9px] font-mono-num text-[#666666]">
          <span aria-live="polite">
            {loading
              ? "loading"
              : searching
                ? String(displayedCount) + " / " + String(totalCount)
                : easy
                  ? String(libraryCount) + " / " + String(totalCount) + " blocks"
                  : String(totalCount) + " components"}
          </span>
          <span className="flex items-center gap-2">
            <span className="text-[#a3a3a3]">Layer</span>
            <span className="text-[#67e8f9]">Module</span>
            <span className="text-[#fbbf24]">Architecture Block</span>
          </span>
        </div>

        {easy && !loading && !error && (
          <p className="mt-1.5 text-[9px] leading-snug text-[#8a8a8a]">
            {searching
              ? hiddenMatches > 0 && visibleSections.length > 0
                ? String(hiddenMatches) + (hiddenMatches === 1 ? " more match is" : " more matches are") + " in Advanced."
                : null
              : hiddenTotal > 0
                ? String(hiddenTotal) + " layers, stage modules and preview components wait in Advanced."
                : null}
          </p>
        )}
      </div>

      <div className="flex-1 min-h-0 overflow-y-auto overscroll-contain">
        {loading && (
          <div className="p-3 space-y-2" aria-label="Loading block registry">
            {[0, 1, 2, 3, 4].map((row) => (
              <div key={row} className="h-12 rounded bg-[#202020] animate-pulse" />
            ))}
          </div>
        )}

        {!loading && error && (
          <div className="p-4 text-center">
            <AlertCircle className="w-5 h-5 text-[#f87171] mx-auto" aria-hidden="true" />
            <p className="mt-2 text-[11px] text-[#d4d4d4]">Block registry unavailable</p>
            <p className="mt-1 text-[10px] text-[#737373] leading-relaxed">{error}</p>
            {onRetry && (
              <button
                type="button"
                onClick={onRetry}
                className="mt-3 px-2.5 py-1.5 rounded border border-[#404040] text-[10px] text-[#e5e5e5] hover:bg-[#262626]"
              >
                Retry
              </button>
            )}
          </div>
        )}

        {!loading && !error && visibleSections.length === 0 && (
          <div className="p-6 text-center">
            <p className="text-[11px] text-[#a3a3a3]">No components match this search.</p>
            <p className="mt-1 text-[10px] text-[#666666]">
              {easy && hiddenMatches > 0
                ? String(hiddenMatches) + (hiddenMatches === 1 ? " match is" : " matches are") + " only in Advanced."
                : "Try a layer name, tag, or category."}
            </p>
            <button
              type="button"
              onClick={() => setQuery("")}
              className="mt-3 text-[10px] text-[#e5e5e5] underline underline-offset-2"
            >
              Clear search
            </button>
          </div>
        )}

        {!loading &&
          !error &&
          visibleSections.map((section) => (
            <section key={section.id} aria-labelledby={"palette-section-" + section.id}>
              <div className="sticky top-0 z-10 px-3 py-2 bg-[#1a1a1a]/95 backdrop-blur border-b border-[#262626]">
                <div className="flex items-center gap-1.5">
                  <span className="w-5 text-[9px] font-mono-num text-[#5c5c5c]">
                    {section.number}
                  </span>
                  <PaletteGlyph name={section.icon} className="w-3 h-3 text-[#737373]" />
                  <h3
                    id={"palette-section-" + section.id}
                    className="text-[10px] font-medium text-[#d4d4d4] tracking-wide flex-1 truncate"
                  >
                    {section.label}
                  </h3>
                  <span className="text-[9px] font-mono-num text-[#5c5c5c]">
                    {section.items.length}
                  </span>
                </div>
              </div>

              <div className="p-2 space-y-1.5">
                {section.items.map((item) => {
                  const isOpen = expanded === item.id;
                  const preview = previews[item.id];
                  const levelStyle = LEVEL_STYLES[item.level];
                  const tooltip =
                    item.name +
                    "\n" +
                    item.description +
                    "\nInput: " +
                    item.inputContract +
                    "\nOutput: " +
                    item.outputContract +
                    (item.deployable
                      ? "\nTrains as a backbone block."
                      : item.stageComposable
                        ? "\nRuns as a stage inside a block: select a block and add it under Stages."
                        : "\nPreview only: cannot be executed as a backbone block.");

                  return (
                    <article
                      key={item.id}
                      className={cn(
                        "rounded border bg-[#202020] transition-colors",
                        isOpen ? "border-[#525252]" : "border-[#2f2f2f] hover:border-[#404040]",
                      )}
                      title={tooltip}
                      aria-label={item.name + ", " + item.levelLabel}
                    >
                      <div className="flex items-start gap-1.5 p-2">
                        <span className="mt-0.5 p-1 rounded bg-[#171717] text-[#a3a3a3] shrink-0">
                          <PaletteGlyph name={item.icon} className="w-3 h-3" />
                        </span>

                        <button
                          type="button"
                          onClick={() => toggleExpanded(item.id)}
                          aria-expanded={isOpen}
                          aria-label={"Inspect " + item.name}
                          className="min-w-0 flex-1 text-left focus:outline-none focus-visible:ring-1 focus-visible:ring-[#737373] rounded"
                        >
                          <div className="flex items-start gap-1.5 min-w-0">
                            <span
                              className={cn(
                                "text-[11px] font-medium text-[#f2f2f2]",
                                isOpen ? "whitespace-normal break-words" : "truncate"
                              )}
                            >
                              {item.name}
                            </span>
                            <span
                              className={cn(
                                "shrink-0 rounded border px-1 py-px text-[8px] font-mono-num leading-tight",
                                levelStyle.badge,
                              )}
                            >
                              {item.levelLabel}
                            </span>
                            {!item.deployable && item.stageComposable && (
                              <span
                                className="shrink-0 rounded border border-[#164e63] bg-[#082f49]/70 px-1 py-px text-[8px] font-mono-num leading-tight text-[#67e8f9]"
                                title="Runs as a stage inside a block. Select a block on the canvas and add it under Stages."
                              >
                                STAGE
                              </span>
                            )}
                            {!item.deployable && !item.stageComposable && (
                              <span
                                className="shrink-0 rounded border border-[#4a3a1a] bg-[#2a2110] px-1 py-px text-[8px] font-mono-num leading-tight text-[#fbbf24]"
                                title="This component can be inspected and placed, but it is not executed as a backbone block."
                              >
                                PREVIEW
                              </span>
                            )}
                          </div>
                          <p
                            className={cn(
                              "mt-0.5 text-[10px] leading-snug text-[#8a8a8a]",
                              isOpen ? "text-[#a3a3a3]" : "line-clamp-1"
                            )}
                          >
                            {item.description}
                          </p>
                        </button>

                        <div className="flex items-center gap-0.5 shrink-0">
                          <button
                            type="button"
                            onClick={() => onAddNode(item)}
                            className="p-1 rounded text-[#737373] hover:text-[#f2f2f2] hover:bg-[#2e2e2e]"
                            aria-label={"Add " + item.name}
                            title={"Add " + item.name + " to canvas"}
                          >
                            <Plus className="w-3.5 h-3.5" />
                          </button>
                          <button
                            type="button"
                            onClick={() => toggleExpanded(item.id)}
                            className="p-1 rounded text-[#737373] hover:text-[#f2f2f2] hover:bg-[#2e2e2e]"
                            aria-label={isOpen ? "Collapse details" : "Show details"}
                          >
                            <ChevronDown
                              className={cn("w-3 h-3 transition-transform", isOpen && "rotate-180")}
                            />
                          </button>
                        </div>
                      </div>

                      {isOpen && (
                        <div className="border-t border-[#2a2a2a] px-2 py-2 space-y-2">
                          <div>
                            <div className="text-[8px] font-mono-num text-[#666666] mb-1">
                              TENSOR CONTRACT
                            </div>
                            <div className="space-y-1 text-[9px] leading-snug">
                              <div className="flex gap-1.5">
                                <span className="w-9 shrink-0 text-[#666666]">input</span>
                                <span className="text-[#c4c4c4] break-words">{item.inputContract}</span>
                              </div>
                              <div className="flex gap-1.5">
                                <span className="w-9 shrink-0 text-[#666666]">output</span>
                                <span className="text-[#c4c4c4] break-words">{item.outputContract}</span>
                              </div>
                            </div>
                          </div>

                          {item.children.length > 0 && (
                            <div>
                              <div className="text-[8px] font-mono-num text-[#666666] mb-1">
                                INTERNAL LAYERS
                              </div>
                              <div className="space-y-1">
                                {item.children.map((child) => (
                                  <div
                                    key={child.componentId + ":" + child.role}
                                    className="rounded border border-[#262626] bg-[#171717] px-1.5 py-1"
                                  >
                                    <div className="flex items-center gap-1.5 min-w-0">
                                      <span
                                        className={cn(
                                          "w-1 h-1 rounded-full shrink-0",
                                          LEVEL_STYLES[child.level].rule
                                        )}
                                      />
                                      <span className="text-[9px] text-[#d4d4d4] truncate">
                                        {child.name}
                                      </span>
                                    </div>
                                    <div className="mt-0.5 flex items-center justify-between gap-2 text-[8px]">
                                      <span
                                        className={cn(
                                          "font-mono-num",
                                          child.level === "architecture"
                                            ? "text-[#fbbf24]"
                                            : child.level === "module"
                                              ? "text-[#67e8f9]"
                                              : "text-[#737373]"
                                        )}
                                      >
                                        {child.levelLabel}
                                      </span>
                                      <span className="text-[#5c5c5c] truncate">{child.role}</span>
                                    </div>
                                  </div>
                                ))}
                              </div>
                            </div>
                          )}

                          <div>
                            <div className="text-[8px] font-mono-num text-[#666666] mb-1">
                              PARAMETERS
                            </div>
                            <p className="text-[9px] leading-snug text-[#8a8a8a]">
                              {item.parameterFormula}
                            </p>

                            {preview && preview.valid ? (
                              <div className="mt-1.5 rounded border border-[#2f2f2f] bg-[#171717] p-1.5">
                                <div className="flex items-center justify-between text-[9px]">
                                  <span className="text-[#8a8a8a]">Exact count</span>
                                  <span className="text-[#f2f2f2] font-mono-num">
                                    {formatParamCount(preview.parameter_count)}
                                  </span>
                                </div>
                                {Object.entries(preview.parameter_breakdown)
                                  .slice(0, 5)
                                  .map(([name, count]) => (
                                    <div
                                      key={name}
                                      className="mt-0.5 flex items-center justify-between gap-2 text-[8px]"
                                    >
                                      <span className="text-[#666666] truncate">{name}</span>
                                      <span className="text-[#a3a3a3] font-mono-num">
                                        {formatParamCount(count)}
                                      </span>
                                    </div>
                                  ))}
                              </div>
                            ) : (
                              <button
                                type="button"
                                onClick={() => runPreview(item)}
                                disabled={!onPreview || previewBusy === item.id}
                                className="mt-1.5 w-full h-6 rounded border border-[#3a3a3a] text-[9px] text-[#c4c4c4] hover:bg-[#262626] disabled:opacity-50 flex items-center justify-center gap-1"
                              >
                                {previewBusy === item.id ? (
                                  <Loader2 className="w-3 h-3 animate-spin" />
                                ) : (
                                  <Calculator className="w-3 h-3" />
                                )}
                                Count exact parameters
                              </button>
                            )}
                          </div>

                          {previewError && expanded === item.id && (
                            <p className="text-[9px] leading-snug text-[#f87171]">{previewError}</p>
                          )}

                          {item.notes && (
                            <p className="text-[9px] leading-snug text-[#737373]">{item.notes}</p>
                          )}

                          <div className="flex items-center justify-between gap-2 pt-0.5">
                            <div className="flex flex-wrap gap-1">
                              {item.tags.slice(0, 3).map((tag) => (
                                <span
                                  key={tag}
                                  className="rounded bg-[#262626] px-1 py-px text-[8px] text-[#737373]"
                                >
                                  {tag}
                                </span>
                              ))}
                            </div>
                            <button
                              type="button"
                              onClick={() => onAddNode(item)}
                              className="shrink-0 flex items-center gap-1 rounded border border-[#404040] px-1.5 py-1 text-[9px] text-[#e5e5e5] hover:bg-[#2e2e2e]"
                            >
                              <Check className="w-3 h-3" />
                              Add
                            </button>
                          </div>
                        </div>
                      )}
                    </article>
                  );
                })}
              </div>
            </section>
          ))}
      </div>

      <div className="shrink-0 border-t border-[#2a2a2a] px-3 py-2 text-[9px] leading-relaxed text-[#5c5c5c]">
        Drag-free placement: add a block, then move and connect it anywhere on the canvas.
      </div>
    </aside>
  );
};

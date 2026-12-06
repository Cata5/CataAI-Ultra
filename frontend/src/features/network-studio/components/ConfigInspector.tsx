"use client";

import React, { useEffect, useState } from "react";
import {
  DEFAULT_BUDGET_FINDER_SNAPSHOT,
  readBudgetFinderSnapshot,
  writeBudgetFinderSnapshot,
  type BudgetFinderSnapshot,
} from "../budgetFinderStorage";
import { Sliders, Trash2, Save, Copy, Info, Plus, Calculator, Loader2, CheckCircle2, AlertCircle, Target, RotateCcw, Settings2 } from "lucide-react";
import { cn, formatParamCount } from "@/lib/utils";
import { NumberField } from "@/components/ui/NumberField";
import { addStage, moveStage, removeStage, stagesOf } from "../composition";
import { api } from "@/services/api";
import type {
  NetworkComponent,
  NetworkComponentCatalog,
  NetworkComponentPreview,
} from "@/types/api";


interface ConfigInspectorProps {
  selectedNode: any | null;
  componentCatalog?: NetworkComponentCatalog | null;
  onUpdateNodeConfig: (nodeId: string, newConfig: Record<string, any>) => void;
  onRenameNode?: (nodeId: string, label: string) => void;
  onUpdateNodeStats?: (
    nodeId: string,
    stats: { params?: number; isValid?: boolean; previewErrors?: string[] },
  ) => void;
  onDeleteNode: (nodeId: string) => void;
  /** Edits the ordered stages a block runs before its own component. */
  onChangeNodeStages?: (nodeId: string, stages: { id: string; config: Record<string, any> }[]) => void;
  /** Residual connection options for a composed block. */
  onChangeNodeOptions?: (
    nodeId: string,
    options: { residual?: boolean; residualScale?: number },
  ) => void;
  globalConfig: {
    id: string;
    name: string;
    task_type: string;
    architecture_type: string;
    vocab_size: number;
    d_model: number;
    n_layers: number;
    n_q: number;
    n_kv: number;
    d_h: number;
    d_ff: number;
    kernel_size: number;
    conv_kernel_size: number;
    use_local_conv?: boolean;
    tied_embeddings: boolean;
  };
  onUpdateGlobalConfig: (updates: Partial<any>) => void;
  onSaveNetwork: () => void;
  onCloneNetwork: () => void;
  onLoadTemplate: (templateId: string) => void;
 onApplyBudgetPlan?: (plan: any) => void;
  onNewScratch?: () => void;
  onDeleteNetwork?: () => void;
  onShowInfo?: (layerType: string) => void;
  hardwareVramGb?: number;
  templates: any[];
  registeredNetworks?: any[];
  isSaving?: boolean;
}

interface RegistryConfigFieldsProps {
  component: NetworkComponent;
  config: Record<string, any>;
  catalog: NetworkComponentCatalog | null;
  onChange: (config: Record<string, any>) => void;
  onStats?: (stats: { params?: number; isValid?: boolean; previewErrors?: string[] }) => void;
  onPreview?: (componentId: string, config: Record<string, any>) => Promise<NetworkComponentPreview>;
}

const RegistryConfigFields: React.FC<RegistryConfigFieldsProps> = ({
  component,
  config,
  catalog,
  onChange,
  onStats,
  onPreview,
}) => {
  const [preview, setPreview] = useState<NetworkComponentPreview | null>(null);
  const [busy, setBusy] = useState(false);
  const [previewError, setPreviewError] = useState<string | null>(null);
  const configKey = JSON.stringify(config);
  const schemaFields = component.config_schema;
  const visibleFields = schemaFields;

  useEffect(() => {
    setPreview(null);
    setPreviewError(null);
  }, [component.id, configKey]);

  const update = (key: string, value: any) => {
    onChange({ ...config, [key]: value });
  };

  const runPreview = async () => {
    if (!onPreview || busy) return;
    setBusy(true);
    setPreviewError(null);
    try {
      const result = await onPreview(component.id, config);
      setPreview(result);
      if (result.valid) {
        onStats?.({ params: result.parameter_count, isValid: true, previewErrors: [] });
      } else {
        onStats?.({ isValid: false, previewErrors: result.errors });
      }
      if (!result.valid && result.errors.length > 0) {
        setPreviewError(result.errors.join(" "));
      }
    } catch (cause: any) {
      setPreviewError(cause?.message || "Could not validate this component.");
      onStats?.({ isValid: false, previewErrors: [cause?.message || "Validation failed"] });
    } finally {
      setBusy(false);
    }
  };

  const childComponent = (componentId: string) =>
    catalog?.components.find((entry) => entry.id === componentId);
  const childName = (componentId: string) =>
    childComponent(componentId)?.name || componentId;

  return (
    <div className="space-y-2.5">
      <div className="rounded border border-[#2f2f2f] bg-[#1b1b1b] p-2">
        <div className="flex items-start justify-between gap-2">
          <div className="min-w-0">
            <div className="text-[10px] font-semibold text-[#f2f2f2] leading-snug">
              {component.name}
            </div>
            <div className="mt-1 flex flex-wrap items-center gap-1">
              <span className="rounded border border-[#404040] px-1 py-px text-[8px] text-[#a3a3a3]">
                {component.level_label}
              </span>
              <span className="text-[8px] font-mono-num text-[#666666]">
                {component.id}
              </span>
            </div>
          </div>
          <button
            type="button"
            onClick={() => onChange({ ...component.default_config })}
            className="shrink-0 p-1 rounded text-[#737373] hover:text-[#f2f2f2] hover:bg-[#262626]"
            title="Reset to catalog defaults"
            aria-label="Reset to catalog defaults"
          >
            <RotateCcw className="w-3 h-3" />
          </button>
        </div>
        <p className="mt-1.5 text-[9px] leading-relaxed text-[#8a8a8a]">
          {component.description}
        </p>
      </div>

      {(
        <div className="rounded border border-[#2f2f2f] bg-[#1b1b1b] p-2 space-y-1">
          <div className="text-[8px] font-mono-num text-[#666666]">TENSOR CONTRACT</div>
          <div className="flex gap-1.5 text-[9px] leading-snug">
            <span className="w-9 shrink-0 text-[#666666]">input</span>
            <span className="text-[#c4c4c4] break-words">{component.input_contract}</span>
          </div>
          <div className="flex gap-1.5 text-[9px] leading-snug">
            <span className="w-9 shrink-0 text-[#666666]">output</span>
            <span className="text-[#c4c4c4] break-words">{component.output_contract}</span>
          </div>
        </div>
      )}

      {component.children.length > 0 && (
        <div className="rounded border border-[#2f2f2f] bg-[#1b1b1b] p-2">
          <div className="text-[8px] font-mono-num text-[#666666] mb-1">INTERNAL LAYERS</div>
          <div className="space-y-1">
            {component.children.map((child) => {
              const resolved = childComponent(child.component_id);
              const childLevel = resolved?.level || "layer";
              return (
                <div
                  key={child.component_id + ":" + child.role}
                  className="rounded border border-[#262626] bg-[#171717] px-1.5 py-1"
                >
                  <div className="flex items-center gap-1.5 min-w-0">
                    <span
                      className={
                        "w-1 h-1 rounded-full shrink-0 " +
                        (childLevel === "architecture"
                          ? "bg-[#f59e0b]"
                          : childLevel === "module"
                            ? "bg-[#22d3ee]"
                            : "bg-[#525252]")
                      }
                    />
                    <span className="text-[9px] text-[#d4d4d4] truncate">
                      {childName(child.component_id)}
                    </span>
                  </div>
                  <div className="mt-0.5 flex items-center justify-between gap-2 text-[8px]">
                    <span
                      className={
                        "font-mono-num " +
                        (childLevel === "architecture"
                          ? "text-[#fbbf24]"
                          : childLevel === "module"
                            ? "text-[#67e8f9]"
                            : "text-[#737373]")
                      }
                    >
                      {resolved?.level_label || "Layer"}
                    </span>
                    <span className="text-[#5c5c5c] truncate">{child.role}</span>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}

      <div className="pt-2 border-t border-[#262626] space-y-2">
        <div className="flex items-center justify-between">
          <span className="text-[10px] text-[#737373] uppercase font-medium">Parameters</span>
          <span className="text-[8px] font-mono-num text-[#5c5c5c]">
            {`${schemaFields.length} fields`}
          </span>
        </div>

        {visibleFields.map((field) => {
          const value = config[field.key] ?? field.default;
          return (
            <div key={field.key}>
              <label
                className="flex items-center gap-1 text-[10px] text-[#a3a3a3] mb-0.5"
                title={field.description}
              >
                <span>{field.label}</span>
                <span className="text-[8px] font-mono-num text-[#5c5c5c]">{field.key}</span>
              </label>
              {field.type === "bool" ? (
                <button
                  type="button"
                  role="switch"
                  aria-checked={Boolean(value)}
                  aria-label={field.label}
                  onClick={() => update(field.key, !value)}
                  className="flex w-full items-center justify-between rounded border border-[#333333] bg-[#171717] px-2 py-1 text-[10px] text-[#d4d4d4] hover:border-[#404040]"
                >
                  <span>{value ? "Enabled" : "Disabled"}</span>
                  <span
                    className={cn(
                      "relative h-3 w-5 rounded-full transition-colors",
                      value ? "bg-[#67e8f9]" : "bg-[#404040]",
                    )}
                  >
                    <span
                      className={cn(
                        "absolute top-0.5 h-2 w-2 rounded-full bg-[#171717] transition-all",
                        value ? "left-2.5" : "left-0.5",
                      )}
                    />
                  </span>
                </button>
              ) : field.type === "str" && field.options ? (
                <select
                  aria-label={field.label}
                  value={String(value)}
                  onChange={(event) => update(field.key, event.target.value)}
                  className="input"
                >
                  {field.options.map((option) => (
                    <option key={option} value={option}>
                      {option}
                    </option>
                  ))}
                </select>
              ) : field.type === "str" ? (
                <input
                  type="text"
                  aria-label={field.label}
                  value={String(value ?? "")}
                  onChange={(event) => update(field.key, event.target.value)}
                  className="input"
                />
              ) : (
                <NumberField
                  aria-label={field.label}
                  value={Number(value)}
                  min={field.min}
                  max={field.max}
                  integer={field.type === "int"}
                  fallback={Number(field.default)}
                  onValueChange={(next) => update(field.key, next)}
                  className="input"
                />
              )}
              {field.description && (
                <p className="mt-0.5 text-[8px] leading-snug text-[#5c5c5c]">
                  {field.description}
                </p>
              )}
            </div>
          );
        })}
      </div>

      {(
        <div className="pt-2 border-t border-[#262626]">
        <div className="text-[8px] font-mono-num text-[#666666] mb-1">PARAMETER FORMULA</div>
        <p className="text-[9px] leading-snug text-[#8a8a8a]">{component.parameter_formula}</p>
        <button
          type="button"
          onClick={runPreview}
          disabled={busy || !onPreview}
          className="mt-2 w-full h-7 rounded border border-[#404040] text-[10px] text-[#e5e5e5] hover:bg-[#262626] disabled:opacity-50 flex items-center justify-center gap-1.5"
        >
          {busy ? <Loader2 className="w-3 h-3 animate-spin" /> : <Calculator className="w-3 h-3" />}
          Validate & count exact parameters
        </button>
        {previewError && (
          <div className="mt-2 rounded border border-[#7f1d1d] bg-[#2a1212] p-1.5 text-[9px] leading-snug text-[#fca5a5]">
            {previewError}
          </div>
        )}
        {preview && preview.valid && (
          <div className="mt-2 rounded border border-[#2f2f2f] bg-[#171717] p-2">
            <div className="flex items-center justify-between text-[10px]">
              <span className="flex items-center gap-1 text-[#4ade80]">
                <CheckCircle2 className="w-3 h-3" /> Valid
              </span>
              <span className="font-mono-num text-[#f2f2f2]">
                {formatParamCount(preview.parameter_count)}
              </span>
            </div>
            {Object.entries(preview.parameter_breakdown).map(([name, count]) => (
              <div
                key={name}
                className="mt-1 flex items-center justify-between gap-2 text-[8px]"
              >
                <span className="text-[#666666] truncate">{name}</span>
                <span className="text-[#a3a3a3] font-mono-num">{formatParamCount(count)}</span>
              </div>
            ))}
          </div>
        )}
      </div>
      )}
    </div>
  );
};

export const ConfigInspector: React.FC<ConfigInspectorProps> = ({
  selectedNode,
  componentCatalog = null,
  onUpdateNodeConfig,
  onRenameNode,
  onUpdateNodeStats,
  onDeleteNode,
  onChangeNodeStages,
  globalConfig,
  onUpdateGlobalConfig,
  onSaveNetwork,
  onCloneNetwork,
  onLoadTemplate,
 onApplyBudgetPlan,
  onNewScratch,
  onDeleteNetwork,
  onShowInfo,
  onChangeNodeOptions,
  hardwareVramGb,
  templates,
  registeredNetworks = [],
  isSaving = false,
}) => {
  // Start from the deterministic server snapshot, then hydrate the saved
  // session after mount. Reading localStorage in the initializer would make
  // the first client render differ from the server HTML.
  const [budgetSnapshot, setBudgetSnapshot] = useState<BudgetFinderSnapshot>(
    DEFAULT_BUDGET_FINDER_SNAPSHOT
  );
  const [budgetHydrated, setBudgetHydrated] = useState(false);
  const [budgetBusy, setBudgetBusy] = useState(false);
  const [budgetError, setBudgetError] = useState<string | null>(null);
  const [budgetChoice, setBudgetChoice] = useState(0);
  const [stagePick, setStagePick] = useState("");
  const [openStageIndex, setOpenStageIndex] = useState<number | null>(null);
  const budgetTarget = budgetSnapshot.target;
  const budgetPlan = budgetSnapshot.plan;

  useEffect(() => {
    const stored = readBudgetFinderSnapshot();
    setBudgetSnapshot(stored);
    setBudgetChoice(stored.choice);
    setBudgetHydrated(true);
  }, []);

  useEffect(() => {
    if (!budgetHydrated) return;
    writeBudgetFinderSnapshot(budgetSnapshot);
  }, [budgetHydrated, budgetSnapshot]);

  // A stage editor belongs to the node it was opened on.
  useEffect(() => {
    setOpenStageIndex(null);
  }, [selectedNode?.id]);

  const updateBudgetSnapshot = (patch: Partial<BudgetFinderSnapshot>) => {
    setBudgetSnapshot((prev) => ({ ...prev, ...patch }));
  };

  const selectBudgetCandidate = (index: number) => {
    setBudgetChoice(index);
    updateBudgetSnapshot({ choice: index });
  };

  const handlePlanBudget = async () => {
    const raw = budgetTarget.trim();
    if (!raw) {
      setBudgetError("Enter a target parameter count, e.g. 48.5M.");
      return;
    }
    setBudgetBusy(true);
    setBudgetError(null);
    updateBudgetSnapshot({ plan: null, choice: 0 });
    setBudgetChoice(0);
    try {
      const tiedEmbeddings = globalConfig.tied_embeddings !== false;
      const architecture = {
        ...globalConfig,
        architecture_family: globalConfig.architecture_type || "decoder_only",
        conv_kernel_size:
          globalConfig.conv_kernel_size ?? globalConfig.kernel_size ?? 4,
        tie_word_embeddings: tiedEmbeddings,
        tied_embeddings: tiedEmbeddings,
        use_local_conv:
          typeof (globalConfig as any).use_local_conv === "boolean"
            ? Boolean((globalConfig as any).use_local_conv)
            : String(globalConfig.architecture_type || "").includes("hybrid"),
      };
      const plan = await api.recommendBudget(raw, architecture, {
        hardware_total_vram_gb: hardwareVramGb,
        attention_type:
          budgetSnapshot.attentionType === "auto"
            ? null
            : budgetSnapshot.attentionType,
        tolerance:
          Math.max(0, Math.min(25, Number(budgetSnapshot.tolerancePercent) || 0)) /
          100,
      });
      if (!plan || plan.error) {
        throw new Error(plan?.error || "The budget solver returned no plan.");
      }
      updateBudgetSnapshot({ plan, choice: 0 });
      setBudgetChoice(0);
    } catch (e: any) {
      setBudgetError(e?.message || String(e));
    } finally {
      setBudgetBusy(false);
    }
  };

  const budgetCandidates: any[] = Array.isArray(budgetPlan?.candidates)
    ? budgetPlan.candidates
    : [];
  const activeCandidate =
    budgetCandidates.length > 0
      ? budgetCandidates[Math.min(Math.max(budgetChoice, 0), budgetCandidates.length - 1)]
      : null;
  const activeConfig = activeCandidate?.config || budgetPlan?.config;
  const activeWarnings: string[] = Array.from(
    new Set(
      Array.isArray(activeCandidate?.warnings)
        ? activeCandidate.warnings
        : Array.isArray(budgetPlan?.warnings)
          ? budgetPlan.warnings
          : []
    )
  );
  const activeMemory = activeCandidate?.memory || budgetPlan?.memory || {};
  const activeFeasibility = activeCandidate?.feasibility || budgetPlan?.feasibility || {};
  const activeScore = Number(activeCandidate?.score ?? budgetPlan?.score ?? 0);
  const activePenalty = Number(activeCandidate?.penalty ?? budgetPlan?.penalty ?? 0);
  const activeScoreDetails: any[] = Array.isArray(activeCandidate?.score_details)
    ? activeCandidate.score_details
    : Array.isArray(budgetPlan?.score_details)
      ? budgetPlan.score_details
      : [];
  const activeWithinTolerance =
    activeCandidate?.within_tolerance ?? budgetPlan?.within_tolerance ?? true;
  const activeTolerancePercent =
    Number(
      budgetPlan?.tolerance ??
        (Number(budgetSnapshot.tolerancePercent) || 0) / 100
    ) * 100;
  const compareRows: Array<{ key: string; label: string; value: (candidate: any) => string }> = [
    {
      key: "vocab",
      label: "Vocab / family",
      value: (candidate) =>
        String(candidate.config?.vocab_size ?? "—") +
        " / " +
        String(candidate.config?.architecture_family || candidate.config?.architecture_type || "—"),
    },
    {
      key: "params",
      label: "Parameters",
      value: (candidate) => formatParamCount(Number(candidate.estimated_parameters || 0)),
    },
    {
      key: "delta",
      label: "Delta / error",
      value: (candidate) =>
        Number(candidate.parameter_delta || 0).toLocaleString() +
        " / " +
        (Number(candidate.relative_error || 0) * 100).toFixed(3) +
        "%",
    },
    { key: "hidden", label: "Hidden / depth", value: (candidate) => String(candidate.d_model) + "d / " + String(candidate.n_layers) + "L" },
    {
      key: "heads",
      label: "Heads / dim",
      value: (candidate) =>
        String(candidate.n_q) +
        "Q / " +
        String(candidate.n_kv) +
        "KV / h" +
        String(candidate.d_h),
    },
    {
      key: "ffn",
      label: "FFN dim / ratio",
      value: (candidate) =>
        String(candidate.d_ff) +
        (candidate.ffn_ratio ? " / " + Number(candidate.ffn_ratio).toFixed(2) + "x" : ""),
    },
    {
      key: "kv",
      label: "KV vs MHA",
      value: (candidate) =>
        typeof candidate.kv_cache_efficiency === "number"
          ? String(Math.round((1 - Number(candidate.kv_cache_efficiency)) * 100)) +
            "% smaller than MHA"
          : "—",
    },
    {
      key: "train",
      label: "Train / full FT",
      value: (candidate) => Number(candidate.estimated_training_vram_gb || 0).toFixed(2) + " GB",
    },
    {
      key: "infer",
      label: "Inference",
      value: (candidate) => Number(candidate.estimated_inference_vram_gb || 0).toFixed(2) + " GB",
    },
    {
      key: "quant",
      label: "4-bit infer",
      value: (candidate) => Number(candidate.estimated_quantized_4bit_inference_vram_gb || 0).toFixed(2) + " GB",
    },
    {
      key: "status",
      label: "Tolerance / warnings",
      value: (candidate) =>
        (candidate.within_tolerance ? "inside" : "outside") +
        " / " +
        String(Array.isArray(candidate.warnings) ? candidate.warnings.length : 0) +
        " warning(s)",
    },
    {
      key: "fits",
      label: "Fits (hardware)",
      value: (candidate) => {
        const flags = candidate.feasibility || {};
        if (flags.hardware_total_vram_gb == null) return "no VRAM limit";
        return [
          "train " + (flags.fits_training ? "yes" : "no"),
          "infer " + (flags.fits_inference ? "yes" : "no"),
          "4-bit " + (flags.fits_quantized_inference ? "yes" : "no"),
        ].join("; ");
      },
    },
    {
      key: "score",
      label: "Score / penalty",
      value: (candidate) => Number(candidate.score || 0).toFixed(1) + " / " + Number(candidate.penalty || 0).toFixed(2),
    },
  ];

  const applyBudgetPlan = () => {
    if (!activeConfig || !onApplyBudgetPlan) return;
    onApplyBudgetPlan({
      ...budgetPlan,
      config: activeConfig,
      attention_mode: activeCandidate?.attention_type || budgetPlan?.attention_mode,
      recommended_parameters:
        activeCandidate?.estimated_parameters ?? budgetPlan?.recommended_parameters,
      parameter_delta:
        activeCandidate?.parameter_delta ?? budgetPlan?.parameter_delta,
      relative_error:
        activeCandidate?.relative_error ?? budgetPlan?.relative_error,
      score: activeCandidate?.score ?? budgetPlan?.score,
      memory: activeCandidate?.memory ?? budgetPlan?.memory,
      warnings: activeCandidate?.warnings ?? budgetPlan?.warnings,
    });
  };
  const defaultTemplateIds = [
    "general_causal_48m",
    "mini_gpt_15m",
    "bert_encoder_25m",
    "conv1d_network_4m",
    "deep_mlp_5m",
    "hybrid_cnn_transformer_20m",
  ];
  const isCustom = !defaultTemplateIds.includes(globalConfig.id);

  const customNetworks = registeredNetworks.filter((n) => !defaultTemplateIds.includes(n.id));
  const baseTemplates = templates.length > 0 ? templates : registeredNetworks.filter((n) => defaultTemplateIds.includes(n.id));

  if (selectedNode) {
    const { id, data } = selectedNode;
    const config = data.config || {};
    const component =
      componentCatalog?.components.find((entry) => entry.id === data.componentId) ||
      componentCatalog?.components.find((entry) =>
        entry.legacy_layer_types?.includes(data.layerType),
      ) ||
      null;
    const registryConfig = Object.fromEntries(
      Object.entries(config).filter(([key]) => key !== "label"),
    );
    const nodeKind =
      component?.level === "architecture"
        ? "Block"
        : component?.level === "module"
          ? "Module"
          : "Layer";

    const handleChange = (key: string, value: any) => {
      onUpdateNodeConfig(id, { ...registryConfig, [key]: value });
    };

    return (
      <div className="w-72 panel bg-[#202020] border-[#333333] rounded-lg p-3 flex flex-col h-full overflow-hidden select-none font-mono text-xs">
        <div className="flex items-center justify-between pb-2 mb-2.5 border-b border-[#262626]">
          <div className="flex items-center gap-1.5">
            <Sliders className="w-3.5 h-3.5 text-[#737373]" />
            <span className="font-semibold text-[#F2F2F2] uppercase tracking-wide text-xs">
              Node Inspector
            </span>
          </div>
          <button
            onClick={() => onDeleteNode(id)}
            className="p-1 rounded text-[#f87171] hover:bg-[rgba(248,113,113,0.1)] transition-colors"
            title="Delete Node"
          >
            <Trash2 className="w-3.5 h-3.5" />
          </button>
        </div>

        <div className="flex-1 overflow-y-auto space-y-2.5 pr-0.5">
          <div>
            <label className="text-[10px] text-[#737373] uppercase font-medium block mb-1">
              {nodeKind} Label
            </label>
            <input
              type="text"
              value={data.label || ""}
              onChange={(e) =>
                onRenameNode
                  ? onRenameNode(id, e.target.value)
                  : onUpdateNodeConfig(id, { ...config, label: e.target.value })
              }
              className="input"
            />
          </div>

          <div>
            <label className="text-[10px] text-[#737373] uppercase font-medium block mb-1">
              {component ? "Registry Component" : "Layer Type"}
            </label>
            <div className="flex items-center justify-between p-2 rounded bg-[#1B1B1B] border border-[#262626]">
              <span className="text-[#F2F2F2] font-semibold">
                {component?.name || data.layerType}
              </span>
              {onShowInfo && (
                <button
                  type="button"
                  onClick={() => onShowInfo(component?.id || data.layerType)}
                  className="text-[#737373] hover:text-[#F2F2F2] transition-colors"
                  title="View layer documentation"
                >
                  <Info className="w-3.5 h-3.5" />
                </button>
              )}
            </div>
          </div>

          {/* Composed stages: primitives this block runs before itself. */}
          {onChangeNodeStages && (nodeKind !== "Layer" || stagesOf(selectedNode).length > 0) && (
            <div className="pt-2 border-t border-[#262626] space-y-1.5" aria-label="Composed stages">
              <div className="flex items-center justify-between">
                <span className="text-[10px] text-[#737373] uppercase font-medium">
                  Stages
                </span>
                <span className="text-[9px] font-mono-num text-[#525252]">
                  {stagesOf(selectedNode).length}
                </span>
              </div>
              <p className="text-[9px] leading-relaxed text-[#737373]">
                Stages run inside this block, in order, before its own component. They are
                trained, not decoration.
              </p>

              {stagesOf(selectedNode).map((stage, index) => (
                <div
                  key={stage.id + ":" + String(index)}
                  className="flex items-center gap-1 rounded border border-[#262626] bg-[#1B1B1B] px-1.5 py-1"
                >
                  <span className="w-3 text-[9px] font-mono-num text-[#525252]">{index + 1}</span>
                  <span className="flex-1 text-[10px] text-[#D4D4D4] truncate">
                    {componentCatalog?.components.find((entry) => entry.id === stage.id)?.name || stage.id}
                  </span>
                  {(
                    <button
                      type="button"
                      aria-label={"Edit stage " + stage.id + " settings"}
                      aria-expanded={openStageIndex === index}
                      onClick={() => setOpenStageIndex(openStageIndex === index ? null : index)}
                      className="p-0.5 rounded text-[#737373] hover:text-[#F2F2F2]"
                      title="Stage parameters"
                    >
                      <Settings2 className="w-3 h-3" />
                    </button>
                  )}
                  <button
                    type="button"
                    aria-label={"Move stage " + stage.id + " up"}
                    disabled={index === 0}
                    onClick={() =>
                      onChangeNodeStages(id, moveStage(stagesOf(selectedNode), index, -1))
                    }
                    className="p-0.5 text-[#737373] hover:text-[#F2F2F2] disabled:opacity-30"
                  >
                    ↑
                  </button>
                  <button
                    type="button"
                    aria-label={"Move stage " + stage.id + " down"}
                    disabled={index === stagesOf(selectedNode).length - 1}
                    onClick={() => onChangeNodeStages(id, moveStage(stagesOf(selectedNode), index, 1))}
                    className="p-0.5 text-[#737373] hover:text-[#F2F2F2] disabled:opacity-30"
                  >
                    ↓
                  </button>
                  <button
                    type="button"
                    aria-label={"Remove stage " + stage.id}
                    onClick={() => onChangeNodeStages(id, removeStage(stagesOf(selectedNode), index))}
                    className="p-0.5 text-[#f87171] hover:bg-[rgba(248,113,113,0.1)] rounded"
                  >
                    ×
                  </button>
                </div>
              ))}

              {
                onChangeNodeStages &&
                openStageIndex !== null &&
                stagesOf(selectedNode)[openStageIndex] &&
                (() => {
                  const openStage = stagesOf(selectedNode)[openStageIndex];
                  const stageComponent = componentCatalog?.components.find(
                    (entry) => entry.id === openStage.id
                  );
                  if (!stageComponent) return null;
                  return (
                    <div
                      className="rounded border border-[#2f2f2f] bg-[#171717] p-2 space-y-2"
                      aria-label={"Stage settings " + openStage.id}
                    >
                      <div className="flex items-center justify-between">
                        <span className="text-[9px] font-mono-num text-[#a3a3a3]">
                          {stageComponent.name}
                        </span>
                        <button
                          type="button"
                          onClick={() => setOpenStageIndex(null)}
                          className="text-[9px] text-[#737373] hover:text-[#F2F2F2]"
                        >
                          Close
                        </button>
                      </div>
                      <RegistryConfigFields
                        key={openStage.id + ":" + String(openStageIndex)}
                        component={stageComponent}
                        config={openStage.config}
                        catalog={componentCatalog}
                        onChange={(nextConfig) =>
                          onChangeNodeStages(
                            id,
                            stagesOf(selectedNode).map((entry, position) =>
                              position === openStageIndex
                                ? { id: entry.id, config: { ...entry.config, ...nextConfig } }
                                : entry
                            )
                          )
                        }
                      />
                    </div>
                  );
                })()}

              <div className="flex items-center gap-1">
                <select
                  aria-label="Stage component"
                  value={stagePick}
                  onChange={(event) => setStagePick(event.target.value)}
                  className="input flex-1 text-[10px]"
                >
                  <option value="">Add stage…</option>
                  {(componentCatalog?.components || [])
                    .filter((entry) => entry.stage_composable)
                    .map((entry) => (
                      <option key={entry.id} value={entry.id}>
                        {entry.name}
                      </option>
                    ))}
                </select>
                <button
                  type="button"
                  disabled={!stagePick}
                  onClick={() => {
                    const picked = componentCatalog?.components.find(
                      (entry) => entry.id === stagePick
                    );
                    onChangeNodeStages(
                      id,
                      addStage(stagesOf(selectedNode), stagePick, picked?.default_config || {})
                    );
                    setStagePick("");
                  }}
                  className="px-1.5 py-1 rounded border border-[#404040] text-[10px] text-[#E5E5E5] hover:bg-[#2a2a2a] disabled:opacity-40"
                >
                  Add
                </button>
              </div>
            </div>
          )}

          {/* Residual over a composed chain: only meaningful once stages exist. */}
          {onChangeNodeOptions && stagesOf(selectedNode).length > 0 && (
            <div
              className="pt-2 border-t border-[#262626] space-y-1.5"
              aria-label="Block options"
            >
              <span className="text-[10px] text-[#737373] uppercase font-medium">Block</span>
              <label className="flex items-center justify-between text-[10px] text-[#D4D4D4]">
                <span>Residual connection</span>
                <input
                  type="checkbox"
                  aria-label="Residual connection"
                  checked={Boolean(data.residual)}
                  onChange={(event) =>
                    onChangeNodeOptions(id, { residual: event.target.checked })
                  }
                  className="accent-[#D4D4D4]"
                />
              </label>
              {data.residual && (
                <div>
                  <label className="text-[9px] text-[#A3A3A3] block mb-0.5">Residual scale</label>
                  <NumberField
                    aria-label="Residual scale"
                    value={Number(data.residualScale ?? 1)}
                    min={0}
                    max={10}
                    integer={false}
                    fallback={1}
                    onValueChange={(residualScale) => onChangeNodeOptions(id, { residualScale })}
                    className="input"
                  />
                </div>
              )}
            </div>
          )}

          {/* Registry-backed component fields, or raw config for legacy nodes. */}
          {component ? (
            <RegistryConfigFields
              key={`${id}:${component.id}`}
              component={component}
              config={registryConfig}
              catalog={componentCatalog}
              onChange={(nextConfig) => onUpdateNodeConfig(id, nextConfig)}
              onStats={(stats) => onUpdateNodeStats?.(id, stats)}
              onPreview={(componentId, previewConfig) =>
                api.previewNetworkComponent(componentId, previewConfig)
              }
            />
          ) : (
            <div className="pt-2 border-t border-[#262626] space-y-2">
              <span className="text-[10px] text-[#737373] uppercase font-medium block">
                Parameters
              </span>

              {Object.keys(config).map((key) => {
                if (key === "label") return null;
                const val = config[key];
                const isNum = typeof val === "number";
                const isBool = typeof val === "boolean";

                return (
                  <div key={key}>
                    <label className="text-[10px] text-[#A3A3A3] block mb-0.5">{key}</label>
                    {isBool ? (
                      <input
                        type="checkbox"
                        checked={val}
                        onChange={(e) => handleChange(key, e.target.checked)}
                        className="accent-[#D4D4D4]"
                      />
                    ) : isNum ? (
                      <NumberField
                        aria-label={key}
                        value={Number(val)}
                        min={0}
                        max={65536}
                        integer={Number.isInteger(val)}
                        fallback={0}
                        onValueChange={(nextValue) => handleChange(key, nextValue)}
                        className="input"
                      />
                    ) : (
                      <input
                        type="text"
                        value={val ?? ""}
                        onChange={(e) => handleChange(key, e.target.value)}
                        className="input"
                      />
                    )}
                  </div>
                );
              })}
            </div>
          )}

          {data.params !== undefined && (
            <div className="p-2 rounded bg-[#1B1B1B] border border-[#262626] flex justify-between items-center text-[10px]">
              <span className="text-[#737373]">EST. WEIGHTS:</span>
              <span className="text-[#F2F2F2] font-mono-num font-medium">
                {formatParamCount(data.params)}
              </span>
            </div>
          )}
        </div>
      </div>
    );
  }

  return (
    <div className="w-72 panel bg-[#202020] border-[#333333] rounded-lg p-3 flex flex-col h-full overflow-hidden select-none font-mono text-xs">
      <div className="flex items-center justify-between pb-2 mb-2.5 border-b border-[#262626]">
        <div className="flex items-center gap-1.5">
          <Sliders className="w-3.5 h-3.5 text-[#737373]" />
          <span className="font-semibold text-[#F2F2F2] uppercase tracking-wide text-xs">
            Model Inspector
          </span>
        </div>
        <div className="flex items-center gap-1">
          {onNewScratch && (
            <button
              onClick={onNewScratch}
              className="p-1 rounded text-[#737373] hover:text-[#F2F2F2] hover:bg-[#262626] transition-colors"
              title="Design from scratch"
            >
              <Plus className="w-3.5 h-3.5" />
            </button>
          )}
          <button
            onClick={onCloneNetwork}
            className="p-1 rounded text-[#737373] hover:text-[#F2F2F2] hover:bg-[#262626] transition-colors"
            title="Clone model"
          >
            <Copy className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      <div className="flex-1 overflow-y-auto space-y-2.5 pr-0.5">
        {/* Template Selector */}
        <div>
          <label className="text-[10px] text-[#737373] uppercase font-medium block mb-1">
            Active Architecture
          </label>
          <select
            value={globalConfig.id}
            onChange={(e) => onLoadTemplate(e.target.value)}
            className="input"
          >
            {customNetworks.length > 0 && (
              <optgroup label="Custom Models">
                {customNetworks.map((n) => (
                  <option key={n.id} value={n.id}>
                    {n.name}
                  </option>
                ))}
              </optgroup>
            )}
            <optgroup label="Built-in Templates">
              {baseTemplates.map((t) => (
                <option key={t.id} value={t.id}>
                  {t.name}
                </option>
              ))}
            </optgroup>
          </select>
        </div>

        {/* Global Architecture Hyperparameters */}
        <div>
          <label className="text-[10px] text-[#737373] uppercase font-medium block mb-1">
            Model Identifier
          </label>
          <input
            type="text"
            value={globalConfig.id}
            onChange={(e) => onUpdateGlobalConfig({ id: e.target.value })}
            className="input"
          />
        </div>

        <div>
          <label className="text-[10px] text-[#737373] uppercase font-medium block mb-1">
            Display Name
          </label>
          <input
            type="text"
            value={globalConfig.name}
            onChange={(e) => onUpdateGlobalConfig({ name: e.target.value })}
            className="input"
          />
        </div>

        <div className="grid grid-cols-2 gap-2">
          <div>
            <label className="text-[10px] text-[#737373] uppercase font-medium block mb-0.5">
              Hidden Dim (d)
            </label>
            <NumberField
              aria-label="Hidden dimension"
              value={Number(globalConfig.d_model) || 512}
              min={16}
              max={16384}
              fallback={512}
              onValueChange={(d_model) => onUpdateGlobalConfig({ d_model })}
              className="input"
            />
          </div>

          <div>
            <label className="text-[10px] text-[#737373] uppercase font-medium block mb-0.5">
              Layers (N)
            </label>
            <NumberField
              aria-label="Layers"
              value={Number(globalConfig.n_layers) || 12}
              min={1}
              max={128}
              fallback={12}
              onValueChange={(n_layers) => onUpdateGlobalConfig({ n_layers })}
              className="input"
            />
          </div>
        </div>

        <div className="grid grid-cols-2 gap-2">
          <div>
            <label className="text-[10px] text-[#737373] uppercase font-medium block mb-0.5">
              Query Heads (n_q)
            </label>
            <NumberField
              aria-label="Query heads"
              value={Number(globalConfig.n_q) || 8}
              min={1}
              max={128}
              fallback={8}
              onValueChange={(n_q) => onUpdateGlobalConfig({ n_q })}
              className="input"
            />
          </div>

          <div>
            <label className="text-[10px] text-[#737373] uppercase font-medium block mb-0.5">
              KV Heads (n_kv)
            </label>
            <NumberField
              aria-label="KV heads"
              value={Number(globalConfig.n_kv) || 2}
              min={1}
              max={128}
              fallback={2}
              onValueChange={(n_kv) => onUpdateGlobalConfig({ n_kv })}
              className="input"
            />
          </div>
        </div>

        <div className="flex items-center justify-between text-[9px] text-[#737373]">
          <span>Head dim (d_h)</span>
          <span
            className={
              Number(globalConfig.n_q) * Number(globalConfig.d_h) ===
              Number(globalConfig.d_model)
                ? "text-[#A3A3A3]"
                : "text-[#f87171]"
            }
          >
            {Number(globalConfig.d_h) || Math.floor(
              (Number(globalConfig.d_model) || 512) /
                Math.max(1, Number(globalConfig.n_q) || 8)
            )}
            {Number(globalConfig.n_q) * Number(globalConfig.d_h) ===
            Number(globalConfig.d_model)
              ? " · matches"
              : " · mismatch"}
          </span>
        </div>

        <div className="grid grid-cols-2 gap-2">
          <div>
            <label className="text-[10px] text-[#737373] uppercase font-medium block mb-0.5">
              FFN Dim (d_ff)
            </label>
            <NumberField
              aria-label="FFN dimension"
              value={Number(globalConfig.d_ff) || 1280}
              min={16}
              max={65536}
              fallback={1280}
              onValueChange={(d_ff) => onUpdateGlobalConfig({ d_ff })}
              className="input"
            />
          </div>

          <div>
            <label className="text-[10px] text-[#737373] uppercase font-medium block mb-0.5">
              Vocab Size
            </label>
            <NumberField
              aria-label="Vocabulary size"
              value={Number(globalConfig.vocab_size) || 12288}
              min={128}
              max={300000}
              fallback={12288}
              onValueChange={(vocab_size) => onUpdateGlobalConfig({ vocab_size })}
              className="input"
            />
          </div>
        </div>

        <div>
          <label className="flex items-center gap-2 cursor-pointer pt-1">
            <input
              type="checkbox"
              checked={globalConfig.tied_embeddings}
              onChange={(e) =>
                onUpdateGlobalConfig({
                  tied_embeddings: e.target.checked,
                  tie_word_embeddings: e.target.checked,
                })
              }
              className="accent-[#D4D4D4]"
            />
            <span className="text-[11px] text-[#A3A3A3]">Tied Word Embeddings</span>
          </label>
        </div>
      </div>
 <div className="pt-2 border-t border-[#262626]">
 <div className="flex items-center gap-1.5 mb-1.5">
 <Calculator size={11} className="text-[#38bdf8]" />
 <span className="text-[10px] text-[#737373] uppercase font-medium">Parameter Budget</span>
 </div>
 <div className="flex gap-1.5">
 <input
 aria-label="Target parameter count"
 value={budgetTarget}
 onChange={(e) => {
   updateBudgetSnapshot({ target: e.target.value, plan: null, choice: 0 });
   setBudgetChoice(0);
   setBudgetError(null);
 }}
 onKeyDown={(e) => { if (e.key === "Enter") void handlePlanBudget(); }}
 placeholder="e.g. 48.5M or 150000000"
 className="input flex-1 min-w-0"
 />
 <button
 type="button"
 onClick={() => void handlePlanBudget()}
 disabled={budgetBusy || !budgetHydrated}
 className="px-2 py-1 rounded bg-[#38bdf8] text-[#0a0a0a] text-[10px] font-semibold disabled:opacity-50 inline-flex items-center gap-1 whitespace-nowrap"
 >
 {budgetBusy ? <Loader2 size={11} className="animate-spin" /> : <Target size={11} />}
 Find best
 </button>
 </div>
 <div className="grid grid-cols-2 gap-1.5 mt-1.5">
 <div>
 <label className="text-[9px] text-[#737373] uppercase block mb-0.5">Attention</label>
 <select
 aria-label="Attention layout to search"
 value={budgetSnapshot.attentionType}
 onChange={(e) => {
   const attentionType = e.target.value as "auto" | "mha" | "gqa" | "mqa";
   updateBudgetSnapshot({ attentionType, plan: null, choice: 0 });
   setBudgetChoice(0);
   setBudgetError(null);
 }}
 className="input w-full"
 >
 <option value="auto">Auto (compare)</option>
 <option value="gqa">GQA only</option>
 <option value="mha">MHA only</option>
 <option value="mqa">MQA only</option>
 </select>
 </div>
 <div>
 <label className="text-[9px] text-[#737373] uppercase block mb-0.5">Tolerance %</label>
 <NumberField
 aria-label="Target tolerance percent"
 value={Number(budgetSnapshot.tolerancePercent)}
 min={0}
 max={25}
 integer={false}
 fallback={2}
 onValueChange={(tolerancePercent) => {
   updateBudgetSnapshot({ tolerancePercent, plan: null, choice: 0 });
   setBudgetChoice(0);
   setBudgetError(null);
 }}
 className="w-full"
 />
 </div>
 </div>
 <p className="text-[9px] text-[#737373] mt-1 leading-snug">
 Auto compares legal MHA, GQA and MQA shapes. GQA keeps an exact divisor; MQA keeps exactly one KV head.
 </p>
 {hardwareVramGb ? (
 <p className="text-[9px] text-[#525252] mt-0.5">
 Scoring training, full fine-tuning, inference and KV cache against {hardwareVramGb.toFixed(1)} GB VRAM.
 </p>
 ) : null}
 {budgetError && (
 <div className="mt-1.5 flex items-start gap-1 text-[10px] text-[#f87171]">
 <AlertCircle size={11} className="mt-0.5 shrink-0" />
 <span>{budgetError}</span>
 </div>
 )}
 {budgetPlan && (
 <div className="mt-2 rounded border border-[#2a2a2a] bg-[#0d0d0d] p-2 space-y-2">
 <div className="flex items-center gap-1.5 text-[10px]">
 {activeWithinTolerance ? (
 <CheckCircle2 size={11} className="text-[#4ade80] shrink-0" />
 ) : (
 <AlertCircle size={11} className="text-[#fbbf24] shrink-0" />
 )}
 <span className={activeWithinTolerance ? "text-[#4ade80]" : "text-[#fbbf24]"}>
 {activeWithinTolerance ? "Valid plan inside tolerance" : "Closest valid plan (outside tolerance)"}
 </span>
 </div>


 {budgetCandidates.length > 0 ? (
 <div className="-mx-1 px-1 overflow-x-auto" aria-label="Candidate comparison">
 <div className="flex w-max gap-1.5 pb-1">
 {budgetCandidates.map((candidate, index) => {
 const selected = index === Math.min(Math.max(budgetChoice, 0), budgetCandidates.length - 1);
 return (
 <button
 key={"candidate-card-" + String(index)}
 type="button"
 onClick={() => selectBudgetCandidate(index)}
 aria-pressed={selected}
 className={cn(
 "w-[11.5rem] shrink-0 rounded border p-1.5 text-left align-top",
 selected
 ? "border-[#38bdf8] bg-[#10181d] text-[#F2F2F2]"
 : "border-[#262626] bg-[#111] text-[#A3A3A3] hover:border-[#3a3a3a] hover:text-[#D4D4D4]"
 )}
 >
 <div className="flex items-center justify-between gap-1">
 <span className={cn("text-[10px] font-semibold", selected && "text-[#38bdf8]")}>
 #{index + 1} {String(candidate.attention_type || "?").toUpperCase()}
 </span>
 {selected ? <CheckCircle2 size={10} className="text-[#38bdf8] shrink-0" /> : null}
 </div>
 <div className="mt-0.5 text-[8px] text-[#737373]">
 {Number(candidate.score || 0).toFixed(1)} / 100 · higher better ·{" "}
 {(Number(candidate.relative_error || 0) * 100).toFixed(3)}% off
 </div>
 <div className="mt-1 space-y-0.5">
 {compareRows.map((row) => (
 <div
 key={row.key}
 className="grid grid-cols-[minmax(0,1fr)_minmax(0,1.35fr)] gap-1 leading-tight"
 >
 <span className="text-[8px] text-[#666]">{row.label}</span>
 <span className="text-[8px] text-right break-words">{row.value(candidate)}</span>
 </div>
 ))}
 </div>
 </button>
 );
 })}
 </div>
 </div>
 ) : (
 <div className="grid grid-cols-2 gap-x-2 gap-y-1 text-[10px]">
 <span className="text-[#737373]">Architecture</span>
 <span className="text-[#D4D4D4] text-right">{activeConfig?.d_model}d × {activeConfig?.n_layers}L</span>
 <span className="text-[#737373]">Heads</span>
 <span className="text-[#D4D4D4] text-right">{activeConfig?.n_q}Q / {activeConfig?.n_kv}KV · head {activeConfig?.d_h}</span>
 <span className="text-[#737373]">FFN dim</span>
 <span className="text-[#D4D4D4] text-right">{activeConfig?.d_ff}</span>
 <span className="text-[#737373]">Parameters</span>
 <span className="text-[#D4D4D4] text-right">{formatParamCount(Number(budgetPlan.recommended_parameters || 0))}</span>
 </div>
 )}

 <div className="flex items-center justify-between gap-2 text-[10px]">
 <span className="text-[#737373]">
 Target {formatParamCount(Number(budgetPlan.target_parameters || 0))}
 </span>
 <span className="text-[#737373]">
 Tolerance ±{activeTolerancePercent.toFixed(1)}%
 </span>
 <span className={activeWithinTolerance ? "text-[#38bdf8] font-medium" : "text-[#fbbf24] font-medium"}>
 {(Number(activeCandidate?.relative_error ?? budgetPlan.relative_error ?? 0) * 100).toFixed(3)}% off
 </span>
 </div>

 {activeFeasibility.hardware_total_vram_gb != null ? (
 <div className="rounded border border-[#262626] px-1.5 py-1 text-[9px] leading-snug">
 <div className="text-[#737373]">
 VRAM {Number(activeFeasibility.hardware_total_vram_gb).toFixed(1)} GB · safe{' '}
 {activeFeasibility.safe_ceiling_gb != null ? Number(activeFeasibility.safe_ceiling_gb).toFixed(2) : "—"} GB
 </div>
 <div className="text-[#A3A3A3]">
 Train/full FT: {activeFeasibility.fits_training ? "fits" : "does not fit"} · Inference:{' '}
 {activeFeasibility.fits_inference ? "fits" : "does not fit"} · 4-bit inference:{' '}
 {activeFeasibility.fits_quantized_inference ? "fits" : "does not fit"}
 </div>
 </div>
 ) : (
 <p className="text-[9px] text-[#525252]">No VRAM limit supplied; memory is estimated but not scored.</p>
 )}

 <p
 className={cn(
 "text-[9px] leading-snug",
 activeFeasibility.fits_training ? "text-[#525252]" : "text-[#fbbf24]"
 )}
 >
 Never claim that a model fits in VRAM based solely on its quantized inference size.
 </p>

 <div className="grid grid-cols-2 gap-x-2 gap-y-0.5 text-[9px]">
 <span className="text-[#737373]">Training estimate</span>
 <span className="text-[#D4D4D4] text-right">
 {Number(activeCandidate?.estimated_training_vram_gb ?? activeMemory.total_training_vram_gb ?? 0).toFixed(2)} GB
 </span>
 <span className="text-[#737373]">Full fine-tune</span>
 <span className="text-[#D4D4D4] text-right">
 {Number(activeCandidate?.estimated_finetune_vram_gb ?? activeMemory.full_finetune_vram_gb ?? 0).toFixed(2)} GB
 </span>
 <span className="text-[#737373]">Inference + KV</span>
 <span className="text-[#D4D4D4] text-right">
 {Number(activeCandidate?.estimated_inference_vram_gb ?? activeMemory.inference_vram_gb ?? 0).toFixed(2)} GB
 </span>
 <span className="text-[#737373]">4-bit inference</span>
 <span className="text-[#D4D4D4] text-right">
 {Number(activeCandidate?.estimated_quantized_4bit_inference_vram_gb ?? activeMemory.quantized_4bit_inference_vram_gb ?? 0).toFixed(2)} GB
 </span>
 <span className="text-[#737373]">KV cache @ {String(activeMemory.kv_cache_context_tokens || activeConfig?.max_seq_len || 2048)} tok</span>
 <span className="text-[#D4D4D4] text-right">
 {Number(activeCandidate?.estimated_kv_cache_mb ?? activeMemory.kv_cache_mb ?? 0).toFixed(1)} MB
 </span>
 <span className="text-[#737373]">Score / penalty</span>
 <span className="text-[#D4D4D4] text-right">
 {activeScore.toFixed(1)} / 100 · raw {activePenalty.toFixed(2)}
 </span>
 </div>

 {activeWarnings.length > 0 && (
 <div className="space-y-1">
 {activeWarnings.map((warning, index) => (
 <div key={String(warning) + "-" + String(index)} className="flex items-start gap-1 text-[9px] text-[#fbbf24] leading-snug">
 <AlertCircle size={10} className="mt-0.5 shrink-0" />
 <span>{warning}</span>
 </div>
 ))}
 </div>
 )}

 {Array.isArray(activeCandidate?.explanations) && activeCandidate.explanations.length > 0 && (
 <details className="text-[9px] text-[#A3A3A3]">
 <summary className="cursor-pointer text-[#737373] hover:text-[#D4D4D4]">Why this plan</summary>
 <ul className="mt-1 space-y-0.5 pl-3 list-disc">
 {activeCandidate.explanations.map((reason: string, index: number) => (
 <li key={String(reason) + "-" + String(index)}>{reason}</li>
 ))}
 </ul>
 </details>
 )}

 {activeCandidate?.parameter_breakdown ? (
 <details className="text-[9px] text-[#A3A3A3]">
 <summary className="cursor-pointer text-[#737373] hover:text-[#D4D4D4]">
 Parameter breakdown · exact count
 </summary>
 <div className="mt-1 space-y-0.5">
 {Object.entries(activeCandidate.parameter_breakdown)
 .filter(([key]) => key !== "total")
 .map(([key, value]) => (
 <div key={key} className="flex items-center justify-between gap-2">
 <span className="text-[#737373] capitalize">{key.replaceAll("_", " ")}</span>
 <span className="text-[#D4D4D4]">{formatParamCount(Number(value || 0))}</span>
 </div>
 ))}
 <div className="flex items-center justify-between gap-2 border-t border-[#262626] pt-0.5">
 <span className="text-[#A3A3A3]">Total</span>
 <span className="text-[#F2F2F2]">{formatParamCount(Number(activeCandidate.estimated_parameters || 0))}</span>
 </div>
 </div>
 </details>
 ) : null}

 {activeScoreDetails.length > 0 && (
 <details className="text-[9px] text-[#A3A3A3]">
 <summary className="cursor-pointer text-[#737373] hover:text-[#D4D4D4]">
 Score breakdown · {activeScore.toFixed(1)}/100, higher is better
 </summary>
 <div className="mt-1 space-y-0.5">
 {activeScoreDetails.map((part: any, index: number) => (
 <div key={String(part.key || index)} className="flex items-start justify-between gap-1">
 <span className="min-w-0">
 <span className="text-[#D4D4D4]">{part.label}</span>
 {part.explanation ? <span className="block text-[#737373]">{part.explanation}</span> : null}
 </span>
 <span className="shrink-0 text-[#A3A3A3]">{Number(part.penalty || 0).toFixed(2)}</span>
 </div>
 ))}
 </div>
 </details>
 )}

 <button
 type="button"
 onClick={applyBudgetPlan}
 className="w-full px-2 py-1 rounded bg-[#262626] hover:bg-[#333] text-[#D4D4D4] text-[10px] font-medium"
 >
 Apply {budgetCandidates.length > 0 ? "candidate #" + String(Math.min(Math.max(budgetChoice, 0), budgetCandidates.length - 1) + 1) : "to global config"}
 </button>
 </div>
 )}
 </div>

      <div className="pt-2.5 border-t border-[#262626] flex items-center justify-between gap-1.5">
        {isCustom && onDeleteNetwork && (
          <button
            onClick={onDeleteNetwork}
            className="p-1.5 rounded text-[#f87171] hover:bg-[rgba(248,113,113,0.1)] transition-colors"
            title="Delete this custom model"
          >
            <Trash2 className="w-3.5 h-3.5" />
          </button>
        )}
        <button
          onClick={onSaveNetwork}
          disabled={isSaving}
          className="btn btn-primary btn-sm flex-1 flex items-center justify-center gap-1.5"
        >
          <Save className="w-3 h-3" />
          {isSaving ? "Saving..." : "Save Model"}
        </button>
      </div>
    </div>
  );
};

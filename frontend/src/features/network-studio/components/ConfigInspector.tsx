"use client";

import React, { useState } from "react";
import { Sliders, Trash2, Save, Copy, Info, Plus, Calculator, Loader2, CheckCircle2, AlertCircle, Target } from "lucide-react";
import { cn, formatParamCount } from "@/lib/utils";
import { NumberField } from "@/components/ui/NumberField";
import { api } from "@/services/api";

interface ConfigInspectorProps {
  selectedNode: any | null;
  onUpdateNodeConfig: (nodeId: string, newConfig: Record<string, any>) => void;
  onDeleteNode: (nodeId: string) => void;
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
    d_ff: number;
    kernel_size: number;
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
  templates: any[];
  registeredNetworks?: any[];
  isSaving?: boolean;
}

export const ConfigInspector: React.FC<ConfigInspectorProps> = ({
  selectedNode,
  onUpdateNodeConfig,
  onDeleteNode,
  globalConfig,
  onUpdateGlobalConfig,
  onSaveNetwork,
  onCloneNetwork,
  onLoadTemplate,
 onApplyBudgetPlan,
  onNewScratch,
  onDeleteNetwork,
  onShowInfo,
  templates,
  registeredNetworks = [],
  isSaving = false,
}) => {
  const [budgetTarget, setBudgetTarget] = useState("48.5M");
  const [budgetPlan, setBudgetPlan] = useState<any | null>(null);
  const [budgetBusy, setBudgetBusy] = useState(false);
  const [budgetError, setBudgetError] = useState<string | null>(null);

  const handlePlanBudget = async () => {
    const raw = budgetTarget.trim();
    if (!raw) {
      setBudgetError("Enter a target parameter count, e.g. 48.5M.");
      return;
    }
    setBudgetBusy(true);
    setBudgetError(null);
    setBudgetPlan(null);
    try {
      const architecture = {
        ...globalConfig,
        architecture_family: globalConfig.architecture_type || "decoder_only",
        conv_kernel_size: globalConfig.kernel_size,
        use_local_conv:
          globalConfig.architecture_type === "hybrid_cnn_transformer" ||
          Number(globalConfig.kernel_size) > 1,
      };
      const plan = await api.recommendBudget(raw, architecture);
      if (!plan || plan.error) {
        throw new Error(plan?.error || "The budget solver returned no plan.");
      }
      setBudgetPlan(plan);
    } catch (e: any) {
      setBudgetError(e?.message || String(e));
    } finally {
      setBudgetBusy(false);
    }
  };

  const applyBudgetPlan = () => {
    if (!budgetPlan?.config || !onApplyBudgetPlan) return;
    onApplyBudgetPlan(budgetPlan);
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

    const handleChange = (key: string, value: any) => {
      onUpdateNodeConfig(id, { ...config, [key]: value });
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
              Layer Label
            </label>
            <input
              type="text"
              value={data.label || ""}
              onChange={(e) => onUpdateNodeConfig(id, { ...config, label: e.target.value })}
              className="input"
            />
          </div>

          <div>
            <label className="text-[10px] text-[#737373] uppercase font-medium block mb-1">
              Layer Type
            </label>
            <div className="flex items-center justify-between p-2 rounded bg-[#1B1B1B] border border-[#262626]">
              <span className="text-[#F2F2F2] font-semibold">{data.layerType}</span>
              {onShowInfo && (
                <button
                  type="button"
                  onClick={() => onShowInfo(data.layerType)}
                  className="text-[#737373] hover:text-[#F2F2F2] transition-colors"
                  title="View layer documentation"
                >
                  <Info className="w-3.5 h-3.5" />
                </button>
              )}
            </div>
          </div>

          {/* Dynamic Layer Config Fields */}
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
                  ) : (
                    isNum ? (
                      <NumberField
                        aria-label={key}
                        value={Number(val)}
                        min={0}
                        max={65536}
                        integer={Number.isInteger(val)}
                        fallback={0}
                        onValueChange={(next) => handleChange(key, next)}
                        className="input"
                      />
                    ) : (
                      <input
                        type="text"
                        value={val ?? ""}
                        onChange={(e) => handleChange(key, e.target.value)}
                        className="input"
                      />
                    )
                  )}
                </div>
              );
            })}
          </div>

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
              onChange={(e) => onUpdateGlobalConfig({ tied_embeddings: e.target.checked })}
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
 onChange={(e) => { setBudgetTarget(e.target.value); setBudgetPlan(null); setBudgetError(null); }}
 onKeyDown={(e) => { if (e.key === "Enter") void handlePlanBudget(); }}
 placeholder="e.g. 48.5M or 150000000"
 className="input flex-1 min-w-0"
 />
 <button
 type="button"
 onClick={() => void handlePlanBudget()}
 disabled={budgetBusy}
 className="px-2 py-1 rounded bg-[#38bdf8] text-[#0a0a0a] text-[10px] font-semibold disabled:opacity-50 inline-flex items-center gap-1 whitespace-nowrap"
 >
 {budgetBusy ? <Loader2 size={11} className="animate-spin" /> : <Target size={11} />}
 Find best
 </button>
 </div>
 <p className="text-[9px] text-[#737373] mt-1 leading-snug">
 Matches your target while keeping this architecture fixed. MQA always stays at 1 KV head.
 </p>
 {budgetError && (
 <div className="mt-1.5 flex items-start gap-1 text-[10px] text-[#f87171]">
 <AlertCircle size={11} className="mt-0.5 shrink-0" />
 <span>{budgetError}</span>
 </div>
 )}
 {budgetPlan && (
 <div className="mt-2 rounded border border-[#2a2a2a] bg-[#0d0d0d] p-2 space-y-1.5">
 <div className="flex items-center gap-1.5 text-[10px] text-[#4ade80]">
 <CheckCircle2 size={11} />
 <span>Closest plan found</span>
 </div>
 <div className="grid grid-cols-2 gap-x-2 gap-y-1 text-[10px]">
 <span className="text-[#737373]">Shape</span>
 <span className="text-[#D4D4D4] text-right">
 {budgetPlan.config?.d_model}d × {budgetPlan.config?.n_layers} layers
 </span>
 <span className="text-[#737373]">Attention</span>
 <span className="text-[#D4D4D4] text-right">
 {budgetPlan.config?.n_q}Q / {budgetPlan.config?.n_kv}KV
 {budgetPlan.attention_mode ? ` (${String(budgetPlan.attention_mode).toUpperCase()})` : ""}
 </span>
 <span className="text-[#737373]">FFN dim</span>
 <span className="text-[#D4D4D4] text-right">{budgetPlan.config?.d_ff}</span>
 <span className="text-[#737373]">Actual</span>
 <span className="text-[#D4D4D4] text-right">
 {formatParamCount(Number(budgetPlan.recommended_parameters || 0))}
 </span>
 </div>
 <div className="flex items-center justify-between gap-2 text-[10px]">
 <span className="text-[#737373]">
 Target {formatParamCount(Number(budgetPlan.target_parameters || 0))}
 </span>
 <span className="text-[#38bdf8] font-medium">
 {(Number(budgetPlan.relative_error || 0) * 100).toFixed(3)}% off
 </span>
 </div>
 <button
 type="button"
 onClick={applyBudgetPlan}
 className="w-full px-2 py-1 rounded bg-[#262626] hover:bg-[#333] text-[#D4D4D4] text-[10px] font-medium"
 >
 Apply to global config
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

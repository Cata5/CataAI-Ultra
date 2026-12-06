"use client";

import React, { memo } from "react";
import { Handle, Position } from "@xyflow/react";
import { cn } from "@/lib/utils";
import {
  Layers,
  Sparkles,
  Cpu,
  Binary,
  CheckCircle2,
  AlertCircle,
  Circle,
  Info,
} from "lucide-react";

export type ArchitectureNodeLevel = "layer" | "module" | "architecture";

export interface ArchitectureNodeData {
  label: string;
  category: string;
  categoryName?: string;
  componentId?: string;
  componentLevel?: ArchitectureNodeLevel;
  componentDescription?: string;
  componentInput?: string;
  componentOutput?: string;
  componentParameterFormula?: string;
  layerType: string;
  config: Record<string, any>;
  params?: number;
  inputShape?: string;
  outputShape?: string;
  isValid?: boolean;
  previewErrors?: string[];
  /** Ordered primitives this block runs before its own component. */
  stages?: { id: string; config: Record<string, any> }[];
  onShowInfo?: (layerType: string) => void;
}

const LEVEL_LABELS: Record<ArchitectureNodeLevel, string> = {
  layer: "Layer",
  module: "Module",
  architecture: "Architecture Block",
};

const LEVEL_COLORS: Record<ArchitectureNodeLevel, string> = {
  layer: "text-[#a3a3a3]",
  module: "text-[#67e8f9]",
  architecture: "text-[#fbbf24]",
};

export const ArchitectureNode: React.FC<any> = memo(({ data, selected }: any) => {
  const nodeData = (data || {}) as ArchitectureNodeData;

  return (
    <div
      className={cn(
        "rounded p-2.5 min-w-[190px] border transition-colors text-xs font-mono select-none",
        selected
          ? "bg-[#262626] border-[#A3A3A3] shadow-md"
          : "bg-[#202020] border-[#333333] hover:border-[#404040]"
      )}
      title={nodeData.componentDescription}
    >
      {/* Target input port */}
      <Handle
        type="target"
        position={Position.Top}
        className="!bg-[#737373] !border-[#171717] !w-2 !h-2"
      />

      {/* Node Header */}
      <div className="flex items-center justify-between pb-1.5 mb-1.5 border-b border-[#262626]">
        <div className="flex items-center gap-1.5 min-w-0">
          <span className="p-0.5 rounded bg-[#1B1B1B] text-[#A3A3A3] shrink-0">
            {nodeData.category === "attention" ? (
              <Sparkles className="w-3 h-3" />
            ) : nodeData.category === "embedding" ? (
              <Binary className="w-3 h-3" />
            ) : nodeData.category === "feedforward" ? (
              <Cpu className="w-3 h-3" />
            ) : (
              <Layers className="w-3 h-3" />
            )}
          </span>
          <span className="font-medium text-[#F2F2F2] tracking-tight truncate">
            {nodeData.label}
          </span>
        </div>

        <div className="flex items-center gap-1 shrink-0 ml-1">
          {nodeData.onShowInfo && (
            <button
              type="button"
              onClick={(e) => {
                e.stopPropagation();
                nodeData.onShowInfo?.(nodeData.layerType);
              }}
              className="p-0.5 rounded text-[#737373] hover:text-[#F2F2F2] hover:bg-[#262626] transition-colors"
              title="Documentation"
            >
              <Info className="w-3 h-3" />
            </button>
          )}
          {nodeData.isValid === undefined ? (
            <Circle
              className="w-3 h-3 text-[#525252]"
              aria-label="Not validated"
            />
          ) : nodeData.isValid ? (
            <CheckCircle2 className="w-3 h-3 text-[#4ade80]" />
          ) : (
            <AlertCircle className="w-3 h-3 text-[#f87171]" />
          )}
        </div>
      </div>

      {/* Layer metadata */}
      <div className="space-y-0.5 text-[10px] text-[#737373]">
        <div className="flex justify-between items-center">
          <span>TYPE:</span>
          <span className="text-[#A3A3A3] font-medium">{nodeData.layerType}</span>
        </div>

        {nodeData.componentLevel && (
          <div className="flex justify-between items-center">
            <span>LEVEL:</span>
            <span className={cn("font-medium", LEVEL_COLORS[nodeData.componentLevel])}>
              {LEVEL_LABELS[nodeData.componentLevel]}
            </span>
          </div>
        )}

        {nodeData.inputShape && (
          <div className="flex justify-between items-center">
            <span>SHAPE:</span>
            <span className="text-[#F2F2F2] font-mono-num">{nodeData.inputShape}</span>
          </div>
        )}

        {nodeData.params !== undefined && (
          <div className="flex justify-between items-center">
            <span>PARAMS:</span>
            <span className="text-[#A3A3A3] font-mono-num">
              {nodeData.params.toLocaleString()}
            </span>
          </div>
        )}
      </div>

      {/* Composed stages run inside this block, so the canvas shows them. */}
      {Array.isArray(nodeData.stages) && nodeData.stages.length > 0 && (
        <div className="mt-1.5 pt-1.5 border-t border-[#262626] space-y-0.5">
          <div className="flex items-center justify-between text-[9px] text-[#666666]">
            <span>STAGES:</span>
            <span className="font-mono-num text-[#67e8f9]">{nodeData.stages.length}</span>
          </div>
          <div className="flex flex-wrap gap-1">
            {nodeData.stages.map((stage, index) => (
              <span
                key={stage.id + ":" + String(index)}
                className="rounded border border-[#164e63] bg-[#082f49]/60 px-1 py-px text-[8px] text-[#67e8f9]"
                title={"Stage " + String(index + 1) + ": " + stage.id}
              >
                {String(index + 1)}. {stage.id}
              </span>
            ))}
          </div>
        </div>
      )}

      {/* Source output port */}
      <Handle
        type="source"
        position={Position.Bottom}
        className="!bg-[#737373] !border-[#171717] !w-2 !h-2"
      />
    </div>
  );
});

ArchitectureNode.displayName = "ArchitectureNode";

"use client";

import React from "react";
import { cn } from "@/lib/utils";
import type { StudioMode } from "../mode";

interface ModeSwitchProps {
  mode: StudioMode;
  onChange: (mode: StudioMode) => void;
  className?: string;
}

const OPTIONS: { value: StudioMode; label: string; hint: string }[] = [
  {
    value: "easy",
    label: "Easy",
    hint: "Easy: only the blocks that train as a backbone",
  },
  {
    value: "advanced",
    label: "Advanced",
    hint: "Advanced: every layer, stage module and preview component in the registry",
  },
];

/**
 * Two positions, one control, and nothing outside the Block Library depends on
 * them: Easy is the resting list of trainable blocks, Advanced opens the whole
 * registry. Advanced is painted differently so the current list is obvious.
 */
export const ModeSwitch: React.FC<ModeSwitchProps> = ({ mode, onChange, className }) => (
  <div
    role="group"
    aria-label="Block Library mode"
    className={cn(
      "inline-flex items-center gap-0.5 rounded bg-[#202020]/95 border border-[#333333] p-0.5 shadow-sm",
      className,
    )}
  >
    {OPTIONS.map((option) => {
      const active = mode === option.value;
      return (
        <button
          key={option.value}
          type="button"
          aria-pressed={active}
          title={option.hint}
          onClick={() => onChange(option.value)}
          className={cn(
            "px-2 py-1 rounded text-[10px] font-mono uppercase tracking-wide transition-colors",
            active
              ? option.value === "advanced"
                ? "bg-[#38bdf8] text-[#0a0a0a] font-semibold"
                : "bg-[#333333] text-[#F2F2F2] font-semibold"
              : "text-[#737373] hover:text-[#D4D4D4]",
          )}
        >
          {option.label}
        </button>
      );
    })}
  </div>
);

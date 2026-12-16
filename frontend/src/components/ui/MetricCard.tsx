import React from "react";
import { ArrowDownRight, ArrowUpRight, Minus } from "lucide-react";
import { cn } from "@/lib/utils";

type Accent = "cyan" | "violet" | "emerald" | "amber" | "rose" | "gray";

interface MetricCardProps {
  title: string;
  value: string | number;
  unit?: string;
  subtitle?: string;
  icon?: React.ReactNode;
  trend?: "up" | "down" | "neutral";
  trendValue?: string;
  glowColor?: Accent;
  loading?: boolean;
  hint?: string;
  className?: string;
}

const TREND_STYLE: Record<NonNullable<MetricCardProps["trend"]>, string> = {
  up: "text-[#4ade80] bg-[rgba(74,222,128,0.08)] border-[rgba(74,222,128,0.2)]",
  down: "text-[#f87171] bg-[rgba(248,113,113,0.08)] border-[rgba(248,113,113,0.2)]",
  neutral: "text-[#737373] bg-[#262626] border-[#333333]",
};

export const MetricCard: React.FC<MetricCardProps> = ({
  title,
  value,
  unit,
  subtitle,
  icon,
  trend = "neutral",
  trendValue,
  loading = false,
  hint,
  className,
}) => {
  const TrendIcon =
    trend === "up" ? ArrowUpRight : trend === "down" ? ArrowDownRight : Minus;

  return (
    <div
      className={cn(
        "panel group p-4 flex flex-col justify-between transition-colors hover:border-[var(--border-strong)]",
        className
      )}
    >
      <div className="flex items-center justify-between gap-2">
        <span
          className="text-[12.5px] font-medium text-[var(--text-secondary)] truncate"
          title={hint || title}
        >
          {title}
        </span>
        {icon && (
          <span
            className="shrink-0 text-[var(--text-muted)] transition-colors group-hover:text-[var(--text-secondary)]"
            aria-hidden="true"
          >
            {icon}
          </span>
        )}
      </div>

      <div className="mt-2 min-h-[30px] flex items-baseline gap-1.5">
        {loading ? (
          <span className="skeleton block h-6 w-24" aria-label="Loading value" />
        ) : (
          <>
            <span className="font-mono-num text-[24px] leading-none font-semibold tracking-tight text-[var(--text-primary)] truncate">
              {value}
            </span>
            {unit && (
              <span className="font-mono text-[11.5px] text-[var(--text-muted)] shrink-0">
                {unit}
              </span>
            )}
          </>
        )}
      </div>

      {(subtitle || trendValue) && (
        <div className="mt-3 pt-2 border-t border-[var(--border-subtle)] flex items-center justify-between gap-2 min-h-[20px]">
          {subtitle && (
            <span className="truncate text-[12px] text-[var(--text-muted)]" title={subtitle}>
              {subtitle}
            </span>
          )}
          {trendValue && (
            <span
              className={cn(
                "inline-flex shrink-0 items-center gap-0.5 rounded-full border px-2 py-0.5 font-mono text-[10.5px] font-medium",
                TREND_STYLE[trend]
              )}
            >
              <TrendIcon className="w-3 h-3" aria-hidden="true" />
              {trendValue}
            </span>
          )}
        </div>
      )}
    </div>
  );
};

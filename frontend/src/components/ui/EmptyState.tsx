import React from "react";
import { cn } from "@/lib/utils";
import { Inbox } from "lucide-react";

interface EmptyStateProps {
  icon?: React.ReactNode;
  title: string;
  description?: string;
  action?: React.ReactNode;
  className?: string;
  /** Compact variant for use inside panels/tables. */
  compact?: boolean;
}

export const EmptyState: React.FC<EmptyStateProps> = ({
  icon = <Inbox className="w-5 h-5 text-[#737373]" />,
  title,
  description,
  action,
  className,
  compact = false,
}) => {
  return (
    <div
      className={cn(
        "panel flex flex-col items-center justify-center text-center",
        compact ? "p-7 gap-2.5" : "p-12 gap-3.5",
        className
      )}
    >
      <div
        className="flex items-center justify-center rounded-full border border-[var(--border-default)] bg-[var(--bg-secondary)] text-[var(--text-secondary)]"
        style={{ width: compact ? 40 : 48, height: compact ? 40 : 48 }}
        aria-hidden="true"
      >
        {icon}
      </div>
      <h4 className="text-[15px] font-semibold text-[var(--text-primary)] tracking-tight">
        {title}
      </h4>
      {description && (
        <p className="max-w-md text-[13.5px] leading-relaxed text-[var(--text-secondary)]">{description}</p>
      )}
      {action && <div className="pt-2">{action}</div>}
    </div>
  );
};

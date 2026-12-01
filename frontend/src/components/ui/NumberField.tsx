"use client";

import React, { useEffect, useRef, useState } from "react";
import { cn } from "@/lib/utils";

interface NumberFieldProps
  extends Omit<React.InputHTMLAttributes<HTMLInputElement>, "value" | "onChange" | "type"> {
  /** Committed numeric value. */
  value: number;
  /** Called only when the user commits a valid number (blur or Enter). */
  onValueChange: (value: number) => void;
  /** Inclusive bounds applied on commit, never while typing. */
  min?: number;
  max?: number;
  /** Reject fractional values (steps, layers, sizes). */
  integer?: boolean;
  /** Value used when the field is cleared or cannot be parsed. */
  fallback?: number;
}

/**
 * Numeric input that lets the user type freely.
 *
 * The previous inputs clamped on every keystroke, so typing "1024" became
 * "16" after the first character. This component keeps a draft string while
 * focused and only clamps/normalises when the edit is committed.
 */
export const NumberField = React.forwardRef<HTMLInputElement, NumberFieldProps>(
  (
    {
      value,
      onValueChange,
      min,
      max,
      integer = true,
      fallback,
      className,
      onBlur,
      onFocus,
      onKeyDown,
      disabled,
      ...rest
    },
    ref
  ) => {
    const [draft, setDraft] = useState(() => format(value, integer));
    const editing = useRef(false);

    useEffect(() => {
      if (!editing.current) setDraft(format(value, integer));
    }, [value, integer]);

    const commit = () => {
      const parsed = Number(draft.replace(",", "."));
      let next = draft.trim() === "" || !Number.isFinite(parsed) ? fallback ?? value : parsed;
      if (integer) next = Math.round(next);
      if (min !== undefined) next = Math.max(min, next);
      if (max !== undefined) next = Math.min(max, next);
      setDraft(format(next, integer));
      if (next !== value) onValueChange(next);
    };

    const nudge = (delta: number) => {
      const parsed = Number(draft.replace(",", "."));
      const base = Number.isFinite(parsed) ? parsed : value;
      const next = (integer ? Math.round(base) : base) + delta;
      const clamped = Math.min(max ?? Number.POSITIVE_INFINITY, Math.max(min ?? Number.NEGATIVE_INFINITY, next));
      setDraft(format(clamped, integer));
      onValueChange(clamped);
    };

    return (
      <input
        ref={ref}
        type="text"
        inputMode={integer ? "numeric" : "decimal"}
        autoComplete="off"
        value={draft}
        disabled={disabled}
        className={cn("input", className)}
        onFocus={(event) => {
          editing.current = true;
          event.currentTarget.select();
          onFocus?.(event);
        }}
        onChange={(event) => setDraft(event.target.value)}
        onBlur={(event) => {
          editing.current = false;
          commit();
          onBlur?.(event);
        }}
        onKeyDown={(event) => {
          if (event.key === "Enter") {
            event.preventDefault();
            commit();
            event.currentTarget.blur();
          } else if (event.key === "Escape") {
            setDraft(format(value, integer));
            event.currentTarget.blur();
          } else if (event.key === "ArrowUp" || event.key === "ArrowDown") {
            event.preventDefault();
            const step = Number(event.currentTarget.step) || 1;
            nudge((event.key === "ArrowUp" ? 1 : -1) * step);
          }
          onKeyDown?.(event);
        }}
        {...rest}
      />
    );
  }
);

function format(value: number, integer: boolean): string {
  if (!Number.isFinite(value)) return "";
  return integer ? String(Math.round(value)) : String(value);
}

NumberField.displayName = "NumberField";
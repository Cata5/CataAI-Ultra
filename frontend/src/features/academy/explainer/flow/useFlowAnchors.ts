"use client";

import { useCallback, useEffect, useState, type RefObject } from "react";

export interface FlowAnchor {
  x: number;
  y: number;
  width: number;
  height: number;
  visible: boolean;
}

export type AnchorMap = Record<string, FlowAnchor>;

/**
 * Measures the [data-flow] elements inside a container so the ribbon layer can
 * be drawn from their real edges. The reference does the same with a
 * ResizeObserver; keeping it here means the flow follows the layout.
 */
export function useFlowAnchors(containerRef: RefObject<HTMLElement | null>, deps: unknown[] = []): AnchorMap {
  const [anchors, setAnchors] = useState<AnchorMap>({});

  const measure = useCallback(() => {
    const container = containerRef.current;
    if (!container) return;
    const bounds = container.getBoundingClientRect();
    const next: AnchorMap = {};
    container.querySelectorAll<HTMLElement>("[data-flow]").forEach((element) => {
      const name = element.dataset.flow;
      if (!name) return;
      const rect = element.getBoundingClientRect();
      if (rect.width === 0 && rect.height === 0) return;
      next[name] = {
        x: rect.left - bounds.left,
        y: rect.top - bounds.top,
        width: rect.width,
        height: rect.height,
        visible: rect.width > 0,
      };
    });
    setAnchors((current) => {
      const keys = Object.keys(next);
      const same = keys.length === Object.keys(current).length &&
        keys.every((key) => current[key] && Math.abs(current[key].x - next[key].x) < 0.5 &&
          Math.abs(current[key].y - next[key].y) < 0.5 &&
          Math.abs(current[key].width - next[key].width) < 0.5 &&
          Math.abs(current[key].height - next[key].height) < 0.5);
      return same ? current : next;
    });
  }, [containerRef]);

  useEffect(() => {
    measure();
    const container = containerRef.current;
    if (!container || typeof ResizeObserver === "undefined") {
      window.addEventListener("resize", measure);
      return () => window.removeEventListener("resize", measure);
    }
    const observer = new ResizeObserver(() => measure());
    observer.observe(container);
    container.querySelectorAll("[data-flow]").forEach((element) => observer.observe(element));
    window.addEventListener("resize", measure);
    return () => {
      observer.disconnect();
      window.removeEventListener("resize", measure);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [measure, ...deps]);

  return anchors;
}

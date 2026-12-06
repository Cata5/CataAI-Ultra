"use client";

/**
 * The SVG ribbon layer. Port of Transformer Explainer's Sankey.svelte (MIT),
 * reduced to what the Academy flow needs: measure anchors with
getBoundingClientRect,
 * emit one path per token row, and re-measure on resize and layout changes.
 *
 * Ribbons are ordered so the animation can walk them in forward-pass order.
 */

import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { GRADIENTS } from "./gradient";
import { resolveConnectorsLocal, type Anchored, type ResolvedConnector, type ConnectorSpec } from "./paths";
import styles from "./flow.module.css";

interface FlowConnectorsProps {
  specs: ConnectorSpec[];
  /** Container that holds the anchors; selectors are scoped to it. */
  containerRef: React.RefObject<HTMLElement | null>;
  /** Changes whenever the layout topology changes (layer, tokens, expansion). */
  rebuildKey: string;
  /** Element ids to highlight (hover / focus). */
  activeGroup?: string | null;
  /** Reports the latest resolved connectors so the animation can consume them. */
  onResolved?: (connectors: ResolvedConnector[]) => void;
}

export function FlowConnectors({ specs, containerRef, rebuildKey, activeGroup, onResolved }: FlowConnectorsProps) {
  const [connectors, setConnectors] = useState<ResolvedConnector[]>([]);
  const frame = useRef<number | null>(null);
  const onResolvedRef = useRef(onResolved);
  onResolvedRef.current = onResolved;

  const measure = useCallback(() => {
    const container = containerRef.current;
    if (!container) return;
    const lookup = (selector: string): Anchored[] =>
      Array.from(container.querySelectorAll<HTMLElement>(selector));
    // Shift viewport coords into the SVG's own space; otherwise ribbons render
    // offset by the container's page position.
    const origin = container.getBoundingClientRect();
    const next = resolveConnectorsLocal(specs, lookup, { left: origin.left, top: origin.top });
    setConnectors(next);
    onResolvedRef.current?.(next);
  }, [containerRef, specs]);

  useLayoutEffect(() => {
    measure();
  }, [measure, rebuildKey]);

  useEffect(() => {
    const container = containerRef.current;
    if (!container || typeof ResizeObserver === "undefined") return;
    const schedule = () => {
      if (frame.current !== null) cancelAnimationFrame(frame.current);
      frame.current = requestAnimationFrame(() => {
        frame.current = null;
        measure();
      });
    };
    const observer = new ResizeObserver(schedule);
    observer.observe(container);
    container.querySelectorAll("[data-flow-anchor]").forEach((node) => observer.observe(node));
    window.addEventListener("resize", schedule);
    return () => {
      observer.disconnect();
      window.removeEventListener("resize", schedule);
      if (frame.current !== null) cancelAnimationFrame(frame.current);
    };
  }, [containerRef, measure]);

  return (
    <svg className={styles.connectors} aria-hidden="true">
      <defs>
        {Object.entries(GRADIENTS).map(([id, stops]) => (
          <linearGradient key={id} id={`flow-${id}`} data-gradient={id} x1="0%" y1="0%" x2="100%" y2="0%">
            {stops.map((stop, index) => (
              <stop
                key={index}
                offset={`${stop.offset}%`}
                stopColor={stop.color}
                stopOpacity={stop.opacity}
              />
            ))}
          </linearGradient>
        ))}
      </defs>
      <g>
        {connectors.map((connector) => {
          const dimmed = activeGroup && connector.group !== activeGroup;
          return (
            <path
              key={connector.id}
              d={connector.d}
              className={styles.ribbon}
              data-connector={connector.id}
              data-group={connector.group}
              fill={`url(#flow-${connector.gradient})`}
              opacity={dimmed ? (connector.opacity ?? 0.4) * 0.25 : connector.opacity ?? 0.4}
            />
          );
        })}
      </g>
    </svg>
  );
}

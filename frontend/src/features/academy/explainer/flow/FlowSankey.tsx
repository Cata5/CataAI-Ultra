"use client";

import { useEffect, useRef } from "react";
import gsap from "gsap";
import type { Stage } from "../stages";
import type { AnchorMap, FlowAnchor } from "./useFlowAnchors";
import styles from "../explainer.module.css";

export interface Ribbon {
  id: string;
  from: string;
  to: string;
  colorFrom: string;
  colorTo: string;
  /** Fraction of the source edge the ribbon takes up, 0..1. */
  share: number;
  /** Where the ribbon attaches on the source edge, 0..1. */
  offset?: number;
  dashed?: boolean;
  stages: string[];
}

export const RIBBONS: Ribbon[] = [
  { id: "tokens-embedding", from: "tokens", to: "embedding", colorFrom: "#7dd3fc", colorTo: "#7dd3fc", share: 0.7, stages: ["tokens", "embedding"] },
  { id: "embedding-attention-guided", from: "embedding", to: "attention", colorFrom: "#8a8a8a", colorTo: "#a78bfa", share: 0.55, stages: ["embedding", "scores", "mask", "softmax", "heads"] },
  { id: "embedding-norm", from: "embedding", to: "norm", colorFrom: "#8a8a8a", colorTo: "#4cc38a", share: 0.6, stages: ["norm"] },
  { id: "norm-qkv", from: "norm", to: "qkv", colorFrom: "#4cc38a", colorTo: "#5aa9f7", share: 0.55, stages: ["qkv"] },
  { id: "embedding-qkv", from: "embedding", to: "qkv", colorFrom: "#8a8a8a", colorTo: "#5aa9f7", share: 0.32, offset: 0.82, stages: ["qkv"] },
  { id: "qkv-attention", from: "qkv", to: "attention", colorFrom: "#5aa9f7", colorTo: "#a78bfa", share: 0.5, offset: 0.2, stages: ["scores", "mask", "softmax", "heads"] },
  { id: "qkv-attention-k", from: "qkv", to: "attention", colorFrom: "#f06a6a", colorTo: "#a78bfa", share: 0.22, offset: 0.55, stages: ["scores", "mask", "softmax"] },
  { id: "qkv-attention-v", from: "qkv", to: "attention", colorFrom: "#4cc38a", colorTo: "#a78bfa", share: 0.18, offset: 0.82, stages: ["heads"] },
  { id: "attention-mlp", from: "attention", to: "mlp", colorFrom: "#a78bfa", colorTo: "#f0b45f", share: 0.6, stages: ["residual", "mlp"] },
  { id: "mlp-output", from: "mlp", to: "output", colorFrom: "#f0b45f", colorTo: "#e5e5e5", share: 0.6, stages: ["mlp", "block", "logits"] },
  { id: "attention-residual", from: "attention", to: "output", colorFrom: "#a78bfa", colorTo: "#8a8a8a", share: 0.36, offset: 0.86, dashed: true, stages: ["residual", "block"] },
  { id: "embedding-residual", from: "embedding", to: "output", colorFrom: "#8a8a8a", colorTo: "#8a8a8a", share: 0.3, offset: 0.9, dashed: true, stages: ["residual", "block"] },
];

function edgePoints(from: FlowAnchor, to: FlowAnchor, offset = 0.5, share = 1) {
  const x0 = from.x + from.width;
  const x1 = to.x;
  const y0 = from.y + from.height * offset;
  const y1 = to.y + to.height * offset;
  const thickness0 = Math.min(26, Math.max(6, from.height * 0.22 * share));
  const thickness1 = Math.min(22, Math.max(4, to.height * 0.2 * share));
  return { x0, x1, y0, y1, thickness0, thickness1 };
}

export function ribbonPath(from: FlowAnchor, to: FlowAnchor, offset: number, share: number): string {
  const { x0, x1, y0, y1, thickness0, thickness1 } = edgePoints(from, to, offset, share);
  const curve = Math.max(14, (x1 - x0) * 0.62);
  const cx0 = x0 + curve;
  const cx1 = x1 - curve;
  return [
    "M", x0, y0 - thickness0 / 2,
    "C", cx0, y0 - thickness0 / 2, cx1, y1 - thickness1 / 2, x1, y1 - thickness1 / 2,
    "L", x1, y1 + thickness1 / 2,
    "C", cx1, y1 + thickness1 / 2, cx0, y0 + thickness0 / 2, x0, y0 + thickness0 / 2,
    "Z",
  ].join(" ");
}

export function residualPath(from: FlowAnchor, to: FlowAnchor): string {
  const x0 = from.x + from.width * 0.5;
  const y0 = from.y + from.height + 6;
  const x1 = to.x + to.width * 0.5;
  const y1 = to.y + to.height + 6;
  const dip = Math.max(y0, y1) + 26;
  return "M " + x0 + " " + y0 + " C " + x0 + " " + dip + ", " + x1 + " " + dip + ", " + x1 + " " + y1;
}

interface FlowSankeyProps {
  anchors: AnchorMap;
  stage: Stage;
  reducedMotion: boolean;
  layerIndex: number;
  width: number;
  height: number;
}

/**
 * The ribbon layer. Two SVG layers keep the ribbons behind the attention column
 * while the residuals stay on top, mirroring the reference's z-index trick; the
 * gradient stops are the animated element of the flow.
 */
export function FlowSankey({ anchors, stage, reducedMotion, layerIndex, width, height }: FlowSankeyProps) {
  const svgRef = useRef<SVGSVGElement | null>(null);
  const stopRefs = useRef<Record<string, SVGStopElement[]>>({});

  useEffect(() => {
    const svg = svgRef.current;
    if (!svg) return;
    const active = RIBBONS.filter((ribbon) => ribbon.stages.includes(stage.id) && anchors[ribbon.from] && anchors[ribbon.to]);
    svg.querySelectorAll<SVGPathElement>("[data-ribbon]").forEach((path) => {
      const id = path.dataset.ribbon || "";
      const isActive = active.some((ribbon) => ribbon.id === id);
      path.style.opacity = isActive ? "0.62" : "0.1";
    });
    if (reducedMotion) return;
    const timeline = gsap.timeline();
    active.forEach((ribbon, index) => {
      const path = svg.querySelector<SVGPathElement>('[data-ribbon="' + ribbon.id + '"]');
      const stops = stopRefs.current[ribbon.id] || [];
      if (path) {
        timeline.fromTo(
          path,
          { opacity: 0.15 },
          { opacity: 0.66, duration: 0.9, ease: "power2.out" },
          index * 0.06,
        );
      }
      if (stops.length === 2) {
        timeline.fromTo(
          stops,
          { attr: { offset: (i: number) => (i === 0 ? 0.0 : 0.4) } },
          { attr: { offset: (i: number) => (i === 0 ? 0.6 : 1.0) }, duration: 1.1, ease: "power1.inOut" },
          index * 0.06,
        );
      }
      if (ribbon.dashed && path) {
        timeline.fromTo(path, { strokeDashoffset: 28 }, { strokeDashoffset: 0, duration: 1.2, ease: "power1.out" }, 0);
      }
    });
    return () => {
      timeline.kill();
    };
  }, [stage.id, anchors, reducedMotion, layerIndex]);

  return (
    <svg ref={svgRef} className={styles.flowSvg} width={width} height={height} aria-hidden="true" focusable="false">
      <defs>
        {RIBBONS.map((ribbon) => (
          <linearGradient key={ribbon.id} id={"nf-flow-" + ribbon.id} x1="0" y1="0" x2="1" y2="0">
            <stop
              offset="0"
              stopColor={ribbon.colorFrom}
              stopOpacity="0.05"
              ref={(node) => {
                if (!node) return;
                const list = (stopRefs.current[ribbon.id] = stopRefs.current[ribbon.id] || []);
                list[0] = node;
              }}
            />
            <stop
              offset="1"
              stopColor={ribbon.colorTo}
              stopOpacity="0.9"
              ref={(node) => {
                if (!node) return;
                const list = (stopRefs.current[ribbon.id] = stopRefs.current[ribbon.id] || []);
                list[1] = node;
              }}
            />
          </linearGradient>
        ))}
      </defs>
      {RIBBONS.map((ribbon) => {
        const from = anchors[ribbon.from];
        const to = anchors[ribbon.to];
        if (!from || !to) return null;
        if (ribbon.dashed) {
          return (
            <path
              key={ribbon.id}
              data-ribbon={ribbon.id}
              d={residualPath(from, to)}
              fill="none"
              stroke={ribbon.colorFrom}
              strokeWidth={2}
              strokeDasharray="6 6"
              strokeLinecap="round"
              opacity={ribbon.stages.includes(stage.id) ? 0.5 : 0.12}
            />
          );
        }
        return (
          <path
            key={ribbon.id}
            data-ribbon={ribbon.id}
            d={ribbonPath(from, to, ribbon.offset ?? 0.5, ribbon.share)}
            fill={"url(#nf-flow-" + ribbon.id + ")"}
            opacity={ribbon.stages.includes(stage.id) ? 0.58 : 0.1}
          />
        );
      })}
    </svg>
  );
}
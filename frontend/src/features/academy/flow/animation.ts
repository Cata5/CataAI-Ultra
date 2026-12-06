/**
 * The forward-pass "packet" animation, ported from Transformer Explainer
 * (src/utils/animation.ts, MIT).
 *
 * The reference drives one GSAP timeline that walks the pipeline in causal
 * order. For each stage it (1) fades the stage's vector cells in and (2) walks a
 * gradient stop's offset across the connecting ribbon, so a coloured packet
 * appears to travel along the wire. The ribbons use the semantic Q/K/V/out
 * gradients from ./gradient.
 *
 * Differences from the reference, both deliberate:
 * - `prefers-reduced-motion` short-circuits to the final state; the reference
 *   has no such guard.
 * - The timeline is built from the resolved connector list rather than a fixed
 *   set of CSS selectors, so it works for any number of tokens, heads and
 *   layers and does not depend on GPT-2 DOM class names.
 */

import { gsap } from "gsap";
import type { ResolvedConnector } from "./paths";
import type { FlowStage } from "./model";

export interface FlowAnimationOptions {
  /** Which stage each connector belongs to (drives ordering + cell reveals). */
  stageOf: (connector: ResolvedConnector) => FlowStage;
  /** Element(s) whose children should be revealed stage by stage. */
  cellSelector?: string;
  /** Only animate the final token row (continuation), not the whole prompt. */
  nextTokenOnly?: boolean;
  /** Milliseconds per connector; the reference used ~20 ms base. */
  speed?: number;
}

export interface FlowAnimation {
  play: () => Promise<void>;
  complete: () => void;
  kill: () => void;
}

/** True when the OS asks for reduced motion. Safe on the server (returns false). */
export function prefersReducedMotion(): boolean {
  if (typeof window === "undefined" || typeof window.matchMedia !== "function") return false;
  return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}

/** The stop elements for every gradient instance `id`, in document order. */
function gradientStops(root: ParentNode, gradientId: string): SVGStopElement[] {
  return Array.from(root.querySelectorAll<SVGStopElement>(`[data-gradient="${gradientId}"] stop`));
}

/** Build a playable animation for the current connector set. */
export function createFlowAnimation(
  root: HTMLElement,
  connectors: ResolvedConnector[],
  options: FlowAnimationOptions,
): FlowAnimation {
  const reduce = prefersReducedMotion();
  const duration = Math.max(0.008, (options.speed ?? 20) / 1000);

  const revealSelector = options.cellSelector ?? "[data-flow-cell]";
  const cells = Array.from(root.querySelectorAll<HTMLElement>(revealSelector));

  const setFinalState = () => {
    gsap.set(cells, { opacity: 1 });
    gsap.set(root.querySelectorAll("[data-gradient] stop"), { opacity: 1 });
  };

  if (reduce) {
    setFinalState();
    return { play: async () => {}, complete: () => {}, kill: () => {} };
  }

  const tl = gsap.timeline({ paused: true });

  // Reve each cell when its stage is reached, in the order connectors appear.
  let stageCursor = 0;
  const stages = connectors.map((c) => options.stageOf(c));
  const stageStarts = new Map<FlowStage, number>();
  stages.forEach((stage, index) => {
    if (!stageStarts.has(stage)) stageStarts.set(stage, index);
  });

  connectors.forEach((conn) => {
    const connStage = options.stageOf(conn);
    // Fade in the cell for this stage the first time it is reached.
    if (stageCursor === stageStarts.get(connStage)) {
      stageCursor += 1;
      const stageCells = cells.filter((cell) => cell.dataset.flowCell === connStage);
      if (stageCells.length > 0) {
        tl.fromTo(
          stageCells,
          { opacity: 0 },
          { opacity: 1, duration: options.nextTokenOnly ? Math.max(duration, 0.015) : 0.18, stagger: 0.01 },
        );
      }
    }
    // Then run the packet along this ribbon.
    const stops = gradientStops(root, conn.gradient);
    if (stops.length >= 2) {
      tl.to(stops, { attr: { offset: "100%" }, duration: Math.max(duration * 4, 0.05), ease: "power2.inOut" }, "<");
      tl.to(stops, { attr: { offset: "0%" }, duration: Math.max(duration * 4, 0.05), ease: "power2.in" }, ">");
    }
  });

  // Make sure every cell is visible by the end even if its stage was skipped.
  tl.to(cells, { opacity: 1, duration: 0.01 }, ">-0.05");

  let stopped = false;
  return {
    play: async () => {
      if (stopped) return;
      tl.progress(0);
      await new Promise<void>((resolve) => tl.eventCallback("onComplete", () => resolve()).play());
    },
    complete: () => tl.progress(1).pause().eventCallback("onComplete", null),
    kill: () => {
      stopped = true;
      tl.kill();
    },
  };
}

/**
 * Ribbon geometry, ported from Transformer Explainer
 * (src/components/Sankey.svelte, MIT).
 *
 * The reference measures every vector element with getBoundingClientRect() and
 * emits an SVG path from one anchor to another, so connectors track the live
 * layout (including during expand/collapse) instead of assuming fixed positions.
 * These functions are the pure core of that: no DOM, no store, fully testable.
 */

export interface Box {
  left: number;
  top: number;
  right: number;
  bottom: number;
  width: number;
  height: number;
}

export type PathKind = "ribbon" | "elbow" | "route";

export interface ConnectorSpec {
  /** Stable id; also the CSS hook the animation looks up. */
  id: string;
  /** data-flow role -> which gradient to use. */
  gradient: string;
  /** Which anchor classes this connector joins. */
  from: string;
  to: string;
  kind?: PathKind;
  /** Curve strength; defaults to a distance-scaled 80. */
  curve?: number;
  /** 0..1 opacity of the resting ribbon. */
  opacity?: number;
  /** Semantic group, used for hover highlighting and the animation stage list. */
  group: string;
}

/**
 * Shrink the curve when source and target are close, so short hops do not
 * overshoot. Mirrors pathAdjustor in the reference (Sankey.svelte:629).
 */
export function adjustCurve(source: Box, target: Box, curve: number): number {
  const distance = target.left - source.right;
  const maxDistance = 100;
  return distance > maxDistance ? curve : curve * (Math.max(0, distance) / maxDistance);
}

/**
 * The default thick "ribbon" between two columns: enters at the source's
 * right edge, leaves at the target's left edge, filled top-to-bottom.
 * Mirrors defaultPathGenerator (Sankey.svelte:615).
 */
export function ribbonPath(source: Box, target: Box, curve: number): string {
  const c = adjustCurve(source, target, curve);
  return [
    `M ${source.right},${source.top}`,
    `C ${source.right + c},${source.top} ${target.left - c},${target.top} ${target.left},${target.top}`,
    `L ${target.left},${target.bottom}`,
    `C ${target.left - c},${target.bottom} ${source.right + c},${source.bottom} ${source.right},${source.bottom}`,
    "Z",
  ].join(" ");
}

/**
 * A thin stroke that runs from a source's right edge, curves up/down and into
 * a target row. Used for key/query -> attention cells (Sankey.svelte:192-216).
 */
export function rowEntryPath(source: Box, target: Box, curve: number): string {
  const sourceMidY = source.top + source.height / 2;
  const targetMidY = target.top + target.height / 2;
  const c = curve;
  return [
    `M ${source.right},${sourceMidY}`,
    `C ${source.right + c},${sourceMidY} ${target.left - c},${targetMidY} ${target.left},${targetMidY}`,
    `L ${target.right},${targetMidY}`,
  ].join(" ");
}

/**
 * A thin stroke from a source's right edge down into the top of a column.
 * Used for key -> attention-matrix cell (Sankey.svelte:175-189).
 */
export function columnEntryPath(source: Box, target: Box, curve: number): string {
  const sourceMidY = source.top + source.height / 2;
  const targetMidX = target.left + target.width / 2;
  const c = curve;
  return [
    `M ${source.right},${sourceMidY}`,
    `L ${targetMidX - c},${sourceMidY}`,
    `A ${c},${c} 0 0 1 ${targetMidX},${sourceMidY + c}`,
    `L ${targetMidX},${target.bottom}`,
  ].join(" ");
}

export function connectorPath(spec: ConnectorSpec, source: Box, target: Box): string {
  const curve = spec.curve ?? 80;
  switch (spec.kind) {
    case "elbow":
      return rowEntryPath(source, target, curve);
    case "route":
      return columnEntryPath(source, target, curve);
    default:
      return ribbonPath(source, target, curve);
  }
}

/** A resolved connector plus the path string the renderer draws. */
export interface ResolvedConnector extends ConnectorSpec {
  d: string;
  /** True when the source is the last (newly decoded) token row. */
  last?: boolean;
}

/** Structurally compatible with the `d3.selectAll(...).nodes()` result we need. */
export interface Anchored {
  getBoundingClientRect(): Box;
  classList?: { contains(token: string): boolean };
}

/**
 * Resolve every connector in `specs` against the live anchor elements.
 * `lookup(selector)` returns the elements matching a selector; both sides pair
 * element index to element index (one ribbon per token row).
 */
export function resolveConnectors(
  specs: ConnectorSpec[],
  lookup: (selector: string) => Anchored[],
): ResolvedConnector[] {
  const resolved: ResolvedConnector[] = [];
  for (const spec of specs) {
    const sources = lookup(spec.from);
    const targets = lookup(spec.to);
    for (let index = 0; index < sources.length; index += 1) {
      const target = targets[index];
      if (!target) break;
      resolved.push({
        ...spec,
        id: sources.length > 1 ? `${spec.id}-${index}` : spec.id,
        d: connectorPath(spec, sources[index].getBoundingClientRect(), target.getBoundingClientRect()),
        last: sources[index].classList?.contains("last") ?? false,
      });
    }
  }
  return resolved;
}

/** Shift a viewport-space box into container-relative SVG space. */
export function toLocal(box: Box, origin: { left: number; top: number }): Box {
  return {
    left: box.left - origin.left,
    top: box.top - origin.top,
    right: box.right - origin.left,
    bottom: box.bottom - origin.top,
    width: box.width,
    height: box.height,
  };
}

/**
 * Resolve connectors into the SVG's local coordinate space. `getBoundingClientRect`
 * returns viewport coordinates; the absolutely-positioned SVG's user space starts
 * at its own top-left, so every box is shifted by the container origin.
 */
export function resolveConnectorsLocal(
  specs: ConnectorSpec[],
  lookup: (selector: string) => Anchored[],
  origin: { left: number; top: number },
): ResolvedConnector[] {
  const resolved: ResolvedConnector[] = [];
  for (const spec of specs) {
    const sources = lookup(spec.from);
    const targets = lookup(spec.to);
    for (let index = 0; index < sources.length; index += 1) {
      const target = targets[index];
      if (!target) break;
      const source = toLocal(sources[index].getBoundingClientRect(), origin);
      const box = toLocal(target.getBoundingClientRect(), origin);
      resolved.push({
        ...spec,
        id: sources.length > 1 ? `${spec.id}-${index}` : spec.id,
        d: connectorPath(spec, source, box),
        last: sources[index].classList?.contains("last") ?? false,
      });
    }
  }
  return resolved;
}

/**
 * Composed blocks on the canvas.
 *
 * A block node can carry an ordered list of layer primitives (`stages`) that
 * the backend runs inside that block, before the block component itself. The
 * canvas posts stages as child entries (parentId/parentOrder) because that is
 * what the registry reads; keeping them on the block node is what makes the
 * drawing and the trained model describe the same thing.
 */

export interface BlockStage {
  id: string;
  config: Record<string, any>;
}

export interface CanvasNodeLike {
  id: string;
  position?: { x: number; y: number };
  data: Record<string, any>;
}

export function stagesOf(node: { data?: Record<string, any> } | null | undefined): BlockStage[] {
  const stages = node?.data?.stages;
  if (!Array.isArray(stages)) return [];
  return stages
    .filter((stage: any) => stage && typeof stage.id === "string" && stage.id)
    .map((stage: any) => ({ id: stage.id, config: { ...(stage.config || {}) } }));
}

export function addStage(
  stages: BlockStage[],
  componentId: string,
  defaultConfig: Record<string, any> = {},
): BlockStage[] {
  if (!componentId) return stages;
  return [...stages, { id: componentId, config: { ...defaultConfig } }];
}

export function removeStage(stages: BlockStage[], index: number): BlockStage[] {
  if (index < 0 || index >= stages.length) return stages;
  return stages.filter((_, position) => position !== index);
}

export function moveStage(stages: BlockStage[], index: number, delta: number): BlockStage[] {
  const target = index + delta;
  if (index < 0 || index >= stages.length || target < 0 || target >= stages.length) return stages;
  const next = [...stages];
  const [moved] = next.splice(index, 1);
  next.splice(target, 0, moved);
  return next;
}

/**
 * Canvas -> backend `layers` payload.
 *
 * Block nodes stay top-level; their stages are emitted as child entries with
 * parentId/parentOrder so the registry can rebuild the ordered chain.
 */
export function blockLayersPayload(nodes: CanvasNodeLike[]): Record<string, any>[] {
  const payload: Record<string, any>[] = [];
  for (const node of nodes) {
    if (node.data?.parentId) continue; // already an expanded stage entry
    const options = blockOptionsOf(node);
    payload.push({
      id: node.id,
      type: node.data?.layerType,
      label: node.data?.label,
      componentId: node.data?.componentId,
      componentLevel: node.data?.componentLevel,
      componentDescription: node.data?.componentDescription,
      config: node.data?.config,
      inputShape: node.data?.inputShape,
      outputShape: node.data?.outputShape,
      params: node.data?.params,
      position: node.position,
      ...(options.residual ? { residual: true } : {}),
      ...(options.residual && options.residualScale !== 1
        ? { residualScale: options.residualScale }
        : {}),
    });
    stagesOf(node).forEach((stage, order) => {
      payload.push({
        id: node.id + ":stage:" + String(order),
        componentId: stage.id,
        componentLevel: "layer",
        config: stage.config,
        parentId: node.id,
        parentOrder: order,
      });
    });
  }
  return payload;
}

export interface BlockOptions {
  residual: boolean;
  residualScale: number;
}

/** Residual settings a block node carries; off and unscaled by default. */
export function blockOptionsOf(node: { data?: Record<string, any> } | null | undefined): BlockOptions {
  const residual = Boolean(node?.data?.residual);
  const raw = Number(node?.data?.residualScale);
  return {
    residual,
    residualScale: Number.isFinite(raw) && raw > 0 ? raw : 1,
  };
}

/**
 * `layers_config` -> block options, so reopening a saved network shows the
 * residual choice that was actually trained instead of a default.
 */
export function blockOptionsFromLayersConfig(
  layersConfig: any[] | undefined,
): BlockOptions[] {
  if (!Array.isArray(layersConfig)) return [];
  return layersConfig.map((layer) => {
    const residual = Boolean(layer?.residual);
    const raw = Number(layer?.residual_scale);
    return {
      residual,
      residualScale: residual && Number.isFinite(raw) && raw > 0 ? raw : 1,
    };
  });
}

/**
 * `layers_config` -> canvas nodes: re-attaches composed stages to their block.
 * Saved networks that predate stage storage keep working because the chain is
 * read back from the executable definition.
 */
export function stagesFromLayersConfig(layersConfig: any[] | undefined): BlockStage[][] {
  if (!Array.isArray(layersConfig)) return [];
  return layersConfig.map((layer) => {
    const stages = Array.isArray(layer?.components) ? layer.components : [];
    return stages
      .filter((stage: any) => stage && stage.id)
      .map((stage: any) => ({ id: String(stage.id), config: { ...(stage.config || {}) } }));
  });
}
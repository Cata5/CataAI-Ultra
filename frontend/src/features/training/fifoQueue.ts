import { api } from "@/services/api";
import type { PipelineItem, PipelinePhase } from "@/types/api";

export const FIFO_QUEUE_NAME = "Training Queue (FIFO)";
const LEGACY_DEFAULT_PIPELINE_NAME = "Default General Causal LM 48.5M 4-Stage Pipeline";

export function selectFifoQueue(pipelines: PipelineItem[]): PipelineItem | null {
  if (!Array.isArray(pipelines) || pipelines.length === 0) return null;
  const named = pipelines.find((p) => p.name === FIFO_QUEUE_NAME);
  if (named) return named;
  const custom = pipelines.find((p) => p.name !== LEGACY_DEFAULT_PIPELINE_NAME);
  return custom || null;
}

export async function fetchFifoQueue(): Promise<PipelineItem | null> {
  const list = await api.listPipelines();
  return selectFifoQueue(list);
}

export async function appendStageToFifoQueue(stageInput: Omit<PipelinePhase, "name"> & { name?: string }): Promise<PipelineItem> {
  const existing = await fetchFifoQueue();
  if (!existing || existing.status === "COMPLETED") {
    const firstStage: PipelinePhase = {
      ...stageInput,
      name: stageInput.name || `Stage 1 · ${stageInput.phase_type}`,
    };
    const created = await api.createPipeline(FIFO_QUEUE_NAME, [firstStage]);
    return api.getPipeline(created.pipeline_id);
  }
  const nextNum = existing.phases.length + 1;
  const nextStage: PipelinePhase = {
    ...stageInput,
    name: stageInput.name || `Stage ${nextNum} · ${stageInput.phase_type}`,
  };
  const nextPhases = [...existing.phases, nextStage];
  return api.updatePipeline(existing.id, { phases: nextPhases });
}

export async function removeStageFromFifoQueue(queue: PipelineItem, index: number): Promise<PipelineItem | null> {
  const nextPhases = queue.phases.filter((_, idx) => idx !== index);
  if (nextPhases.length === 0) {
    await api.deletePipeline(queue.id);
    return null;
  }
  const curIdx = queue.current_phase_index ?? queue.current_phase_idx ?? 0;
  const adjustedIdx = index < curIdx ? Math.max(0, curIdx - 1) : Math.min(curIdx, nextPhases.length - 1);
  return api.updatePipeline(queue.id, {
    phases: nextPhases,
    current_phase_index: adjustedIdx,
  });
}

export async function clearFifoQueue(queue: PipelineItem): Promise<void> {
  await api.deletePipeline(queue.id);
}

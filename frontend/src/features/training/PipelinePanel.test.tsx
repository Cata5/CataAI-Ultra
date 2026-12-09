import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { PipelinePanel } from "./PipelinePanel";
import { appendStageToFifoQueue, FIFO_QUEUE_NAME } from "./fifoQueue";
import { api } from "@/services/api";

vi.mock("@/services/api", () => ({
  api: {
    listPipelines: vi.fn(),
    getPipeline: vi.fn(),
    createPipeline: vi.fn(),
    updatePipeline: vi.fn(),
    startPipeline: vi.fn(),
    stopPipeline: vi.fn(),
    deletePipeline: vi.fn(),
  },
}));

describe("FIFO Training Queue (PipelinePanel + fifoQueue)", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    (api.listPipelines as any).mockResolvedValue([
      {
        id: "pipe_1",
        name: FIFO_QUEUE_NAME,
        status: "IDLE",
        current_phase_index: 0,
        phases: [
          {
            name: "Stage 1 · pretrain",
            phase_type: "pretrain",
            dataset_source: "ds_1",
            dataset_name: "wiki_ro.txt",
            network_id: "net_1",
            network_name: "Causal 48M",
            target_steps: 500,
            learning_rate: 0.003,
            run_payload: { precision: "bf16", peak_lr: 0.003 },
          },
          {
            name: "Stage 2 · chat_sft",
            phase_type: "chat_sft",
            dataset_source: "ds_2",
            dataset_name: "sft.jsonl",
            network_id: "net_1",
            network_name: "Causal 48M",
            target_steps: 250,
            learning_rate: 0.0006,
            run_payload: { precision: "bf16", peak_lr: 0.0006 },
          },
        ],
      },
    ]);
    (api.startPipeline as any).mockResolvedValue({ success: true });
    (api.updatePipeline as any).mockImplementation(async (_id: string, body: any) => ({
      id: "pipe_1",
      name: FIFO_QUEUE_NAME,
      status: "IDLE",
      current_phase_index: 0,
      phases: body.phases,
    }));
  });

  it("renders queued stages in FIFO order and starts the queue", async () => {
    render(<PipelinePanel showOverviewLink />);

    await waitFor(() => expect(screen.getByText("Stage 1 · pretrain")).toBeInTheDocument());
    expect(screen.getByText("Stage 2 · chat_sft")).toBeInTheDocument();
    expect(screen.getByText("#1")).toBeInTheDocument();
    expect(screen.getByText("#2")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /start queue/i }));
    await waitFor(() => expect(api.startPipeline).toHaveBeenCalledWith("pipe_1"));
  });

  it("appends a newly configured stage to the end of the FIFO queue", async () => {
    const updated = await appendStageToFifoQueue({
      phase_type: "simpo",
      dataset_source: "ds_3",
      target_steps: 100,
      learning_rate: 0.0002,
      run_payload: { task: "simpo" },
    });

    expect(api.updatePipeline).toHaveBeenCalledTimes(1);
    expect(updated.phases).toHaveLength(3);
    expect(updated.phases[2].name).toBe("Stage 3 · simpo");
  });
});

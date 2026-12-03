import { expect, test } from "@playwright/test";
import {
  createE2EDataset,
  deleteE2EDataset,
  waitForIdle,
} from "./helpers";

test("save network -> start run flow", async ({ request }) => {
  const netId = `e2e_net_${Date.now()}`;
  let runId: string | undefined;
  let datasetId: string | undefined;
  let saved = false;
  try {
    datasetId = await createE2EDataset(request, "e2e-network-run");
    const response = await request.post("/api/networks", {
      data: {
        id: netId,
        name: "E2E Network",
        d_model: 32,
        n_layers: 1,
        n_q: 2,
        n_kv: 1,
        d_h: 16,
        d_ff: 64,
      },
    });
    expect(response.ok()).toBeTruthy();
    saved = true;

    const started = await request.post("/api/runs", {
      data: {
        name: "e2e-network-run",
        network_id: netId,
        dataset_id: datasetId,
      },
    });
    expect(started.ok()).toBeTruthy();
    const body = await started.json();
    runId = body.payload?.run_id || body.payload?.id;
    expect(["started", "accepted"]).toContain(body.status);
    expect(runId).toBeTruthy();
  } finally {
    if (runId) {
      await request.post(`/api/runs/${runId}/stop`).catch(() => undefined);
      await waitForIdle(request);
    }
    if (saved) {
      await request.delete(`/api/networks/${netId}`).catch(() => undefined);
    }
    if (datasetId) {
      await deleteE2EDataset(request, datasetId);
    }
  }
});

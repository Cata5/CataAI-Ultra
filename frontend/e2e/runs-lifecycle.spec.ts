import { expect, test } from "@playwright/test";
import {
  createE2EDataset,
  deleteE2EDataset,
  waitForIdle,
} from "./helpers";

test("start -> stop run lifecycle", async ({ request }) => {
  let runId: string | undefined;
  let datasetId: string | undefined;
  try {
    datasetId = await createE2EDataset(request, "e2e-start-stop");
    const started = await request.post("/api/runs", {
      data: { name: "e2e-start-stop", dataset_id: datasetId },
    });
    expect(started.ok()).toBeTruthy();
    const body = await started.json();
    runId = body.payload?.run_id || body.payload?.id;
    expect(["started", "accepted"]).toContain(body.status);
    expect(runId).toBeTruthy();

    const stop = await request.post(`/api/runs/${runId}/stop`);
    expect(stop.ok()).toBeTruthy();
    expect((await stop.json()).success).toBeTruthy();
  } finally {
    if (runId) {
      await request.post(`/api/runs/${runId}/stop`).catch(() => undefined);
      await waitForIdle(request);
    }
    if (datasetId) {
      await deleteE2EDataset(request, datasetId);
    }
  }
});

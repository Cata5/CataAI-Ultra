import { expect, type APIRequestContext } from "@playwright/test";

/** Uploads and tokenizes a tiny instruction dataset for API flow tests. */
export async function createE2EDataset(
  request: APIRequestContext,
  label: string,
): Promise<string> {
  const upload = await request.post("/api/datasets/upload", {
    multipart: {
      file: {
        name: `${label}.jsonl`,
        mimeType: "application/jsonl",
        buffer: Buffer.from(
          JSON.stringify({
            instruction: "Say hello",
            input: "",
            output: "Hello from e2e",
          }) + "\n",
          "utf8",
        ),
      },
    },
  });
  expect(upload.ok()).toBeTruthy();
  const uploaded = await upload.json();
  const datasetId = uploaded.dataset_id || uploaded.id;
  expect(datasetId).toBeTruthy();

  const tokenize = await request.post(`/api/datasets/${datasetId}/tokenize`);
  expect(tokenize.ok()).toBeTruthy();
  return datasetId as string;
}

export async function deleteE2EDataset(
  request: APIRequestContext,
  datasetId: string,
): Promise<void> {
  await request.delete(`/api/datasets/${datasetId}`).catch(() => undefined);
}

/** Waits for stop to settle so the next test cannot race the old worker. */
export async function waitForIdle(request: APIRequestContext): Promise<void> {
  await expect
    .poll(
      async () => {
        const response = await request.get("/api/system/status");
        return (await response.json()).state;
      },
      { timeout: 10_000 },
    )
    .toMatch(/^(IDLE|STOPPED|COMPLETED|FAILED)$/);
  await new Promise((resolve) => setTimeout(resolve, 500));
}

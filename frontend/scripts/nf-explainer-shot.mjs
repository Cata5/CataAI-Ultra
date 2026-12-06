import { chromium } from "playwright";
import fs from "node:fs";

const outDir = "tmp/nf_audit/shots";
const url = "http://localhost:3123/academy#explainer";
fs.mkdirSync(outDir, { recursive: true });
const logs = [];
const browser = await chromium.launch();

async function runSession(name, viewport, isMobile, body) {
  const context = await browser.newContext({ viewport, deviceScaleFactor: isMobile ? 2 : 1, isMobile });
  const page = await context.newPage();
  page.on("console", (m) => { if (["error", "warning"].includes(m.type())) logs.push(name + " [" + m.type() + "] " + m.text().slice(0, 220)); });
  page.on("pageerror", (e) => logs.push(name + " [pageerror] " + String(e).slice(0, 220)));
  await page.goto(url, { waitUntil: "domcontentloaded", timeout: 120000 });
  await page.getByRole("button", { name: "Run forward pass" }).waitFor({ timeout: 120000 });
  await body(page, name);
  await context.close();
}
const shot = (page, file, full = true) => page.screenshot({ path: outDir + "/" + file + ".png", fullPage: full });

await runSession("desktop", { width: 1440, height: 1400 }, false, async (page) => {
  await shot(page, "nf-explainer-desktop-idle");
  await page.getByRole("button", { name: "Run forward pass" }).click();
  await page.getByText("replay verified").waitFor({ timeout: 180000 });
  await page.waitForTimeout(1800);
  await shot(page, "nf-explainer-desktop-tokens");

  await page.getByRole("button", { name: /^5 Scores$/ }).click();
  await page.waitForTimeout(700);
  await page.locator('[data-column="attention"] button', { hasText: /^softmax$/i }).first().click().catch(() => {});
  await page.waitForTimeout(500);
  const canvas = page.locator('[data-column="attention"] canvas').first();
  const box = await canvas.boundingBox();
  if (box) await page.mouse.move(box.x + box.width * 0.62, box.y + box.height * 0.72);
  await page.waitForTimeout(600);
  await shot(page, "nf-explainer-desktop-attention");

  await page.getByRole("button", { name: /^10 MLP$/ }).click();
  await page.locator('[data-column="mlp"]').getByRole("button", { name: "Expand" }).click().catch(() => {});
  await page.waitForTimeout(800);
  await shot(page, "nf-explainer-desktop-mlp");

  await page.getByRole("button", { name: /^7 Softmax$/ }).click();
  await page.locator('[data-column="output"]').getByRole("button", { name: "Expand" }).click().catch(() => {});
  await page.waitForTimeout(900);
  await shot(page, "nf-explainer-desktop-softmax");

  await page.getByRole("button", { name: "Guided demo", exact: true }).click();
  await page.waitForTimeout(2600);
  await shot(page, "nf-explainer-desktop-demo");

  await page.getByRole("button", { name: "Architecture", exact: true }).click();
  await page.waitForTimeout(1200);
  await shot(page, "nf-explainer-desktop-architecture");
});

await runSession("mobile", { width: 390, height: 844 }, true, async (page) => {
  await page.getByRole("button", { name: "Run forward pass" }).click();
  await page.getByText("replay verified").waitFor({ timeout: 180000 });
  await page.waitForTimeout(1800);
  await shot(page, "nf-explainer-mobile");
});

await browser.close();
fs.writeFileSync(outDir + "/nf-explainer-console.log", logs.join("\n"));
console.log("done", logs.length);
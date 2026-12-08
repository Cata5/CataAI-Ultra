import { chromium } from "playwright";
import fs from "node:fs";

// Live evidence for the registry-backed blueprint guide. Every fact below is read
// from the running app; nothing is asserted from source alone.
const outDir = "../audit/screenshots/network-studio-guide";
const url = "http://localhost:3123/studio";
fs.mkdirSync(outDir, { recursive: true });

const facts = [
  "# Network Studio blueprint guide - live browser facts",
  "# url " + url + " viewport 1600x1000",
  "# captured " + new Date().toISOString(),
];
const logs = [];
const record = (label, value) => facts.push("- " + label + ": " + value);

const browser = await chromium.launch();
const context = await browser.newContext({ viewport: { width: 1600, height: 1000 } });
const page = await context.newPage();
page.on("console", (m) => { if (["error", "warning"].includes(m.type())) logs.push("[" + m.type() + "] " + m.text().slice(0, 200)); });
page.on("pageerror", (e) => logs.push("[pageerror] " + String(e).slice(0, 200)));

const nodes = async () => page.locator(".react-flow__node").allInnerTexts();
const nodeSummary = (texts) => JSON.stringify(texts.map((t) => ({
  label: (t.split("\n")[0] || "").trim(),
  type: (t.match(/TYPE:\s*([^\n]+)/) || [])[1] || null,
  params: (t.match(/PARAMS:\s*([^\n]+)/) || [])[1] || null,
})));
const guideBadge = async () => (await page.getByRole("button", { name: /^Guide/ }).first().innerText()).replace(/\s+/g, " ");
const bodyText = () => page.evaluate(() => document.body.innerText);

await page.goto(url, { waitUntil: "domcontentloaded", timeout: 120000 });
await page.evaluate(() => window.localStorage.clear());
await page.reload({ waitUntil: "domcontentloaded", timeout: 120000 });
await page.getByRole("group", { name: "Block Library mode" }).waitFor({ timeout: 120000 });
await page.waitForFunction(() => document.querySelectorAll(".react-flow__node").length >= 5, null, { timeout: 120000 });
await page.waitForTimeout(3000);

// 1. A fresh studio seeds the registry chain instead of the legacy layer chain.
record("seeded-chain", nodeSummary(await nodes()));
record("seeded-badge", await guideBadge());
record("seeded-issues-banner", /Issues Found/.test(await bodyText()));

await page.screenshot({ path: outDir + "/studio-seeded.png" });

// 2. The guide lists the same five registry blocks and marks them placed.
record("seeded-guide-open-by-default", await page.getByText("Blueprint Flow").first().isVisible().catch(() => false));
await page.getByRole("button", { name: /^Guide/ }).first().click();
await page.waitForTimeout(1200);
const guideText = await page.evaluate(() => {
  const all = Array.from(document.querySelectorAll("span, div"));
  const head = all.find((d) => (d.textContent || "").trim().toLowerCase() === "blueprint flow");
  let el = head;
  while (el && !el.textContent.includes("Align Recommended Flow")) el = el.parentElement;
  return el ? el.innerText : "";
});
record("guide-text", JSON.stringify(guideText.replace(/\s+/g, " ").slice(0, 700)));
record("guide-placed-rows", (guideText.match(/Placed/g) || []).length);
record("guide-stage-count", (guideText.match(/\/\s*5\s*Stages/) || ["none"])[0]);
await page.screenshot({ path: outDir + "/guide-seeded.png" });
// The flyout floats over the canvas; close it before touching toolbar buttons.
await page.getByRole("button", { name: /^Guide/ }).first().click();
await page.waitForTimeout(600);

// 3. An emptied canvas offers the same five stages plus one-click placement.
await page.getByRole("button", { name: "Clear", exact: true }).click();
await page.waitForFunction(() => document.querySelectorAll(".react-flow__node").length === 0, null, { timeout: 30000 });
await page.waitForTimeout(1200);
record("empty-canvas-nodes", (await nodes()).length);
record("empty-canvas-place-buttons", await page.getByRole("button", { name: "+ Place", exact: true }).count());
record("empty-canvas-full-flow", await page.getByRole("button", { name: /Place Full Flow/ }).count());
await page.screenshot({ path: outDir + "/guide-empty-canvas.png" });

// 4. A single stage inserts the real component and says so.
await page.getByRole("button", { name: "+ Place", exact: true }).nth(3).click();
await page.waitForFunction(() => document.querySelectorAll(".react-flow__node").length === 1, null, { timeout: 30000 });
await page.waitForTimeout(2500);
const single = await nodes();
record("single-stage-nodes", nodeSummary(single));
record("single-stage-status", JSON.stringify(((await bodyText()).match(/placed on the canvas/) || [])[0] || "none"));
await page.locator(".react-flow__node").first().click();
await page.waitForTimeout(1200);
const inspector = await bodyText();
record(
  "single-stage-inspector-registry-field",
  JSON.stringify(((inspector.match(/REGISTRY COMPONENT[\s\S]{0,90}/) || ["none"])[0]).replace(/\s+/g, " ")),
);
await page.screenshot({ path: outDir + "/guide-single-stage.png" });

// 5. The recommended flow rebuilds the whole executable chain.
await page.getByRole("button", { name: "Clear", exact: true }).click();
await page.waitForFunction(() => document.querySelectorAll(".react-flow__node").length === 0, null, { timeout: 30000 });
await page.getByRole("button", { name: /Place Full Flow/ }).click();
await page.waitForFunction(() => document.querySelectorAll(".react-flow__node").length === 5, null, { timeout: 30000 });
await page.waitForTimeout(2500);
record("full-flow-nodes", nodeSummary(await nodes()));
record("full-flow-badge", await guideBadge());
const after = await bodyText();
record("full-flow-status", JSON.stringify((after.match(/Placed the five[^\n]*/) || ["none"])[0]));
record("full-flow-issues-banner", /Issues Found/.test(after));
record("full-flow-validation", JSON.stringify((after.match(/Validated[^\n]*/) || ["none"])[0]));
await page.screenshot({ path: outDir + "/guide-place-full-flow.png" });

record("console-errors", logs.length ? JSON.stringify(logs.slice(0, 8)) : "none");
fs.writeFileSync(outDir + "/browser-facts.txt", facts.join("\n") + "\n");
await browser.close();
console.log(facts.join("\n"));
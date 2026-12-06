import { chromium } from "playwright";
import fs from "node:fs";

const outDir = "tmp/nf_audit/shots";
const url = "http://localhost:3123/studio";
fs.mkdirSync(outDir, { recursive: true });
const logs = [];
const facts = [];
const browser = await chromium.launch();
const context = await browser.newContext({ viewport: { width: 1600, height: 1000 } });
const page = await context.newPage();
page.on("console", (m) => { if (["error", "warning"].includes(m.type())) logs.push("[" + m.type() + "] " + m.text().slice(0, 220)); });
page.on("pageerror", (e) => logs.push("[pageerror] " + String(e).slice(0, 220)));
await page.goto(url, { waitUntil: "domcontentloaded", timeout: 120000 });
await page.evaluate(() => window.localStorage.removeItem("nf.studio.mode"));
await page.reload({ waitUntil: "domcontentloaded", timeout: 120000 });

const switchGroup = page.getByRole("group", { name: "Block Library mode" });
const palette = page.locator("aside").filter({ has: switchGroup }).first();
await switchGroup.waitFor({ timeout: 120000 });
await page.waitForTimeout(3000);
// Close the blueprint flyout so the canvas and inspector are readable.
const guideBtn = page.getByRole("button", { name: /^Guide/ }).first();
if (await guideBtn.count()) { await guideBtn.click(); await page.waitForTimeout(800); }

const libraryFacts = async (label) => {
  const text = await palette.innerText();
  const blocks = text.match(/(\d+) \/ (\d+) blocks/);
  const comps = text.match(/(\d+) components/);
  facts.push([label,
    "easyPressed=" + (await palette.getByRole("button", { name: "Easy" }).getAttribute("aria-pressed")),
    "count=" + (blocks ? blocks[0] : comps ? comps[0] : "none"),
    "sections=" + (await palette.getByRole("heading").count()),
    "addButtons=" + (await palette.getByRole("button", { name: /^Add / }).count()),
    "hiddenNote=" + JSON.stringify((text.match(/\d+ layers, stage modules[^\n]*/) || ["none"])[0]),
  ].join(" "));
};

const inspectorNode = () => {
  const all = Array.from(document.querySelectorAll("div"));
  let el = all.reverse().find((d) => (d.textContent || "").trim() === "TENSOR CONTRACT");
  while (el && !el.textContent.includes("Validate & count exact parameters")) el = el.parentElement;
  return el;
};
const inspectorText = () => page.evaluate(`(${inspectorNode.toString()})()?.innerText ?? ""`);
const inspectorRect = () => page.evaluate(`(() => { const el = (${inspectorNode.toString()})(); if (!el) return null; const r = el.getBoundingClientRect(); return { x: Math.round(r.x), y: Math.round(r.y), width: Math.round(r.width), height: Math.round(r.height) }; })()`);

const inspectorFacts = async (label) => {
  const text = await inspectorText();
  facts.push([label,
    "chars=" + text.length,
    "contract=" + text.includes("TENSOR CONTRACT"),
    "internalLayers=" + text.includes("INTERNAL LAYERS"),
    "formula=" + text.includes("PARAMETER FORMULA"),
    "validate=" + (await page.getByRole("button", { name: /Validate & count exact parameters/ }).count()),
    "fields=" + JSON.stringify((text.match(/\d+ fields/) || ["none"])[0]),
    "unlockHint=" + text.includes("unlock in Advanced"),
    "stageSettings=" + (await page.getByRole("button", { name: /Edit stage .* settings/ }).count()),
    "blockOptions=" + (await page.getByLabel("Block options").count()),
  ].join(" "));
  return text;
};

await libraryFacts("easy-library");
await palette.screenshot({ path: outDir + "/nf-studio-mode-easy-library.png" });
await page.screenshot({ path: outDir + "/nf-studio-mode-easy-full.png" });

// Add a registry-backed block from the Easy list and read its inspector.
await palette.getByRole("button", { name: "Add GPT Decoder Block" }).click();
await page.waitForTimeout(2500);
const easyInspector = await inspectorFacts("easy-inspector");
const inspectorBox = await inspectorRect();
await page.evaluate(() => { const el = Array.from(document.querySelectorAll("div")).reverse().find((d) => (d.textContent || "").trim() === "TENSOR CONTRACT"); const target = el && el.closest("aside, div[class*=overflow-y-auto]"); if (el) el.scrollIntoView({ block: "center" }); });
await page.waitForTimeout(600);
await page.screenshot({ path: outDir + "/nf-studio-mode-easy-inspector.png" });

// Flip only the library to Advanced; the inspector must not change.
await palette.getByRole("button", { name: "Advanced" }).click();
await page.waitForTimeout(1800);
await libraryFacts("advanced-library");
const advancedInspector = await inspectorFacts("advanced-inspector");
facts.push("inspector identical across modes: " + (easyInspector === advancedInspector));
await palette.screenshot({ path: outDir + "/nf-studio-mode-advanced-library.png" });
await page.screenshot({ path: outDir + "/nf-studio-mode-advanced-full.png" });

// Search finds things by name in both modes and says where hidden matches live.
await palette.getByRole("button", { name: "Easy" }).click();
await page.waitForTimeout(800);
await palette.getByLabel("Search blocks").fill("silu");
await page.waitForTimeout(900);
facts.push("easy-search-silu: " + (await palette.innerText()).replace(/\n/g, " | ").slice(0, 300));
await palette.screenshot({ path: outDir + "/nf-studio-mode-easy-search.png" });
await palette.getByRole("button", { name: "Advanced" }).click();
await page.waitForTimeout(900);
facts.push("advanced-search-silu: " + (await palette.innerText()).replace(/\n/g, " | ").slice(0, 220));
await palette.screenshot({ path: outDir + "/nf-studio-mode-advanced-search.png" });

// The choice survives a reload (stored per browser, never with the network).
await page.reload({ waitUntil: "domcontentloaded", timeout: 120000 });
await switchGroup.waitFor({ timeout: 120000 });
await page.waitForTimeout(3000);
facts.push("after-reload easyPressed=" + (await page.getByRole("group", { name: "Block Library mode" }).getByRole("button", { name: "Easy" }).getAttribute("aria-pressed")));
await page.evaluate(() => window.localStorage.removeItem("nf.studio.mode"));

await browser.close();
fs.writeFileSync(outDir + "/nf-studio-mode-facts.txt", facts.join("\n"));
fs.writeFileSync(outDir + "/nf-studio-mode-console.log", logs.join("\n"));
console.log(facts.join("\n"));
console.log("inspectorBox", JSON.stringify(inspectorBox));
console.log("---console---");
console.log(logs.join("\n"));
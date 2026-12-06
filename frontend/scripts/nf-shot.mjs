import { chromium } from "playwright";
import fs from "node:fs";

const target = process.argv[2];
const outDir = process.argv[3];
const label = process.argv[4] || "shot";
const waitMs = Number(process.argv[5] || 8000);
const clickText = process.argv[6] || "";

fs.mkdirSync(outDir, { recursive: true });
const browser = await chromium.launch();
const logs = [];
async function capture(name, viewport, isMobile) {
  const context = await browser.newContext({ viewport, deviceScaleFactor: isMobile ? 2 : 1, isMobile });
  const page = await context.newPage();
  page.on("console", (msg) => { if (["error", "warning"].includes(msg.type())) logs.push(name + " [" + msg.type() + "] " + msg.text().slice(0, 300)); });
  page.on("pageerror", (err) => logs.push(name + " [pageerror] " + String(err).slice(0, 300)));
  page.on("requestfailed", (req) => logs.push(name + " [requestfailed] " + req.url().slice(0, 160)));
  try {
    await page.goto(target, { waitUntil: "domcontentloaded", timeout: 60000 });
  } catch (err) {
    logs.push(name + " [goto] " + String(err).slice(0, 200));
  }
  await page.waitForTimeout(waitMs);
  if (clickText) {
    try {
      await page.getByRole("button", { name: clickText }).first().click({ timeout: 8000 });
      await page.waitForTimeout(6000);
    } catch (err) {
      logs.push(name + " [click] " + String(err).slice(0, 200));
    }
  }
  await page.screenshot({ path: outDir + "/" + label + "-" + name + ".png", fullPage: true });
  fs.writeFileSync(outDir + "/" + label + "-" + name + ".txt", await page.evaluate(() => document.body.innerText.slice(0, 4000)));
  await context.close();
}
await capture("desktop", { width: 1440, height: 960 }, false);
await capture("mobile", { width: 390, height: 844 }, true);
await browser.close();
fs.writeFileSync(outDir + "/" + label + "-console.log", logs.join("\n"));
console.log("done", label);

import { chromium } from "playwright";
const browser = await chromium.launch();
const ctx = await browser.newContext({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 2, isMobile: true });
const page = await ctx.newPage();
await page.goto("http://localhost:3123/academy#explainer", { waitUntil: "domcontentloaded", timeout: 120000 });
await page.getByRole("button", { name: "Run forward pass" }).click();
await page.getByText("replay verified").waitFor({ timeout: 180000 });
await page.waitForTimeout(1500);
const diag = await page.evaluate(() => {
  const wide = [];
  document.querySelectorAll("*").forEach((el) => {
    const r = el.getBoundingClientRect();
    if (r.width > 0 && r.right > window.innerWidth + 2) {
      wide.push({ tag: el.tagName, cls: String(el.className).slice(0, 60), right: Math.round(r.right), w: Math.round(r.width) });
    }
  });
  return { innerWidth: window.innerWidth, scrollWidth: document.documentElement.scrollWidth, wide: wide.slice(0, 12) };
});
console.log(JSON.stringify(diag, null, 1));
await page.mouse.move(200, 700);
for (let step = 0; step < 4; step += 1) { await page.mouse.wheel(0, 320); await page.waitForTimeout(350); }
await page.waitForTimeout(900);
await page.screenshot({ path: "tmp/nf_audit/shots/nf-explainer-mobile-diagram.png", fullPage: false });
await browser.close();
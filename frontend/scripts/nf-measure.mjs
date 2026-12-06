import { chromium } from "playwright";
const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
await page.goto("http://localhost:3123/academy#explainer", { waitUntil: "domcontentloaded", timeout: 120000 });
await page.getByRole("button", { name: "Run forward pass" }).click();
await page.getByText("replay verified").waitFor({ timeout: 120000 });
await page.waitForTimeout(1500);
const info = await page.evaluate(() => {
  const root = document.querySelector('[data-column]')?.closest('div');
  const cols = Array.from(document.querySelectorAll('[data-column]'));
  const round = (n) => Math.round(n);
  const box = (el) => { const r = el.getBoundingClientRect(); return { w: round(r.width), x: round(r.x), h: round(r.height) }; };
  return {
    viewport: window.innerWidth,
    bodyW: round(document.body.clientWidth),
    columns: cols.map((c) => ({ id: c.getAttribute('data-column'), ...box(c) })),
    columnsParent: root ? { cls: root.className, ...box(root) } : null,
    parentStyle: root ? getComputedStyle(root).gridTemplateColumns : null,
    bodyGrid: (() => { const b = cols[0]?.parentElement?.parentElement; return b ? { cls: b.className, grid: getComputedStyle(b).gridTemplateColumns, ...box(b) } : null; })(),
    overflowX: (() => { const el = cols[0]?.parentElement; return el ? { scrollW: el.scrollWidth, clientW: el.clientWidth } : null; })(),
    docScrollW: document.documentElement.scrollWidth,
  };
});
console.log(JSON.stringify(info, null, 2));
await browser.close();

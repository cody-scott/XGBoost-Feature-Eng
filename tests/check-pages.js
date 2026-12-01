// Visits every page of the site at desktop and phone widths and fails if any page
// throws a script error, has a simulator or quiz that did not render, or scrolls sideways.
// Usage: node tests/check-pages.js [base-url]   (default http://localhost:8000/index.html)
const { chromium } = require("playwright");

(async () => {
  const base = process.argv[2] || "http://localhost:8000/index.html";
  const browser = await chromium.launch();
  const problems = [];
  for (const vp of [{ width: 1280, height: 900 }, { width: 390, height: 844 }]) {
    const page = await browser.newPage({ viewport: vp });
    const errs = [];
    page.on("pageerror", (e) => errs.push("pageerror: " + e.message));
    page.on("console", (m) => {
      // External fonts/CDN may be unreachable in some environments; only count script errors.
      if (m.type() === "error" && !/Failed to load resource/.test(m.text())) errs.push("console: " + m.text());
    });
    await page.goto(base);
    await page.waitForFunction(() => window.XFE && XFE.pages.length > 0);
    const ids = await page.evaluate(() => ["home", ...XFE.pages.filter((p) => p.id !== "home").map((p) => p.id)]);
    for (const id of ids) {
      errs.length = 0;
      await page.evaluate((i) => { location.hash = i; }, id);
      await page.waitForTimeout(250);
      const info = await page.evaluate(() => ({
        sims: [...document.querySelectorAll("[data-sim]")].filter((s) => !s.querySelector("svg")).map((s) => "sim:" + s.dataset.sim),
        quizzes: [...document.querySelectorAll("[data-quiz]")].filter((q) => !q.querySelector(".opt")).map((q) => "quiz:" + q.dataset.quiz),
        overflow: document.documentElement.scrollWidth - window.innerWidth,
      }));
      const bad = info.sims.concat(info.quizzes);
      if (errs.length || bad.length || info.overflow > 1) problems.push({ width: vp.width, page: id, errors: [...errs], notRendered: bad, overflowPx: info.overflow });
    }
    console.log(`width ${vp.width}: checked ${ids.length} pages`);
    await page.close();
  }
  await browser.close();
  if (problems.length) {
    console.error(JSON.stringify(problems, null, 2));
    process.exit(1);
  }
  console.log("All pages passed.");
})().catch((e) => { console.error(e); process.exit(1); });

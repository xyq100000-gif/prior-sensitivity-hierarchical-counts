// Exercise the offline file, export and all views. Requires Playwright and Edge or Chrome.
const { chromium } = require("playwright");
const assert = require("node:assert/strict");
const path = require("node:path");
const fs = require("node:fs");
const { pathToFileURL } = require("node:url");
const root = path.resolve(__dirname, "..");
const target = pathToFileURL(path.join(root, "index.html")).href;
const dir = path.resolve(process.argv[2] || "runs/qa-" + Date.now());
fs.mkdirSync(dir, { recursive: true });
const options = { headless: true, args: ["--disable-background-networking", "--disable-gpu"] };
if (process.env.BROWSER_PATH) options.executablePath = process.env.BROWSER_PATH;
else options.channel = "msedge";
async function run() {
  const b = await chromium.launch(options);
  try {
    const p = await b.newPage({ acceptDownloads: true });
    p.setDefaultTimeout(4000);
    const errors = [];
    p.on("pageerror", (e) => errors.push(e.message));
    p.on("request", (r) => {
      if (/^https?:/.test(r.url())) errors.push(r.url());
    });
    p.on("console", (e) => {
      if (e.type() === "error") errors.push(e.text());
    });
    let tests = 0;
    const view = async (id) => {
      await p.locator('button[data-page="' + id + '"]').click();
      await p.locator('button[data-page="' + id + '"][aria-current]').waitFor();
    };
    const check = async () => {
      const s = await p.evaluate(() => ({
        overflow: document.documentElement.scrollWidth - innerWidth,
        invalid: /undefined|NaN|Infinity|__PAYLOAD__|\[object Object\]/.test(document.body.innerText),
        missing: !document.querySelector("h1") || ![...document.querySelectorAll("main h2")].length,
        controls: [...document.querySelectorAll("button,select")].filter(
          (e) => e.offsetWidth && e.getBoundingClientRect().right > innerWidth + 1,
        ).length,
      }));
      assert.deepEqual(s, { overflow: 0, invalid: false, missing: false, controls: 0 });
      assert.deepEqual(errors, []);
      tests++;
    };
    const download = async (selector, name) => {
      const pending = p.waitForEvent("download");
      await p.locator(selector).click();
      const d = await pending;
      const out = path.join(dir, name);
      await d.saveAs(out);
      assert(fs.statSync(out).size > 30);
      return out;
    };
    for (const width of [1360, 1024, 768, 390, 320]) {
      await p.setViewportSize({ width, height: 1000 });
      await p.goto(target);
      await p.reload();
      if (errors.length) throw Error(errors.join(" | "));
      const keys = await p.locator("nav button").evaluateAll((a) => a.map((b) => b.dataset.page));
      assert(keys.length >= 3);
      for (const lang of ["en", "zh"]) {
        if (lang === "zh") await p.locator("#lang").click();
        for (const k of keys) {
          await view(k);
          await check();
          if ([1360, 390].includes(width)) {
            await p.screenshot({
              path: path.join(dir, [width, lang, k].join("-") + ".png"),
              fullPage: true,
            });
          }
          if (width === 1360 && lang === "en") {
            if (await p.locator("#export").count()) {
              const csv = await download("#export", k + ".csv");
              const s = fs.readFileSync(csv, "utf8");
              assert(!s.includes("undefined") && !s.includes("[object Object]"));
              assert(s.trim().split("\n").length > 1);
            }
          }
        }
      }
    }
    await p.setViewportSize({ width: 1270, height: 980 });
    await p.goto(target);
    await p.reload();
    for (const k of await p.locator("nav button").evaluateAll((a) => a.map((b) => b.dataset.page))) {
      await view(k);
      const controls = await p.evaluate(() =>
        [
          ...document.querySelectorAll(
            "main button[data-key]:not(:disabled),main select[data-key] option",
          ),
        ].map((el) => [
          el.dataset.key || el.parentElement.dataset.key,
          el.dataset.val || el.value,
          el.tagName === "OPTION",
        ]),
      );
      for (const [key, v, select] of controls) {
        if (select) {
          const control = p.locator('select[data-key="' + key + '"]');
          if (!(await control.count())) continue;
          await control.selectOption(v);
        } else {
          const a = p.locator('button[data-key="' + key + '"][data-val="' + v + '"]');
          if ((await a.count()) && (await a.isEnabled())) await a.click();
        }
        await check();
      }
    }
    const audit = await p.evaluate(() => {
      const ok = (condition, s) => {
        if (!condition) throw Error(s);
      };
      let plans = 0,
        positions = 0,
        geography = 0;
      for (const r of D.review) {
        const field = { chance: "probability", count: "mean", excess: "excess" }[r.policy];
        const eligible = records.filter((x) => x.year === r.year && x.method === r.method);
        const chosen = eligible
          .sort((a, b) => b[field] - a[field] || a.area.localeCompare(b.area))
          .slice(0, r.slots);
        ok(
          chosen.length === r.slots && chosen.every((z) => z[r.policy + "_rank"] <= r.slots),
          "rank disagreement",
        );
        ok(chosen.filter((x) => x.observed >= x.threshold).length === r.hits, "hits");
        ok(
          chosen.reduce((s, x) => s + Math.max(0, x.observed - x.threshold + 1), 0) === r.extra,
          "excess",
        );
        ok(Math.abs(total(chosen, "probability") - r.expected_hits) < 1e-7, "expected");
        plans++;
        positions += chosen.length;
      }
      for (const kind of ["country", "hidden"])
        for (const year of years) {
          const block = points.filter((r) => r.year === year && r.case === kind);
          for (const fold of new Set(block.map((r) => r.fold))) {
            const polygon = vertices(block.filter((r) => r.fold !== fold));
            for (const z of block.filter((r) => r.fold === fold)) {
              const outside = polygon.some((v, i) => {
                const w = polygon[(i + 1) % polygon.length];
                return (w.x - v.x) * (z.y - v.y) - (w.y - v.y) * (z.x - v.x) < -1e-9;
              });
              ok(Number(outside) === z.outside, "hull");
              geography++;
            }
          }
        }
      for (const bins of Object.values(D.bins))
        ok(bins.length === 102 && Math.abs(sum(bins) - 1) < 1e-7, "histogram");
      for (const probs of Object.values(D.pit)) ok(Math.abs(sum(probs) - 1) < 1e-8, "calibration");
      for (const r of D.reversals)
        ok(r.first_mean > r.second_mean && r.probability < 0.5, "rate comparison");
      return { plans, positions, geography };
    });
    assert.deepEqual(audit, { plans: 288, positions: 5400, geography: 2388 });
    console.log("Independent browser calculations", audit);
    await view("transfer");
    await p.locator('button[data-key="scope"][data-val="hidden"]').click();
    for (const group of [0, 1, 2, 3, 4]) {
      await p.locator('select[data-key="fold"]').selectOption(String(group));
      await check();
    }
    await p.locator('button[data-key="scope"][data-val="country"]').click();
    for (const group of ["Scotland", "England", "Wales"]) {
      await p.locator('select[data-key="country"]').selectOption(group);
      await check();
    }
    const pick = p.locator("#heldName");
    await pick.selectOption({ index: 3 });
    assert.equal(await p.locator("circle#marker").count(), 1);
    const mark = p.locator("circle[data-place]").first();
    await mark.dispatchEvent("click");
    assert.equal(await mark.getAttribute("data-place"), await pick.inputValue());
    await check();
    await view("sum");
    for (const y of [2020, 2021, 2022, 2023, 2024, 2025]) {
      await p.locator('select[data-key="year"]').selectOption(String(y));
      for (const cv of [0, 4, 8, 12, 16]) {
        await p.locator('button[data-key="cv"][data-val="' + cv + '"]').click();
        await check();
      }
    }
    await view("review");
    for (const policy of ["chance", "count", "excess"]) {
      await p.locator('select[data-key="policy"]').selectOption(policy);
      for (const size of [5, 10, 20, 40]) {
        await p.locator('button[data-key="budget"][data-val="' + size + '"]').click();
        await check();
        assert.equal(await p.locator("main section").last().locator("tbody tr").count(), size);
      }
    }
    assert.deepEqual(errors, []);
    console.log(
      "Passed",
      tests,
      "view/control checks, two languages, five widths and CSV export. No external requests.",
    );
  } finally {
    await b.close();
  }
}
run().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});

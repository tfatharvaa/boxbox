import assert from "node:assert/strict";
import { pathToFileURL } from "node:url";
import { chromium } from "@playwright/test";

// Match the slider's native units, e.g. laps on the snapshot page.
export async function probe(page, start, duration = 3000) {
  const slider = page.getByRole("slider");
  await slider.fill(String(start), { timeout: 10000 });
  assert.equal(
    await slider.inputValue(),
    String(start),
    "Position outside the loaded replay",
  );
  await page
    .getByRole("button", { name: /^Play( replay)?$/ })
    .click({ timeout: 10000 });
  const result = await slider.evaluate(
    async (el, duration) => {
      const intervals = [];
      const from = Number(el.value);
      let previous = await new Promise(requestAnimationFrame);
      const first = previous;
      do {
        const now = await new Promise(requestAnimationFrame);
        intervals.push(now - previous);
        previous = now;
      } while (previous - first < duration);
      intervals.sort((a, b) => a - b);
      return {
        from,
        to: Number(el.value),
        samples: intervals.length,
        p95Ms: intervals[Math.ceil(intervals.length * 0.95) - 1],
        maxMs: intervals.at(-1),
        over25Ms: intervals.filter((dt) => dt > 25).length,
      };
    },
    duration,
    { timeout: duration + 10000 },
  );
  assert.ok(result.to > result.from, "Playback did not advance");
  await page
    .getByRole("button", { name: /^Pause( replay)?$/ })
    .click({ timeout: 3000 });
  return result;
}

if (
  process.argv[1] &&
  import.meta.url === pathToFileURL(process.argv[1]).href
) {
  const [url, ...positions] = process.argv.slice(2);
  assert.ok(
    url && positions.length && positions.every((x) => /^\d+$/.test(x)),
    "Usage: node scripts/probe-replay.mjs <local URL> <position> [...]",
  );
  const target = new URL(url);
  assert.ok(
    target.protocol === "http:" &&
      ["localhost", "127.0.0.1", "[::1]"].includes(target.hostname),
    "Expected a local replay URL",
  );
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage({
      viewport: { width: 1280, height: 780 },
    });
    const errors = [];
    page.on("pageerror", (error) => errors.push(error.message));
    await page.goto(target.href);
    for (const pos of positions) {
      const sample = await probe(page, Number(pos));
      assert.deepEqual(errors, []);
      console.log(JSON.stringify({ coverage: "sample only", ...sample }));
    }
  } finally {
    await browser.close();
  }
}

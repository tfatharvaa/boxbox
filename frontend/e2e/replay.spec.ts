import { test, expect } from "@playwright/test";

for (const width of [390, 1366]) {
  test("paired strategy and keyboard replay at " + width, async ({ page }) => {
    await page.setViewportSize({ width, height: 900 });
    const race = {
      year: 2024,
      round: 1,
      event: "Fixture",
      event_id: "fixture",
      max_lap: 50,
      default_lap: 10,
      dataset_version: "test",
      driver_count: 1,
    };
    const driver = {
      driver_id: "ver",
      completed_lap: 10,
      gap_to_leader_s: 0,
      interval_to_ahead_s: null,
      lap_time_s: 90,
      compound: "MEDIUM",
    };
    const stops: number[] = [];
    await page.route("**/replay/races", (r) =>
      r.fulfill({ json: { races: [race] } }),
    );
    await page.route("**/replay/state?*", (r) =>
      r.fulfill({
        json: {
          ...race,
          lap: Number(new URL(r.request().url()).searchParams.get("lap")),
          events: [],
          drivers: [driver],
        },
      }),
    );
    await page.route("**/predict/ensemble", (r) =>
      r.fulfill({ json: { summary: [] } }),
    );
    await page.route("**/simulate/s1", (r) => {
      const payload = r.request().postDataJSON();
      stops.push(payload.pit_stops[0]?.loss_s ?? 0);
      return r.fulfill({
        json: {
          ...race,
          seed: payload.seed,
          samples: payload.samples,
          cutoff_lap: 10,
          cutoff_time_ns: 123,
          excluded_drivers: [],
          model_version: "fixture",
          results: [
            {
              driver_id: "ver",
              expected_finish_position: 1,
              finish_position_distribution: { p10: 1, p90: 1 },
            },
          ],
        },
      });
    });
    await page.goto("/replay");
    await page.getByRole("button", { name: "Sensitivity" }).press("Enter");
    await page.getByLabel(/Traffic delay/).fill("3");
    await page
      .getByRole("button", { name: "Compare with staying out" })
      .click();
    await expect(page.getByText(/Adjusted loss 26.0 s/)).toBeVisible();
    expect(stops).toEqual([0, 26]);
    expect(
      await page.evaluate(() => document.documentElement.scrollWidth),
    ).toBeLessThanOrEqual(width);
    await page.getByRole("slider").press("ArrowRight");
    await expect(page.getByText(/Branch from lap 11 /)).toBeVisible();
    await expect(page.getByText(/Adjusted loss/)).toHaveCount(0);
    await page.getByRole("button", { name: "Restart replay" }).click();
    await expect(page.getByText(/Branch from lap 10 /)).toBeVisible();
    await page.getByLabel("Playback speed").selectOption("4");
    await page.clock.install();
    const blocked = page.waitForRequest(/replay\/state.*lap=11/);
    let release!: () => void;
    const gate = new Promise<void>((resolve) => {
      release = resolve;
    });
    await page.route("**/replay/state?*", async (route) => {
      await gate;
      await route.fulfill({ status: 404, json: { detail: "Unavailable" } });
    });
    await page.getByRole("button", { name: "Play replay" }).click();
    await page.clock.fastForward(300);
    await blocked;
    await page.clock.fastForward(2000);
    await expect(page.getByRole("slider")).toHaveValue("11");
    release();
    await expect(page.getByRole("alert")).toBeVisible();
    await expect(
      page.getByRole("button", { name: "Play replay" }),
    ).toBeDisabled();
  });
}

test("changing season selects an available event", async ({ page }) => {
  await page.route("**/races", (r) =>
    r.fulfill({
      json: {
        races: [
          { year: 2023, event_name: "Older" },
          { year: 2024, event_name: "Latest" },
        ],
      },
    }),
  );
  await page.goto("/");
  const selectors = page.getByRole("combobox");
  await expect(selectors.nth(1)).toHaveValue("Latest");
  await selectors.first().selectOption("2023");
  await expect(selectors.nth(1)).toHaveValue("Older");
});

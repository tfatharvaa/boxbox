import assert from "node:assert/strict";
import { adjustedLoss, sameRun } from "./sensitivity.mjs";

assert.equal(adjustedLoss(23, [3, -2, 8, 4]), 20);
assert.equal(adjustedLoss(23, [0, 0, 0, 0]), 23);
for (const values of [
  [-1, 0, 0, 0],
  [0, -31, 0, 0],
  [0, 0, 23, 0],
  [0, 0, 0, NaN],
  [1],
]) {
  assert.throws(() => adjustedLoss(23, values));
}
const base = {
  results: [{ driver_id: "a" }, { driver_id: "b" }],
  seed: 42,
  samples: 100,
  model_version: "v1",
  cutoff_time_ns: 10,
  excluded_drivers: [],
};
assert.ok(sameRun(base, base));
for (const key of Object.keys(base))
  assert.ok(!sameRun(base, { ...base, [key]: null }));

// All terms are total relative seconds over one pit window.
export const factors = [
  ["Traffic delay", 0, 60],
  ["Track position change (+ lost, − gained)", -30, 30],
  ["Safety car saving", 0, 60],
  ["Weather change (+ lost, − gained)", -60, 60],
];

export function adjustedLoss(loss, values) {
  if (
    values.length !== factors.length ||
    factors.some(
      ([, low, high], i) =>
        !Number.isFinite(values[i]) || values[i] < low || values[i] > high,
    )
  ) {
    throw new Error("Enter each time adjustment within its displayed bounds.");
  }
  const [traffic, position, saving, weather] = values;
  const net = loss + traffic + position - saving + weather;
  if (
    !Number.isFinite(net) ||
    saving >= loss ||
    net < 0.1 - 1e-9 ||
    net > 120 + 1e-9
  )
    throw new Error(
      "Safety car saving must be below pit loss. Keep adjusted loss between 0.1 and 120 seconds.",
    );
  return Math.round(net * 10) / 10;
}

export function sameRun(a, b) {
  return (
    ["seed", "samples", "model_version", "cutoff_time_ns"].every(
      (key) => a[key] === b[key],
    ) &&
    JSON.stringify(a.excluded_drivers) === JSON.stringify(b.excluded_drivers) &&
    Array.isArray(b.results) &&
    a.results.length === b.results.length &&
    a.results.every((row, i) => row.driver_id === b.results[i].driver_id)
  );
}

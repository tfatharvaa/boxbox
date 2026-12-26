import type { components } from "./generated";
type Schemas = components["schemas"];
import { adjustedLoss, sameRun } from "./sensitivity.mjs";
import type { ReplayRace, ReplaySnapshot } from "@/lib/predictionTypes";

const API_BASE = process.env.NEXT_PUBLIC_API_BASE || "http://127.0.0.1:8000";

export async function getRaces() {
  const res = await fetch(`${API_BASE}/races`, { cache: "no-store" });
  if (!res.ok) throw new Error("Failed to load races");
  return res.json();
}

export async function predictEnsemble(year: number, event: string) {
  const res = await fetch(`${API_BASE}/predict/ensemble`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ year, event } satisfies Schemas["RaceRequest"]),
  });

  if (!res.ok) throw new Error("Failed to predict ensemble");
  return res.json();
}

export async function predictSingleModel(
  year: number,
  event: string,
  model: Schemas["SingleModelRequest"]["model"],
) {
  const res = await fetch(`${API_BASE}/predict/single-model`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      year,
      event,
      model,
    } satisfies Schemas["SingleModelRequest"]),
  });

  if (!res.ok) throw new Error("Failed to predict single model");
  return res.json();
}

export async function getReplayRaces(): Promise<{ races: ReplayRace[] }> {
  const res = await fetch(`${API_BASE}/replay/races`, { cache: "no-store" });
  if (!res.ok) throw new Error("Failed to load replay races");
  return res.json();
}

export async function getReplayState(
  race: ReplayRace,
  lap: number,
  signal?: AbortSignal,
): Promise<ReplaySnapshot> {
  const query = new URLSearchParams({
    year: String(race.year),
    round_number: String(race.round),
    event: race.event,
    lap: String(lap),
  });
  const res = await fetch(`${API_BASE}/replay/state?${query}`, {
    cache: "no-store",
    signal,
  });
  if (!res.ok) throw new Error("Failed to load this replay lap");
  return res.json();
}

type Scenario = {
  dataset_version: string;
  model_version: string;
  event_id: string;
  cutoff_lap: number;
  cutoff_time_ns: number | null;
  excluded_drivers: { driver_id: string }[];
  results: {
    driver_id: string;
    expected_finish_position: number;
    finish_position_distribution: { p10: number; p90: number };
  }[];
};

export type StrategyOptions = {
  driver: string;
  lap: number;
  loss: number;
  samples: number;
  seed: number;
  compound?: string;
  paceDelta?: number;
  degradation?: number;
  paceSigma?: number;
  offsets?: number[];
  profileDegradation?: number;
};

export async function compareScenario(
  snapshot: ReplaySnapshot,
  options: StrategyOptions,
  signal: AbortSignal,
  progress?: () => void,
) {
  const {
    driver,
    lap,
    loss,
    samples,
    seed,
    compound,
    paceDelta,
    degradation,
    paceSigma,
    profileDegradation,
  } = options;
  const effectiveLoss = options.offsets
    ? adjustedLoss(loss, options.offsets)
    : loss;
  async function run(stop: boolean): Promise<Scenario> {
    const response = await fetch(`${API_BASE}/simulate/s1`, {
      method: "POST",
      signal,
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        year: snapshot.year,
        event: snapshot.event,
        round_number: snapshot.round,
        lap: snapshot.lap,
        field_scope: "strict",
        seed,
        samples,
        pit_stops: stop
          ? [
              {
                driver_id: driver,
                lap,
                loss_s: effectiveLoss,
                ...(compound
                  ? {
                      compound,
                      pace_delta_s: paceDelta,
                      degradation_s_per_lap: degradation,
                    }
                  : {}),
              },
            ]
          : [],
        profile_adjustments:
          stop && (paceSigma !== undefined || profileDegradation !== undefined)
            ? {
                [driver]: {
                  ...(paceSigma !== undefined
                    ? { pace_sigma_s: paceSigma }
                    : {}),
                  ...(profileDegradation !== undefined
                    ? { degradation_s_per_lap: profileDegradation }
                    : {}),
                },
              }
            : {},
      } satisfies Schemas["S1SimulationRequest"]),
    });
    const body = await response.json();
    if (!response.ok)
      throw new Error(
        typeof body.detail === "string"
          ? body.detail
          : "Check the stop settings.",
      );
    if (
      body.dataset_version !== snapshot.dataset_version ||
      body.event_id !== snapshot.event_id ||
      body.cutoff_lap !== snapshot.lap
    )
      throw new Error("Replay changed. Reload this lap.");
    return body;
  }
  const baseline = await run(false);
  signal.throwIfAborted();
  progress?.();
  const trial = await run(true);
  if (!sameRun(baseline, trial))
    throw new Error("Scenario inputs changed. Retry this comparison.");
  const pair = [baseline, trial].map((value) => {
    const row = value.results.find((r) => r.driver_id === driver);
    if (!row) throw new Error("Choose a driver still in the simulation.");
    return row;
  });
  return {
    pair,
    effectiveLoss,
    version: baseline.model_version,
    excluded: baseline.excluded_drivers,
    samples,
    seed,
    dataset: baseline.dataset_version,
    cutoff: baseline.cutoff_time_ns,
    scenario: options,
  };
}

"use client";

import Guided from "./Guided";
import Link from "next/link";
import { useEffect, useMemo, useState } from "react";
import { getReplayRaces, getReplayState, predictEnsemble } from "@/lib/api";
import { formatDriverName } from "@/lib/predictionHelpers";
import type {
  EnsembleSummaryRow,
  ReplayRace,
  ReplaySnapshot,
} from "@/lib/predictionTypes";

const CHECKPOINT_LAPS = new Set([5, 10, 15, 20, 25]);

function seconds(value: number | null): string {
  return value === null ? "Unavailable" : `${value.toFixed(3)} s`;
}

function gap(value: number | null): string {
  return value === null
    ? "Unavailable"
    : value === 0
      ? "Leader"
      : `+${value.toFixed(3)} s`;
}

function replayDriverName(driverId: string): string {
  const normalized = driverId.toUpperCase();
  const knownName = formatDriverName(normalized);
  if (knownName !== normalized) return knownName;
  return driverId
    .split(/[_\s-]+/)
    .map((part) => (part ? `${part[0].toUpperCase()}${part.slice(1)}` : ""))
    .join(" ");
}

export default function ReplayPage() {
  const [races, setRaces] = useState<ReplayRace[]>([]);
  const [raceId, setRaceId] = useState("");
  const [lap, setLap] = useState(1);
  const [loadedSnapshot, setSnapshot] = useState<ReplaySnapshot | null>(null);
  const [snapshotError, setSnapshotError] = useState("");
  const [forecastRows, setForecastRows] = useState<EnsembleSummaryRow[]>([]);
  const [racesStatus, setRacesStatus] = useState<
    "loading" | "ready" | "unavailable"
  >("loading");
  const [loadedStatus, setStateStatus] = useState<
    "loading" | "ready" | "unavailable"
  >("loading");
  const [loadedForecastStatus, setForecastStatus] = useState<
    "loading" | "ready" | "unavailable"
  >("loading");
  const [speed, setSpeed] = useState(1);
  const [playing, setPlaying] = useState(false);

  const [snapshotKey, setSnapshotKey] = useState("");
  const [forecastKey, setForecastKey] = useState("");
  const currentKey = raceId + "/" + lap;
  const snapshot = snapshotKey === currentKey ? loadedSnapshot : null;
  const stateStatus = snapshotKey === currentKey ? loadedStatus : "loading";
  const forecastStatus =
    forecastKey === raceId ? loadedForecastStatus : "loading";

  const orderedRaces = useMemo(
    () => [...races].sort((a, b) => b.year - a.year || b.round - a.round),
    [races],
  );
  const selectedRace =
    orderedRaces.find((race) => race.event_id === raceId) ?? null;

  useEffect(() => {
    let active = true;
    getReplayRaces()
      .then(({ races: loaded }) => {
        if (!active) return;
        setRaces(loaded);
        const newestFirst = [...loaded].sort(
          (a, b) => b.year - a.year || b.round - a.round,
        );
        const initial =
          newestFirst.find((race) => race.default_lap !== null) ??
          newestFirst[0];
        if (initial) {
          setRaceId(initial.event_id);
          setLap(initial.default_lap ?? 1);
        }
        setRacesStatus("ready");
      })
      .catch(() => {
        if (active) setRacesStatus("unavailable");
      });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    if (!selectedRace) return;
    const controller = new AbortController();

    getReplayState(selectedRace, lap, controller.signal)
      .then((state) => {
        if (controller.signal.aborted) return;
        setSnapshotKey(currentKey);
        setSnapshot(state);
        setSnapshotError("");
        setStateStatus("ready");
      })
      .catch(() => {
        if (controller.signal.aborted) return;
        setSnapshotKey(currentKey);
        setPlaying(false);
        setSnapshot(null);
        setSnapshotError(
          "No complete timestamp-aligned snapshot is available for this lap. Try an earlier lap or another race.",
        );
        setStateStatus("unavailable");
      });
    return () => controller.abort();
  }, [selectedRace, lap, currentKey]);

  useEffect(() => {
    if (!selectedRace) return;
    let active = true;

    predictEnsemble(selectedRace.year, selectedRace.event)
      .then((result: { summary?: EnsembleSummaryRow[] }) => {
        if (!active) return;
        setForecastKey(selectedRace.event_id);
        setForecastRows(result.summary ?? []);
        setForecastStatus("ready");
      })
      .catch(() => {
        if (active) {
          setForecastKey(selectedRace.event_id);
          setForecastStatus("unavailable");
        }
      });
    return () => {
      active = false;
    };
  }, [selectedRace]);

  useEffect(() => {
    if (!playing || !selectedRace || !snapshot) return;
    const timer = window.setTimeout(() => {
      setLap(Math.min(lap + 1, selectedRace.max_lap));
      if (lap + 1 >= selectedRace.max_lap) setPlaying(false);
    }, 900 / speed);
    return () => window.clearTimeout(timer);
  }, [playing, selectedRace, lap, snapshot, speed]);

  useEffect(() => {
    function handleKeyDown(event: KeyboardEvent) {
      const target = event.target as HTMLElement | null;
      const tag = target?.tagName;
      if (
        tag === "INPUT" ||
        tag === "SELECT" ||
        tag === "BUTTON" ||
        target?.isContentEditable
      )
        return;
      if (
        event.code === "Space" &&
        selectedRace &&
        lap < selectedRace.max_lap &&
        stateStatus !== "unavailable"
      ) {
        event.preventDefault();
        setPlaying((value) => !value);
      } else if (event.key === "ArrowLeft") {
        event.preventDefault();
        setPlaying(false);
        setLap((value) => Math.max(1, value - 1));
      } else if (event.key === "ArrowRight" && selectedRace) {
        event.preventDefault();
        setPlaying(false);
        setLap((value) => Math.min(selectedRace.max_lap, value + 1));
      }
    }
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [selectedRace, lap, stateStatus]);

  const lapForecasts = forecastRows.filter((row) => row.lap === lap);

  return (
    <main className="min-h-screen bg-slate-950 px-4 py-8 text-white sm:px-6">
      <div className="mx-auto max-w-7xl">
        <header className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <p className="text-xs font-semibold uppercase tracking-[0.22em] text-cyan-300">
              F1 Intelligence
            </p>
            <h1 className="mt-2 text-3xl font-bold tracking-tight sm:text-4xl">
              Race Replay
            </h1>
            <p className="mt-2 max-w-2xl text-sm text-slate-300">
              Review race order, lap timing, tyre state and reported events at a
              selected lap.
            </p>
          </div>
          <Link
            href="/"
            className="rounded-xl border border-white/15 px-4 py-2 text-sm text-slate-200 hover:bg-white/10"
          >
            Back to predictions
          </Link>
        </header>

        <section
          aria-label="Replay controls"
          className="mt-8 grid gap-5 rounded-2xl border border-white/10 bg-slate-900 p-5 lg:grid-cols-[minmax(260px,1fr)_minmax(320px,1.4fr)]"
        >
          <label className="block text-sm font-medium text-slate-200">
            Completed race
            <select
              className="mt-2 w-full rounded-xl border border-white/15 bg-slate-950 px-3 py-3 text-white"
              value={raceId}
              onChange={(event) => {
                setRaceId(event.target.value);
                const selected = orderedRaces.find(
                  (race) => race.event_id === event.target.value,
                );
                setLap(selected?.default_lap ?? 1);
                setPlaying(false);
              }}
              disabled={racesStatus !== "ready"}
            >
              {orderedRaces.map((race) => (
                <option key={race.event_id} value={race.event_id}>
                  {race.year} · Round {race.round} · {race.event}
                </option>
              ))}
            </select>
          </label>

          <div>
            <div className="flex flex-wrap items-center justify-between gap-3">
              <label
                htmlFor="replay-lap"
                className="text-sm font-medium text-slate-200"
              >
                Lap <span aria-live="polite">{lap}</span>
                {selectedRace ? ` of ${selectedRace.max_lap}` : ""}
              </label>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  className="rounded-lg border border-white/15 px-3 py-2 text-sm disabled:opacity-40"
                  onClick={() => {
                    setPlaying(false);
                    setLap((value) => Math.max(1, value - 1));
                  }}
                  disabled={!selectedRace || lap <= 1}
                  aria-label="Previous lap"
                >
                  Previous
                </button>
                <button
                  type="button"
                  className="min-w-20 rounded-lg bg-cyan-300 px-3 py-2 text-sm font-semibold text-slate-950 disabled:opacity-40"
                  onClick={() => setPlaying((value) => !value)}
                  disabled={
                    !selectedRace ||
                    stateStatus === "unavailable" ||
                    lap >= (selectedRace?.max_lap ?? 1)
                  }
                  aria-label={playing ? "Pause replay" : "Play replay"}
                >
                  {playing ? "Pause" : "Play"}
                </button>
                <button
                  type="button"
                  className="rounded-lg border border-white/15 px-3 py-2 text-sm disabled:opacity-40"
                  onClick={() => {
                    setPlaying(false);
                    setLap((value) =>
                      Math.min(selectedRace?.max_lap ?? value, value + 1),
                    );
                  }}
                  disabled={!selectedRace || lap >= selectedRace.max_lap}
                  aria-label="Next lap"
                >
                  Next
                </button>
              </div>
            </div>
            <div className="mt-3 flex flex-wrap items-center gap-3 text-sm">
              <label>
                Playback speed
                <select
                  className="ml-2 rounded-lg border border-white/20 bg-slate-950 p-2"
                  value={speed}
                  onChange={(e) => setSpeed(Number(e.target.value))}
                >
                  {[0.5, 1, 2, 4].map((rate) => (
                    <option key={rate} value={rate}>
                      {rate}×
                    </option>
                  ))}
                </select>
              </label>
              <button
                type="button"
                disabled={!selectedRace}
                className="rounded-lg border border-white/15 px-3 py-2"
                aria-label="Restart replay"
                onClick={() => {
                  setPlaying(false);
                  setLap(selectedRace?.default_lap ?? 1);
                }}
              >
                Restart at lap {selectedRace?.default_lap ?? 1}
              </button>
            </div>
            <input
              id="replay-lap"
              className="mt-4 w-full accent-cyan-300"
              type="range"
              min={1}
              max={selectedRace?.max_lap ?? 1}
              step={1}
              value={Math.min(lap, selectedRace?.max_lap ?? 1)}
              onChange={(event) => {
                setPlaying(false);
                setLap(Number(event.target.value));
              }}
              disabled={!selectedRace}
              aria-label="Select replay lap"
            />
            <p className="mt-2 text-xs text-slate-400">
              Keyboard: Space to play or pause; left and right arrows to step
              laps.
            </p>
          </div>
        </section>

        {racesStatus === "loading" && (
          <p role="status" className="mt-6 text-slate-300">
            Loading installed races…
          </p>
        )}
        {racesStatus === "unavailable" && (
          <p
            role="alert"
            className="mt-6 rounded-xl border border-amber-300/30 bg-amber-300/10 p-4 text-amber-100"
          >
            Race replay data is unavailable. Install one compatible race
            lap-state dataset.
          </p>
        )}
        {stateStatus === "loading" && selectedRace && (
          <p role="status" className="mt-6 text-slate-300">
            Loading lap {lap}…
          </p>
        )}
        {stateStatus === "unavailable" && (
          <p
            role="alert"
            className="mt-6 rounded-xl border border-amber-300/30 bg-amber-300/10 p-4 text-amber-100"
          >
            {snapshotError || "This lap snapshot could not be loaded."}
          </p>
        )}

        {snapshot && (
          <>
            <div className="mt-6 flex flex-wrap items-center justify-between gap-3 rounded-xl border border-white/10 bg-slate-900/70 px-4 py-3 text-sm">
              <p className="font-semibold">
                {snapshot.event} · {snapshot.year} · Lap {snapshot.lap}
              </p>
              <p className="text-xs text-slate-400">
                Dataset {snapshot.dataset_version}
              </p>
            </div>

            {playing || snapshot.max_lap - lap < 2 ? (
              <p className="mt-4 text-sm text-slate-300">
                Pause replay with at least two laps remaining to explore
                Strategy Lab.
              </p>
            ) : (
              <Guided
                key={snapshot.event_id + "-" + snapshot.lap}
                snapshot={snapshot}
              />
            )}

            <div className="mt-5 grid gap-5 xl:grid-cols-[minmax(0,1.7fr)_minmax(280px,0.8fr)]">
              <section
                aria-labelledby="race-order-title"
                className="overflow-hidden rounded-2xl border border-white/10 bg-slate-900"
              >
                <div className="border-b border-white/10 p-5">
                  <h2 id="race-order-title" className="text-lg font-semibold">
                    Race order
                  </h2>
                  <p className="mt-1 text-xs text-slate-400">
                    Positions reflect each driver’s latest completed lap at or
                    before the selected lap. No circuit coordinates are
                    available in this dataset.
                  </p>
                </div>
                <div
                  className="divide-y divide-white/5"
                  role="list"
                  aria-label="Drivers in race order"
                >
                  {snapshot.drivers.map((driver, index) => (
                    <div
                      key={driver.driver_id}
                      role="listitem"
                      className="grid grid-cols-[2.5rem_minmax(0,1fr)_auto] items-center gap-3 px-4 py-3 sm:px-5"
                    >
                      <span className="flex h-9 w-9 items-center justify-center rounded-full bg-white/10 text-sm font-bold">
                        {driver.position ?? index + 1}
                      </span>
                      <div className="min-w-0">
                        <p className="truncate font-semibold">
                          {replayDriverName(driver.driver_id)}{" "}
                          <span className="font-normal text-slate-400">
                            {driver.driver_number === null
                              ? ""
                              : `#${driver.driver_number}`}
                          </span>
                        </p>
                        <p className="text-xs text-slate-400">
                          Completed lap {driver.completed_lap} ·{" "}
                          {gap(driver.gap_to_leader_s)}
                        </p>
                      </div>
                      <p className="text-right text-xs text-slate-300">
                        {driver.compound ?? "Tyre unavailable"}
                        {driver.tyre_age === null
                          ? ""
                          : ` · ${driver.tyre_age} laps`}
                      </p>
                    </div>
                  ))}
                </div>
              </section>

              <aside className="space-y-5">
                <section
                  aria-labelledby="forecast-title"
                  className="rounded-2xl border border-white/10 bg-slate-900 p-5"
                >
                  <h2 id="forecast-title" className="text-lg font-semibold">
                    Winner forecast
                  </h2>
                  {!CHECKPOINT_LAPS.has(lap) && (
                    <p className="mt-3 text-sm text-slate-300">
                      No compatible forecast is available at lap {lap}.
                      Installed v1 models support laps 5, 10, 15, 20 and 25.
                    </p>
                  )}
                  {CHECKPOINT_LAPS.has(lap) && forecastStatus === "loading" && (
                    <p role="status" className="mt-3 text-sm text-slate-300">
                      Checking compatible installed forecasts…
                    </p>
                  )}
                  {CHECKPOINT_LAPS.has(lap) &&
                    forecastStatus === "unavailable" && (
                      <p className="mt-3 text-sm text-slate-300">
                        Forecast unavailable. No compatible model artifacts are
                        installed.
                      </p>
                    )}
                  {CHECKPOINT_LAPS.has(lap) &&
                    forecastStatus === "ready" &&
                    lapForecasts.length === 0 && (
                      <p className="mt-3 text-sm text-slate-300">
                        No compatible model returned a forecast for this lap.
                      </p>
                    )}
                  {CHECKPOINT_LAPS.has(lap) && lapForecasts.length > 0 && (
                    <ul className="mt-3 space-y-2">
                      {lapForecasts.map((row) => (
                        <li
                          key={`${row.model}-${row.lap}`}
                          className="flex items-center justify-between gap-3 rounded-lg bg-slate-950/70 px-3 py-2 text-sm"
                        >
                          <span className="text-slate-300">{row.model}</span>
                          <span className="text-right">
                            <span className="block font-semibold">
                              {row.predicted_winner} ·{" "}
                              {(row.win_probability * 100).toFixed(1)}%
                            </span>
                            <span className="block text-[10px] text-slate-500">
                              {row.model_version ??
                                "Model artifact version unavailable"}
                            </span>
                          </span>
                        </li>
                      ))}
                    </ul>
                  )}
                  <p className="mt-3 text-[11px] text-slate-500">
                    Forecast source: currently installed v1 checkpoints only.
                    The unapproved B-004 research candidate is not used here.
                  </p>
                </section>

                <section
                  aria-labelledby="events-title"
                  className="rounded-2xl border border-white/10 bg-slate-900 p-5"
                >
                  <h2 id="events-title" className="text-lg font-semibold">
                    Race events
                  </h2>
                  {!snapshot.event_data_available && (
                    <p className="mt-3 text-sm text-slate-300">
                      Cutoff-safe event data is unavailable for this race.
                    </p>
                  )}
                  {snapshot.event_data_available &&
                    snapshot.events.length === 0 && (
                      <p className="mt-3 text-sm text-slate-300">
                        No events with a reported lap are available by lap {lap}
                        .
                      </p>
                    )}
                  {snapshot.events.length > 0 && (
                    <ul className="mt-3 space-y-3">
                      {snapshot.events.map((item, index) => (
                        <li
                          key={`${item.kind}-${item.lap}-${index}`}
                          className="border-l-2 border-cyan-300/60 pl-3"
                        >
                          <p className="text-xs uppercase tracking-wide text-cyan-200">
                            Lap {item.lap} · {item.kind.replace("_", " ")}
                          </p>
                          <p className="mt-1 text-sm text-slate-200">
                            {item.message ??
                              item.flag ??
                              item.status ??
                              "Reported event"}
                          </p>
                          <p className="mt-1 text-[11px] text-slate-500">
                            {item.source ?? "Source unavailable"} ·{" "}
                            {item.source_time_kind ?? "time basis unavailable"}
                          </p>
                        </li>
                      ))}
                    </ul>
                  )}
                </section>
              </aside>
            </div>

            <section
              aria-labelledby="timing-title"
              className="mt-5 overflow-hidden rounded-2xl border border-white/10 bg-slate-900"
            >
              <div className="border-b border-white/10 p-5">
                <h2 id="timing-title" className="text-lg font-semibold">
                  Timing and tyre state
                </h2>
                <p className="mt-1 text-xs text-slate-400">
                  Missing source values are shown as unavailable. Lap-line gaps
                  describe timing-line state.
                </p>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full min-w-[780px] text-left text-sm">
                  <thead className="bg-slate-950/50 text-xs uppercase tracking-wide text-slate-400">
                    <tr>
                      <th className="px-4 py-3">Pos</th>
                      <th className="px-4 py-3">Driver</th>
                      <th className="px-4 py-3">Lap</th>
                      <th className="px-4 py-3">Lap time</th>
                      <th className="px-4 py-3">Gap</th>
                      <th className="px-4 py-3">Ahead interval</th>
                      <th className="px-4 py-3">Tyre</th>
                      <th className="px-4 py-3">Pit stops</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-white/5">
                    {snapshot.drivers.map((driver, index) => (
                      <tr key={driver.driver_id}>
                        <td className="px-4 py-3">
                          {driver.position ?? index + 1}
                        </td>
                        <th scope="row" className="px-4 py-3 font-semibold">
                          {replayDriverName(driver.driver_id)}
                        </th>
                        <td className="px-4 py-3">{driver.completed_lap}</td>
                        <td className="px-4 py-3">
                          {seconds(driver.lap_time_s)}
                        </td>
                        <td className="px-4 py-3">
                          {gap(driver.gap_to_leader_s)}
                        </td>
                        <td className="px-4 py-3">
                          {seconds(driver.interval_to_ahead_s)}
                        </td>
                        <td className="px-4 py-3">
                          {driver.compound ?? "Unavailable"}
                          {driver.tyre_age === null
                            ? ""
                            : ` · age ${driver.tyre_age}`}
                        </td>
                        <td className="px-4 py-3">
                          {driver.pit_stops_to_lap ?? "Unavailable"}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          </>
        )}
      </div>
    </main>
  );
}

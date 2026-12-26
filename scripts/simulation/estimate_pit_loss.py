"""Diagnose historical incremental pit-time estimates without changing S1 defaults.

For each supported stop, estimate the time residual across the in-lap and
out-lap against clean laps from the surrounding old and new stints. This is a
proxy: it can include tyre warm-up, traffic and local pace changes, so the
result is not silently installed as a simulator pit-loss default.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LAP_STATE_PATH = PROJECT_ROOT / "data/versions/race-lap-state-v6-35a8f63cef1f8b03/lap_state.parquet"


def _clean(row: pd.Series) -> bool:
    return (
        _finite_or_none(row["lap_time"]) is not None
        and _is_green(row["track_status_code"])
        and (pd.isna(row["pit_stop_count_on_lap"]) or row["pit_stop_count_on_lap"] == 0)
    )


def _is_green(value: Any) -> bool:
    return pd.notna(value) and str(value).strip() == "1"


def estimate_stop_residuals(laps: pd.DataFrame) -> list[dict[str, Any]]:
    """Estimate pit-event residuals from lap history using a fixed local rule."""
    required = {
        "season", "round", "event_name", "driver_id", "lap_number", "lap_time",
        "stint_number", "track_status_code", "pit_stop_count_on_lap",
        "jolpica_stop_duration_s", "openf1_lane_duration_s",
    }
    if not required <= set(laps.columns):
        raise ValueError(f"lap table is missing columns: {sorted(required - set(laps.columns))}")
    if laps.duplicated(["season", "round", "driver_id", "lap_number"]).any():
        raise ValueError("lap table contains duplicate event/driver/lap keys")

    samples: list[dict[str, Any]] = []
    groups = laps.groupby(["season", "round", "event_name", "driver_id"], sort=False)
    for (season, round_number, event_name, driver_id), group in groups:
        rows = group.sort_values("lap_number").set_index("lap_number")
        for lap_number, in_lap in rows[rows["pit_stop_count_on_lap"].fillna(0) > 0].iterrows():
            lap = int(lap_number)
            if lap + 1 not in rows.index:
                continue
            out_lap = rows.loc[lap + 1]
            if not _is_green(in_lap["track_status_code"]) or not _is_green(out_lap["track_status_code"]):
                continue

            old_stint = in_lap["stint_number"]
            new_stint = out_lap["stint_number"]
            if pd.isna(old_stint) or pd.isna(new_stint) or old_stint == new_stint:
                continue

            old_laps = [
                rows.loc[index]
                for index in range(lap - 4, lap)
                if index in rows.index
                and rows.loc[index, "stint_number"] == old_stint
                and _clean(rows.loc[index])
            ]
            new_laps = [
                rows.loc[index]
                for index in range(lap + 2, lap + 7)
                if index in rows.index
                and rows.loc[index, "stint_number"] == new_stint
                and _clean(rows.loc[index])
            ]
            if len(old_laps) < 3 or len(new_laps) < 3:
                continue

            old_pace = float(np.median([float(row["lap_time"]) for row in old_laps]))
            new_pace = float(np.median([float(row["lap_time"]) for row in new_laps]))
            residual = float(in_lap["lap_time"] - old_pace + out_lap["lap_time"] - new_pace)
            if not math.isfinite(residual):
                continue
            samples.append({
                "season": int(season),
                "round": int(round_number),
                "event_id": f"{int(season)}-{int(round_number):02d}",
                "event_name": str(event_name),
                "driver_id": str(driver_id),
                "pit_lap": lap,
                "residual_estimate_s": residual,
                "jolpica_duration_s": _finite_or_none(in_lap["jolpica_stop_duration_s"]),
                "openf1_lane_duration_s": _finite_or_none(in_lap["openf1_lane_duration_s"]),
                "old_baseline_laps": len(old_laps),
                "new_baseline_laps": len(new_laps),
            })
    return samples


def _finite_or_none(value: Any) -> float | None:
    if pd.isna(value):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def summarize(samples: list[dict[str, Any]], start_year: int, end_year: int) -> dict[str, Any]:
    selected = [sample for sample in samples if start_year <= sample["season"] <= end_year]
    if not selected:
        return {"years": [start_year, end_year], "stops": 0}
    estimates = np.asarray([sample["residual_estimate_s"] for sample in selected], dtype=float)
    per_event: dict[str, list[float]] = {}
    for sample in selected:
        per_event.setdefault(sample["event_id"], []).append(sample["residual_estimate_s"])
    event_medians = np.asarray([np.median(values) for values in per_event.values()], dtype=float)
    return {
        "years": [start_year, end_year],
        "stops": len(selected),
        "events": len(per_event),
        "estimate_median_s": float(np.median(estimates)),
        "estimate_iqr_s": float(np.quantile(estimates, 0.75) - np.quantile(estimates, 0.25)),
        "estimate_p05_s": float(np.quantile(estimates, 0.05)),
        "estimate_p95_s": float(np.quantile(estimates, 0.95)),
        "nonpositive_estimates": int(np.sum(estimates <= 0)),
        "over_50s_estimates": int(np.sum(estimates > 50)),
        "event_median_min_s": float(event_medians.min()),
        "event_median_max_s": float(event_medians.max()),
        "event_median_std_s": float(event_medians.std(ddof=1)) if len(event_medians) > 1 else 0.0,
    }


def lane_comparison(samples: list[dict[str, Any]], start_year: int, end_year: int) -> dict[str, Any]:
    paired = [
        sample for sample in samples
        if start_year <= sample["season"] <= end_year
        and sample["openf1_lane_duration_s"] is not None
    ]
    if not paired:
        return {"years": [start_year, end_year], "paired_stops": 0}
    estimate = np.asarray([sample["residual_estimate_s"] for sample in paired], dtype=float)
    lane = np.asarray([sample["openf1_lane_duration_s"] for sample in paired], dtype=float)
    return {
        "years": [start_year, end_year],
        "paired_stops": len(paired),
        "median_estimate_minus_lane_s": float(np.median(estimate - lane)),
        "median_absolute_difference_s": float(np.median(np.abs(estimate - lane))),
        "pearson_correlation": float(np.corrcoef(estimate, lane)[0, 1]),
        "warning": "Lane duration is pit-lane occupancy, not an independent measurement of incremental race-time loss.",
    }


def run(train_start: int, train_end: int, eval_start: int, eval_end: int) -> dict[str, Any]:
    connection = duckdb.connect(database=":memory:")
    frame = connection.execute(
        """
        SELECT season, round, event_name, driver_id, lap_number, lap_time,
               stint_number, track_status_code, pit_stop_count_on_lap,
               jolpica_stop_duration_s, openf1_lane_duration_s
        FROM read_parquet(?)
        ORDER BY season, round, driver_id, lap_number
        """,
        [str(LAP_STATE_PATH)],
    ).fetchdf()
    connection.close()
    samples = estimate_stop_residuals(frame)
    return {
        "experiment": "c002-s1-pit-loss-diagnostic-v1",
        "method": "in-lap plus out-lap residual against median clean same-stint laps; at least three clean baselines on either side",
        "cutoff_note": "Training ranges use future observations within historical training races to estimate a prior. Evaluation race data is summarized separately; this is not an online cutoff feature.",
        "train": summarize(samples, train_start, train_end),
        "evaluation": summarize(samples, eval_start, eval_end),
        "evaluation_by_season": {
            str(year): summarize(samples, year, year)
            for year in range(eval_start, eval_end + 1)
        },
        "evaluation_lane_comparison": lane_comparison(samples, eval_start, eval_end),
        "other_seasons_diagnostic_only": summarize(samples, max(eval_end + 1, 2025), 2026),
        "all_samples": samples,
        "decision": "diagnostic only; do not use as a simulator default until a prospective pit-loss validation and sensitivity study passes",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-start", type=int, default=2019)
    parser.add_argument("--train-end", type=int, default=2022)
    parser.add_argument("--eval-start", type=int, default=2023)
    parser.add_argument("--eval-end", type=int, default=2024)
    args = parser.parse_args()
    result = run(args.train_start, args.train_end, args.eval_start, args.eval_end)
    output = PROJECT_ROOT / "data/experiments/c002/pit-loss-diagnostic-v1.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "all_samples"}, indent=2))


if __name__ == "__main__":
    main()

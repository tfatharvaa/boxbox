"""Evaluate a cutoff-only alternate-compound stop sensitivity for S1.

The predeclared rule pits drivers with tyre age >= 18 at lap 20+5, if paired
same-race compound data support the target compound adjustment. The target is
the alternative dry compound with the lowest paired fresh-pace delta. This is
a research sensitivity: unsupported drivers do not pit, and the policy does
not enforce the two-dry-compound rule or model warm-up, traffic, or strategy
interactions.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import duckdb
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from api.services.race_replay import _lap_dataset, get_replay_races, get_replay_state
from api.services.s1_simulation import (
    PitStop,
    SimulationInputError,
    _clean_laps,
    _driver_profile,
    _number_or_none,
    _robust_stint_fit,
    _stint_groups,
    simulate_replay_s1,
)
from scripts.simulation.evaluate_s1_pit_scenario import (
    RESULTS_PATH,
    score_prediction,
    summarize,
    training_pit_loss,
)

DRY_COMPOUNDS = {"SOFT", "MEDIUM", "HARD"}


def compound_stint_profiles(
    rows: list[dict[str, Any]], cutoff: int
) -> dict[str, dict[str, dict[str, float]]]:
    """Summarize each driver's supported dry-compound stints at the cutoff."""
    clean = _clean_laps(rows, cutoff)
    by_driver: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in clean:
        by_driver[str(row["driver_id"])].append(row)

    result: dict[str, dict[str, dict[str, float]]] = {}
    for driver_id, driver_rows in by_driver.items():
        by_compound: dict[str, list[dict[str, float]]] = defaultdict(list)
        for (stint, compound), stint_rows in _stint_groups(driver_rows).items():
            name = str(compound or "").upper()
            if name not in DRY_COMPOUNDS:
                continue
            fit = _robust_stint_fit(stint_rows)
            if fit is None:
                continue
            slope = float(np.clip(fit[0], 0.0, 0.15))
            first_lap = int(stint_rows[0]["lap_number"])
            fresh_paces = []
            for row in stint_rows:
                age = _number_or_none(row.get("tyre_age"))
                if age is None:
                    age = float(int(row["lap_number"]) - first_lap + 1)
                fresh_paces.append(float(row["lap_time"]) - slope * age)
            by_compound[name].append({
                "fresh_pace_s": float(np.median(fresh_paces)),
                "degradation_s_per_lap": slope,
                "stint_laps": float(len(stint_rows)),
            })
        if by_compound:
            result[driver_id] = {}
            for compound, stints in by_compound.items():
                result[driver_id][compound] = {
                    "fresh_pace_s": float(np.median([row["fresh_pace_s"] for row in stints])),
                    "degradation_s_per_lap": float(np.median([
                        row["degradation_s_per_lap"] for row in stints
                    ])),
                    "stint_count": float(len(stints)),
                    "clean_lap_count": float(sum(row["stint_laps"] for row in stints)),
                }
    return result


def build_alternate_compound_plan(
    profiles: list[dict[str, Any]],
    lap_rows: list[dict[str, Any]],
    *,
    cutoff: int,
    stop_lap: int,
    pit_loss_s: float,
    min_tyre_age: float = 18.0,
    min_paired_drivers: int = 3,
) -> tuple[dict[str, list[PitStop]], dict[str, dict[str, Any]]]:
    """Choose only cutoff-supported target compounds; leave unknowns untouched."""
    if min_paired_drivers < 3:
        raise ValueError("at least three paired drivers are required")
    compounds = compound_stint_profiles(lap_rows, cutoff)
    candidates = sorted({
        compound
        for driver_compounds in compounds.values()
        for compound in driver_compounds
    })
    plan: dict[str, list[PitStop]] = {}
    evidence: dict[str, dict[str, Any]] = {}

    for driver in profiles:
        driver_id = str(driver["driver_id"])
        age = _number_or_none(driver.get("tyre_age"))
        current = str(driver.get("compound") or "").upper()
        if age is None or age < min_tyre_age or current not in DRY_COMPOUNDS:
            continue
        if compounds.get(driver_id, {}).get(current) is None:
            continue

        supported = []
        for target in candidates:
            if target == current:
                continue
            paired = [
                driver_compounds[target]["fresh_pace_s"]
                - driver_compounds[current]["fresh_pace_s"]
                for driver_compounds in compounds.values()
                if current in driver_compounds and target in driver_compounds
            ]
            target_stints = [
                driver_compounds[target]
                for driver_compounds in compounds.values()
                if target in driver_compounds
            ]
            if len(paired) < min_paired_drivers or len(target_stints) < min_paired_drivers:
                continue
            pace_delta = float(np.median(paired))
            target_degradation = float(np.median([
                row["degradation_s_per_lap"] for row in target_stints
            ]))
            supported.append((pace_delta, target, target_degradation, len(paired)))

        if not supported:
            continue
        pace_delta, target, degradation, peer_count = min(
            supported, key=lambda item: (item[0], item[1])
        )
        plan[driver_id] = [PitStop(
            lap=stop_lap,
            loss_s=pit_loss_s,
            compound=target,
            pace_delta_s=pace_delta,
            degradation_s_per_lap=degradation,
        )]
        evidence[driver_id] = {
            "from_compound": current,
            "to_compound": target,
            "cutoff_tyre_age": age,
            "paired_driver_count": peer_count,
            "target_degradation_s_per_lap": degradation,
            "target_fresh_pace_delta_s": pace_delta,
        }
    return plan, evidence


def _cutoff_profiles(state: dict[str, Any], lap_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_driver: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in lap_rows:
        by_driver[str(row["driver_id"])].append(row)
    return [
        {**driver, **_driver_profile(by_driver.get(str(driver["driver_id"]), []), driver, lap_rows)}
        for driver in state["drivers"]
    ]


def evaluate(
    *,
    train_start: int = 2019,
    train_end: int = 2022,
    eval_start: int = 2023,
    eval_end: int = 2024,
    cutoff: int = 20,
    stop_after: int = 5,
    min_tyre_age: float = 18.0,
    min_paired_drivers: int = 3,
    samples: int = 1_000,
    seed: int = 20_241_220,
) -> dict[str, Any]:
    pit_loss, training_stops = training_pit_loss(train_start, train_end)
    lap_directory, lap_version = _lap_dataset()
    races = [
        race for race in get_replay_races()
        if eval_start <= race["year"] <= eval_end and race["max_lap"] > cutoff + stop_after
    ]
    connection = duckdb.connect(database=":memory:")
    baseline_rows: list[dict[str, Any]] = []
    scenario_rows: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    records: list[dict[str, Any]] = []
    for race in races:
        event_id = race["event_id"]
        round_number = int(race["round"])
        year = int(race["year"])
        race_seed = (seed + round_number) % (2**32)
        try:
            state = get_replay_state(year, race["event"], cutoff, round_number)
            frame = connection.execute(
                """SELECT driver_id, lap_number, lap_time, tyre_age, stint_number,
                          compound, pit_stop_count_on_lap, track_status_code
                   FROM read_parquet(?) WHERE event_id = ? AND lap_number <= ?
                   ORDER BY driver_id, lap_number""",
                [str(lap_directory / "lap_state.parquet"), event_id, cutoff],
            ).fetchdf()
            lap_rows = frame.to_dict("records")
            profiles = _cutoff_profiles(state, lap_rows)
            stop_lap = cutoff + stop_after
            plan, evidence = build_alternate_compound_plan(
                profiles,
                lap_rows,
                cutoff=cutoff,
                stop_lap=stop_lap,
                pit_loss_s=pit_loss,
                min_tyre_age=min_tyre_age,
                min_paired_drivers=min_paired_drivers,
            )
            baseline = simulate_replay_s1(
                year=year, event=race["event"], round_number=round_number,
                lap=cutoff, seed=race_seed, samples=samples,
            )
            active_drivers = {row["driver_id"] for row in baseline["results"]}
            plan = {driver: stops for driver, stops in plan.items() if driver in active_drivers}
            evidence = {driver: detail for driver, detail in evidence.items() if driver in active_drivers}
            intervention = simulate_replay_s1(
                year=year, event=race["event"], round_number=round_number,
                lap=cutoff, seed=race_seed, samples=samples, pit_plan=plan,
            )
        except (SimulationInputError, ValueError) as error:
            skipped.append({"event_id": event_id, "reason": str(error)})
            continue

        actual_frame = connection.execute(
            """SELECT driver_id, position FROM read_parquet(?)
               WHERE season = ? AND round = ? AND position IS NOT NULL""",
            [str(RESULTS_PATH), year, round_number],
        ).fetchdf()
        actual = {str(row.driver_id): int(row.position) for row in actual_frame.itertuples(index=False)}
        leader = min(
            state["drivers"],
            key=lambda row: row["position"] if row["position"] is not None else 10_000,
        )["driver_id"]
        try:
            base_score = score_prediction(baseline, actual, leader)
            strategy_score = score_prediction(intervention, actual, leader)
        except ValueError as error:
            skipped.append({"event_id": event_id, "reason": str(error)})
            continue
        baseline_rows.append(base_score)
        scenario_rows.append(strategy_score)
        records.append({
            "event_id": event_id,
            "season": year,
            "eligible_stop_drivers": len([
                profile for profile in profiles
                if _number_or_none(profile.get("tyre_age")) is not None
                and float(profile["tyre_age"]) >= min_tyre_age
            ]),
            "pit_plan": evidence,
            "no_stop": base_score,
            "alternate_compound_stop": strategy_score,
        })
    connection.close()

    by_season = {}
    for season in sorted({row["season"] for row in records}):
        subset = [row for row in records if row["season"] == season]
        by_season[str(season)] = {
            "eligible_races": len(subset),
            "no_stop": summarize([row["no_stop"] for row in subset], seed),
            "alternate_compound_stop": summarize([
                row["alternate_compound_stop"] for row in subset
            ], seed),
            "races_with_supported_stops": sum(bool(row["pit_plan"]) for row in subset),
            "supported_stop_drivers": sum(len(row["pit_plan"]) for row in subset),
        }
    return {
        "experiment": "c002-s1-alternate-compound-sensitivity-v1",
        "lap_state_dataset_version": lap_version,
        "training_years": [train_start, train_end],
        "evaluation_years": [eval_start, eval_end],
        "cutoff_lap": cutoff,
        "stop_lap": cutoff + stop_after,
        "samples": samples,
        "seed": seed,
        "model_version": "s1-linear-pace-tyre-v4-sigma-floor",
        "pit_loss_prior_s": pit_loss,
        "pit_loss_training_stops": training_stops,
        "min_tyre_age": min_tyre_age,
        "min_paired_drivers": min_paired_drivers,
        "metrics": {
            "available_races": len(races),
            "eligible_races": len(records),
            "skipped_races": len(skipped),
            "races_with_supported_stops": sum(bool(row["pit_plan"]) for row in records),
            "supported_stop_drivers": sum(len(row["pit_plan"]) for row in records),
            "no_stop": summarize(baseline_rows, seed),
            "alternate_compound_stop": summarize(scenario_rows, seed),
        },
        "evaluation_by_season": by_season,
        "race_records": records,
        "skipped": skipped,
        "limitations": [
            "The compound pace delta is the median cutoff-era within-driver fresh-pace difference among at least three paired same-race drivers; target degradation uses at least three observed target-compound stints.",
            "Drivers without supported alternate-compound adjustments do not pit, so strategy coverage is explicit and may select a non-representative subset.",
            "The policy is a sensitivity, not an optimized recommendation; it omits two-dry-compound compliance, warm-up, traffic, and retirement risk.",
            "2024 was used in prior B-004 validation and is not an untouched holdout.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-start", type=int, default=2019)
    parser.add_argument("--train-end", type=int, default=2022)
    parser.add_argument("--eval-start", type=int, default=2023)
    parser.add_argument("--eval-end", type=int, default=2024)
    parser.add_argument("--cutoff", type=int, default=20)
    parser.add_argument("--stop-after", type=int, default=5)
    parser.add_argument("--min-tyre-age", type=float, default=18.0)
    parser.add_argument("--min-paired-drivers", type=int, default=3)
    parser.add_argument("--samples", type=int, default=1_000)
    parser.add_argument("--seed", type=int, default=20_241_220)
    args = parser.parse_args()
    result = evaluate(
        train_start=args.train_start, train_end=args.train_end,
        eval_start=args.eval_start, eval_end=args.eval_end, cutoff=args.cutoff,
        stop_after=args.stop_after, min_tyre_age=args.min_tyre_age,
        min_paired_drivers=args.min_paired_drivers,
        samples=args.samples, seed=args.seed,
    )
    output = PROJECT_ROOT / "data/experiments/c002/s1-alternate-compound-v1.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key not in {"race_records", "skipped"}}, indent=2))


if __name__ == "__main__":
    main()

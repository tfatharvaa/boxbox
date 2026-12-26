"""Compare a cutoff-only one-stop scenario with no-stop and the lap leader.

The intervention is predeclared: at lap 20, drivers on tyres aged at least 18
laps pit on lap 25 and stay on the same compound. Pit loss is the median
historical in-lap/out-lap residual estimated only from the configured training
seasons. This controlled same-compound scenario isolates stop timing and tyre
age reset; it does not enforce the two-dry-compound rule or model tyre warm-up.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import duckdb
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from api.services.race_replay import get_replay_races, get_replay_state
from api.services.s1_simulation import PitStop, SimulationInputError, simulate_replay_s1
from scripts.simulation.estimate_pit_loss import estimate_stop_residuals

RESULTS_PATH = PROJECT_ROOT / "data/versions/race-parquet-v1-17deb502df59f2af/results.parquet"
LAP_STATE_PATH = PROJECT_ROOT / "data/versions/race-lap-state-v6-35a8f63cef1f8b03/lap_state.parquet"
BOOTSTRAP_DRAWS = 10_000


def training_pit_loss(train_start: int, train_end: int) -> tuple[float, int]:
    connection = duckdb.connect(database=":memory:")
    laps = connection.execute(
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
    samples = [
        sample["residual_estimate_s"]
        for sample in estimate_stop_residuals(laps)
        if train_start <= sample["season"] <= train_end
    ]
    if not samples:
        raise RuntimeError("training years contain no eligible historical pit-loss estimates")
    return float(np.median(np.asarray(samples, dtype=float))), len(samples)


def build_same_compound_plan(
    drivers: list[dict[str, Any]], *, stop_lap: int, pit_loss_s: float, min_tyre_age: float
) -> dict[str, list[PitStop]]:
    """Apply the frozen cutoff-only tyre-age rule; leave unknown ages untouched."""
    return {
        str(driver["driver_id"]): [PitStop(lap=stop_lap, loss_s=pit_loss_s)]
        for driver in drivers
        if driver.get("tyre_age") is not None and float(driver["tyre_age"]) >= min_tyre_age
    }


def score_prediction(prediction: dict[str, Any], actual: dict[str, int], leader: str) -> dict[str, Any]:
    scored = [row for row in prediction["results"] if row["driver_id"] in actual]
    if not scored or sum(actual[row["driver_id"]] == 1 for row in scored) != 1:
        raise ValueError("a unique classified winner is not represented in the simulated field")
    winner = next(driver for driver, position in actual.items() if position == 1)
    predicted_winner = max(scored, key=lambda row: row["win_probability"])["driver_id"]
    expected_order = sorted(scored, key=lambda row: (row["expected_finish_position"], row["driver_id"]))
    actual_top3 = {driver for driver, position in actual.items() if position <= 3}
    probabilities = np.asarray([row["win_probability"] for row in scored], dtype=float)
    targets = np.asarray([float(actual[row["driver_id"]] == 1) for row in scored])
    winner_probability = next(row["win_probability"] for row in scored if row["driver_id"] == winner)
    return {
        "predicted_winner": predicted_winner,
        "actual_winner": winner,
        "model_top1": predicted_winner == winner,
        "cutoff_leader": leader,
        "leader_top1": leader == winner,
        "top3_recall": len({row["driver_id"] for row in expected_order[:3]} & actual_top3) / max(1, len(actual_top3)),
        "winner_log_loss": -math.log(max(winner_probability, 1e-12)),
        "multiclass_brier": float(np.sum((probabilities - targets) ** 2)),
    }


def summarize(observations: list[dict[str, Any]], seed: int) -> dict[str, Any]:
    if not observations:
        return {"eligible_races": 0}
    model = np.asarray([row["model_top1"] for row in observations], dtype=float)
    leader = np.asarray([row["leader_top1"] for row in observations], dtype=float)
    delta = model - leader
    rng = np.random.default_rng(seed)
    bootstrap = rng.choice(delta, size=(BOOTSTRAP_DRAWS, len(delta)), replace=True).mean(axis=1)
    return {
        "eligible_races": len(observations),
        "model_top1_accuracy": float(model.mean()),
        "cutoff_leader_top1_accuracy": float(leader.mean()),
        "top1_difference_95pct_race_bootstrap": [
            float(np.quantile(bootstrap, 0.025)), float(np.quantile(bootstrap, 0.975))
        ],
        "top3_recall": float(np.mean([row["top3_recall"] for row in observations])),
        "winner_log_loss": float(np.mean([row["winner_log_loss"] for row in observations])),
        "multiclass_brier": float(np.mean([row["multiclass_brier"] for row in observations])),
    }


def evaluate(
    *, train_start: int, train_end: int, eval_start: int, eval_end: int,
    cutoff: int, stop_after: int, min_tyre_age: float, samples: int, seed: int,
) -> dict[str, Any]:
    pit_loss, train_stop_count = training_pit_loss(train_start, train_end)
    races = [
        race for race in get_replay_races()
        if eval_start <= race["year"] <= eval_end and race["max_lap"] > cutoff + stop_after
    ]
    connection = duckdb.connect(database=":memory:")
    no_stop: list[dict[str, Any]] = []
    strategy: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    race_records: list[dict[str, Any]] = []
    for race in races:
        race_seed = (seed + int(race["round"])) % (2**32)
        try:
            state = get_replay_state(int(race["year"]), race["event"], cutoff, int(race["round"]))
            stop_lap = cutoff + stop_after
            pit_plan = build_same_compound_plan(
                state["drivers"], stop_lap=stop_lap, pit_loss_s=pit_loss,
                min_tyre_age=min_tyre_age,
            )
            baseline = simulate_replay_s1(
                year=int(race["year"]), event=race["event"], round_number=int(race["round"]),
                lap=cutoff, seed=race_seed, samples=samples,
            )
            intervention = simulate_replay_s1(
                year=int(race["year"]), event=race["event"], round_number=int(race["round"]),
                lap=cutoff, seed=race_seed, samples=samples, pit_plan=pit_plan,
            )
        except SimulationInputError as error:
            skipped.append({"event_id": race["event_id"], "reason": str(error)})
            continue

        actual_frame = connection.execute(
            """
            SELECT driver_id, position FROM read_parquet(?)
            WHERE season = ? AND round = ? AND position IS NOT NULL
            """,
            [str(RESULTS_PATH), int(race["year"]), int(race["round"])],
        ).fetchdf()
        actual = {str(row.driver_id): int(row.position) for row in actual_frame.itertuples(index=False)}
        leader = min(
            state["drivers"],
            key=lambda row: row["position"] if row["position"] is not None else 10_000,
        )["driver_id"]
        try:
            base_score = score_prediction(baseline, actual, leader)
            policy_score = score_prediction(intervention, actual, leader)
        except ValueError as error:
            skipped.append({"event_id": race["event_id"], "reason": str(error)})
            continue
        no_stop.append(base_score)
        strategy.append(policy_score)
        race_records.append({
            "event_id": race["event_id"],
            "season": int(race["year"]),
            "pit_drivers": sorted(pit_plan),
            "no_stop": base_score,
            "same_compound_stop": policy_score,
        })
    connection.close()
    by_season = {}
    for season in sorted({int(row["season"]) for row in race_records}):
        subset = [row for row in race_records if row["season"] == season]
        by_season[str(season)] = {
            "eligible_races": len(subset),
            "no_stop": summarize([row["no_stop"] for row in subset], seed),
            "same_compound_stop": summarize([row["same_compound_stop"] for row in subset], seed),
        }
    return {
        "experiment": "c002-s1-cutoff-pit-scenario-v1",
        "training_years": [train_start, train_end],
        "evaluation_years": [eval_start, eval_end],
        "cutoff_lap": cutoff,
        "samples": samples,
        "seed": seed,
        "model_version": "s1-linear-pace-tyre-v4-sigma-floor",
        "pit_loss_prior_s": pit_loss,
        "pit_loss_training_stops": train_stop_count,
        "policy": {
            "rule": f"At cutoff, if tyre age >= {min_tyre_age:g}, pit at lap {cutoff + stop_after}; otherwise no stop.",
            "compound": "retain each driver's cutoff compound; reset tyre age using the S1 same-compound stop behavior",
            "uses_common_random_numbers": True,
        },
        "metrics": {
            "no_stop": summarize(no_stop, seed),
            "same_compound_stop": summarize(strategy, seed),
        },
        "evaluation_by_season": by_season,
        "race_records": race_records,
        "skipped": skipped,
        "limitations": [
            "The pit rule and tyre-age threshold are a fixed sensitivity scenario, not a tuned strategy recommendation.",
            "The same-compound intervention isolates pit timing and tyre-age reset; it does not enforce F1's two-dry-compound rule or model warm-up, traffic, or retirement risk.",
            "2024 was used in earlier B-004 validation, so the evaluation window is diagnostic rather than an untouched holdout.",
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
    parser.add_argument("--samples", type=int, default=300)
    parser.add_argument("--seed", type=int, default=20_241_220)
    args = parser.parse_args()
    result = evaluate(
        train_start=args.train_start, train_end=args.train_end,
        eval_start=args.eval_start, eval_end=args.eval_end, cutoff=args.cutoff,
        stop_after=args.stop_after, min_tyre_age=args.min_tyre_age,
        samples=args.samples, seed=args.seed,
    )
    output = PROJECT_ROOT / "data/experiments/c002/s1-pit-scenario-v1.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key not in {"race_records", "skipped"}}, indent=2))


if __name__ == "__main__":
    main()

"""Evaluate an S1 no-further-stop continuation at a fixed cutoff.

The observed final result is read only for scoring after each simulation. It is
never passed into the simulator. Output is written under ignored data/.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import duckdb
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from api.services.race_replay import get_replay_races, get_replay_state
from api.services.s1_simulation import SimulationInputError, simulate_replay_s1

LAP_STATE_VERSION = "race-lap-state-v6-"
RESULTS_PATH = PROJECT_ROOT / "data/versions/race-parquet-v1-17deb502df59f2af/results.parquet"
BOOTSTRAP_DRAWS = 10_000


def evaluate(
    year: int,
    cutoff: int,
    samples: int,
    seed: int,
    stale_state_policy: str = "reject",
) -> dict[str, object]:
    races = [
        race for race in get_replay_races()
        if race["year"] == year and race["max_lap"] > cutoff
    ]
    connection = duckdb.connect(database=":memory:")
    observations = []
    skipped = []
    for race in races:
        race_seed = (seed + int(race["round"])) % (2**32)
        try:
            prediction = simulate_replay_s1(
                year=year,
                event=race["event"],
                round_number=race["round"],
                lap=cutoff,
                seed=race_seed,
                samples=samples,
                stale_state_policy=stale_state_policy,
            )
        except SimulationInputError as error:
            skipped.append({"event_id": race["event_id"], "reason": str(error)})
            continue
        actual_frame = connection.execute(
            """
            SELECT driver_id, position
            FROM read_parquet(?)
            WHERE season = ? AND round = ? AND position IS NOT NULL
            """,
            [str(RESULTS_PATH), year, race["round"]],
        ).fetchdf()
        actual = {
            str(row.driver_id): int(row.position)
            for row in actual_frame.itertuples(index=False)
        }
        predictions = prediction["results"]
        scored = [row for row in predictions if row["driver_id"] in actual]
        if not scored or sum(actual[row["driver_id"]] == 1 for row in scored) != 1:
            skipped.append({
                "event_id": race["event_id"],
                "reason": "a unique classified winner is not represented in the simulated field",
            })
            continue
        winner = next(row["driver_id"] for row in scored if actual[row["driver_id"]] == 1)
        predicted_winner = max(scored, key=lambda row: row["win_probability"])["driver_id"]
        projected_order = sorted(
            scored, key=lambda row: (row["expected_finish_position"], row["driver_id"])
        )
        actual_top_three = {driver for driver, position in actual.items() if position <= 3}
        state = get_replay_state(year, race["event"], cutoff, race["round"])
        cutoff_leader = min(
            state["drivers"],
            key=lambda row: row["position"] if row["position"] is not None else 10_000,
        )["driver_id"]
        probabilities = np.asarray([row["win_probability"] for row in scored], dtype=float)
        targets = np.asarray([float(actual[row["driver_id"]] == 1) for row in scored])
        winner_probability = next(
            row["win_probability"] for row in scored if row["driver_id"] == winner
        )
        observations.append({
            "event_id": race["event_id"],
            "predicted_winner": predicted_winner,
            "actual_winner": winner,
            "model_top1": predicted_winner == winner,
            "cutoff_leader": cutoff_leader,
            "leader_top1": cutoff_leader == winner,
            "top3_recall": len(
                {row["driver_id"] for row in projected_order[:3]} & actual_top_three
            ) / max(1, len(actual_top_three)),
            "winner_log_loss": -math.log(max(winner_probability, 1e-12)),
            "multiclass_brier": float(np.sum((probabilities - targets) ** 2)),
            "excluded_drivers": prediction.get("excluded_drivers", []),
        })
    connection.close()
    if not observations:
        raise RuntimeError("no races had enough cutoff-only profile coverage")
    model_hits = np.asarray([row["model_top1"] for row in observations], dtype=float)
    leader_hits = np.asarray([row["leader_top1"] for row in observations], dtype=float)
    differences = model_hits - leader_hits
    rng = np.random.default_rng(seed)
    bootstrap = rng.choice(
        differences,
        size=(BOOTSTRAP_DRAWS, len(differences)),
        replace=True,
    ).mean(axis=1)
    metrics = {
        "eligible_races": len(observations),
        "available_races": len(races),
        "skipped_races": len(skipped),
        "model_top1_accuracy": float(model_hits.mean()),
        "cutoff_leader_top1_accuracy": float(leader_hits.mean()),
        "top1_difference_95pct_race_bootstrap": [
            float(np.quantile(bootstrap, 0.025)),
            float(np.quantile(bootstrap, 0.975)),
        ],
        "top3_recall": float(np.mean([row["top3_recall"] for row in observations])),
        "winner_log_loss": float(np.mean([row["winner_log_loss"] for row in observations])),
        "multiclass_brier": float(np.mean([row["multiclass_brier"] for row in observations])),
    }
    return {
        "experiment": "c002-s1-no-further-stop",
        "year": year,
        "cutoff_lap": cutoff,
        "samples": samples,
        "seed": seed,
        "lap_state_dataset_version": LAP_STATE_VERSION,
        "results_dataset": RESULTS_PATH.parent.name,
        "model_version": (
            "s1-linear-pace-tyre-v4-sigma-floor-stale-sensitivity"
            if stale_state_policy == "infer_nonfinisher"
            else "s1-linear-pace-tyre-v4-sigma-floor"
        ),
        "stale_state_policy": stale_state_policy,
        "scenario": "No future pit stops; all drivers at cutoff continue.",
        "metrics": metrics,
        "races": observations,
        "skipped": skipped,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--year", type=int, default=2024)
    parser.add_argument("--cutoff", type=int, default=20)
    parser.add_argument("--samples", type=int, default=1_000)
    parser.add_argument("--seed", type=int, default=20_241_220)
    parser.add_argument(
        "--stale-state-policy",
        choices=("reject", "infer_nonfinisher"),
        default="reject",
        help="The inferred policy is a research sensitivity and is not used by the API.",
    )
    args = parser.parse_args()
    result = evaluate(args.year, args.cutoff, args.samples, args.seed, args.stale_state_policy)
    if args.stale_state_policy == "infer_nonfinisher":
        output_name = f"s1-validation-{args.year}-stale-sensitivity-v1.json"
    else:
        output_name = f"s1-validation-{args.year}-v1.json"
    output = PROJECT_ROOT / "data/experiments/c002" / output_name
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({
        "output": str(output),
        "stale_state_policy": result["stale_state_policy"],
        "metrics": result["metrics"],
        "excluded_driver_count": sum(len(row["excluded_drivers"]) for row in result["races"]),
    }, indent=2))


if __name__ == "__main__":
    main()

"""Fit and chronologically evaluate an exploratory S1 win-probability temperature.

Predictions use cutoff-only replay data. Final race results are opened separately
for scoring; they are never passed to the simulator or calibration features.
Artifacts are written under ignored data/.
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

from api.services.race_replay import get_replay_races
from api.services.s1_simulation import SimulationInputError, simulate_replay_s1

RESULTS_PATH = PROJECT_ROOT / "data/versions/race-parquet-v1-17deb502df59f2af/results.parquet"
TEMPERATURE_GRID = np.arange(0.5, 24.0001, 0.05)


def collect_predictions(
    years: range,
    *,
    cutoff: int,
    samples: int,
    seed: int,
) -> tuple[list[dict[str, object]], list[dict[str, str]]]:
    races = [
        race for race in get_replay_races()
        if race["year"] in years and race["max_lap"] > cutoff
    ]
    connection = duckdb.connect(database=":memory:")
    records: list[dict[str, object]] = []
    skipped: list[dict[str, str]] = []
    for race in races:
        race_seed = (seed + int(race["round"])) % (2**32)
        try:
            prediction = simulate_replay_s1(
                year=int(race["year"]),
                event=str(race["event"]),
                round_number=int(race["round"]),
                lap=cutoff,
                seed=race_seed,
                samples=samples,
            )
        except SimulationInputError as error:
            skipped.append({"event_id": str(race["event_id"]), "reason": str(error)})
            continue
        actual_frame = connection.execute(
            """
            SELECT driver_id, position
            FROM read_parquet(?)
            WHERE season = ? AND round = ? AND position IS NOT NULL
            """,
            [str(RESULTS_PATH), int(race["year"]), int(race["round"])],
        ).fetchdf()
        actual = {
            str(row.driver_id): int(row.position)
            for row in actual_frame.itertuples(index=False)
        }
        driver_ids = [row["driver_id"] for row in prediction["results"]]
        positions = [
            row["win_probability"] for row in prediction["results"]
        ]
        selected = [
            (driver_id, probability)
            for driver_id, probability in zip(driver_ids, positions)
            if driver_id in actual
        ]
        winners = [driver_id for driver_id, position in actual.items() if position == 1]
        if len(winners) != 1 or sum(driver_id == winners[0] for driver_id, _ in selected) != 1:
            skipped.append({
                "event_id": str(race["event_id"]),
                "reason": "a unique classified winner is not represented in the simulation field",
            })
            continue
        probability_vector = np.asarray([probability for _, probability in selected], dtype=float)
        target = np.asarray([float(actual[driver_id] == 1) for driver_id, _ in selected])
        records.append({
            "event_id": str(race["event_id"]),
            "season": int(race["year"]),
            "probabilities": probability_vector.tolist(),
            "target": target.tolist(),
        })
    connection.close()
    return records, skipped


def score_temperature(records: list[dict[str, object]], temperature: float) -> dict[str, float]:
    log_losses = []
    brier_scores = []
    for record in records:
        raw = np.asarray(record["probabilities"], dtype=float)
        target = np.asarray(record["target"], dtype=float)
        logits = np.log(np.maximum(raw, 1e-12)) / temperature
        scores = np.exp(logits - logits.max())
        probabilities = scores / scores.sum()
        winner_probability = float(probabilities[target == 1][0])
        log_losses.append(-math.log(max(winner_probability, 1e-12)))
        brier_scores.append(float(np.sum((probabilities - target) ** 2)))
    return {
        "races": len(records),
        "winner_log_loss": float(np.mean(log_losses)) if log_losses else float("nan"),
        "multiclass_brier": float(np.mean(brier_scores)) if brier_scores else float("nan"),
    }


def calibrate(
    *,
    train_years: range,
    evaluation_years: range,
    cutoff: int,
    samples: int,
    seed: int,
) -> dict[str, object]:
    train, train_skipped = collect_predictions(
        train_years, cutoff=cutoff, samples=samples, seed=seed
    )
    evaluation, evaluation_skipped = collect_predictions(
        evaluation_years, cutoff=cutoff, samples=samples, seed=seed
    )
    if not train or not evaluation:
        raise RuntimeError("training and evaluation sets both need eligible races")
    temperature = float(min(
        TEMPERATURE_GRID,
        key=lambda candidate: score_temperature(train, float(candidate))["winner_log_loss"],
    ))
    train_raw = score_temperature(train, 1.0)
    train_calibrated = score_temperature(train, temperature)
    evaluation_raw = score_temperature(evaluation, 1.0)
    evaluation_calibrated = score_temperature(evaluation, temperature)
    evaluation_by_season = {}
    for season in sorted({int(record["season"]) for record in evaluation}):
        season_records = [record for record in evaluation if int(record["season"]) == season]
        evaluation_by_season[str(season)] = {
            "raw": score_temperature(season_records, 1.0),
            "calibrated": score_temperature(season_records, temperature),
        }
    return {
        "experiment": "c002-s1-probability-temperature",
        "cutoff_lap": cutoff,
        "samples": samples,
        "seed": seed,
        "model_version": "s1-linear-pace-tyre-v4-sigma-floor",
        "training_years": [train_years.start, train_years.stop - 1],
        "evaluation_years": [evaluation_years.start, evaluation_years.stop - 1],
        "temperature": temperature,
        "train_raw": train_raw,
        "train_calibrated": train_calibrated,
        "evaluation_raw": evaluation_raw,
        "evaluation_calibrated": evaluation_calibrated,
        "evaluation_by_season": evaluation_by_season,
        "train_skipped": train_skipped,
        "evaluation_skipped": evaluation_skipped,
        "note": "Exploratory scalar calibration only. Do not adopt when proper scores disagree or the historical samples are insufficient.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-start", type=int, default=2019)
    parser.add_argument("--train-end", type=int, default=2022)
    parser.add_argument("--eval-start", type=int, default=2023)
    parser.add_argument("--eval-end", type=int, default=2024)
    parser.add_argument("--cutoff", type=int, default=20)
    parser.add_argument("--samples", type=int, default=300)
    parser.add_argument("--seed", type=int, default=20_241_220)
    args = parser.parse_args()
    result = calibrate(
        train_years=range(args.train_start, args.train_end + 1),
        evaluation_years=range(args.eval_start, args.eval_end + 1),
        cutoff=args.cutoff,
        samples=args.samples,
        seed=args.seed,
    )
    output = PROJECT_ROOT / "data/experiments/c002/s1-calibration-v2.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({
        "output": str(output),
        "temperature": result["temperature"],
        "train_raw": result["train_raw"],
        "train_calibrated": result["train_calibrated"],
        "evaluation_raw": result["evaluation_raw"],
        "evaluation_calibrated": result["evaluation_calibrated"],
        "evaluation_by_season": result["evaluation_by_season"],
    }, indent=2))


if __name__ == "__main__":
    main()

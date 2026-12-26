"""Audit whether the cutoff stale-state guard marks retrospective non-finishers.

Final results and final lap coverage define the retrospective label only. They
are never passed into replay or used to construct cutoff-state features.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import duckdb
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from api.services.race_replay import get_replay_races, get_replay_state

LAP_STATE_PATH = PROJECT_ROOT / "data/versions/race-lap-state-v6-35a8f63cef1f8b03/lap_state.parquet"
RESULTS_PATH = PROJECT_ROOT / "data/versions/race-parquet-v1-17deb502df59f2af/results.parquet"


def _confusion(rows: list[dict[str, Any]]) -> dict[str, int]:
    tp = fp = tn = fn = 0
    for row in rows:
        predicted = bool(row["stale_guard"])
        actual = bool(row["retrospective_nonfinisher_proxy"])
        if predicted and actual:
            tp += 1
        elif predicted:
            fp += 1
        elif actual:
            fn += 1
        else:
            tn += 1
    return {"true_positive": tp, "false_positive": fp, "true_negative": tn, "false_negative": fn}


def _metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    counts = _confusion(rows)
    tp, fp, tn, fn = (counts[name] for name in (
        "true_positive", "false_positive", "true_negative", "false_negative"
    ))
    return {
        **counts,
        "rows": len(rows),
        "stale_guard_rows": tp + fp,
        "retrospective_nonfinisher_proxy_rows": tp + fn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "specificity": tn / (tn + fp) if tn + fp else None,
    }


def _race_bootstrap_intervals(
    rows: list[dict[str, Any]], *, draws: int, seed: int
) -> dict[str, list[float] | None]:
    by_race: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_race[row["event_id"]].append(row)
    race_rows = list(by_race.values())
    if not race_rows:
        return {"precision_95pct_race_bootstrap": None, "recall_95pct_race_bootstrap": None}
    rng = np.random.default_rng(seed)
    precision: list[float] = []
    recall: list[float] = []
    for _ in range(draws):
        sample = rng.integers(0, len(race_rows), size=len(race_rows))
        sampled_rows = [row for index in sample for row in race_rows[int(index)]]
        metrics = _metrics(sampled_rows)
        if metrics["precision"] is not None:
            precision.append(float(metrics["precision"]))
        if metrics["recall"] is not None:
            recall.append(float(metrics["recall"]))
    def interval(values: list[float]) -> list[float] | None:
        if not values:
            return None
        return [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))]
    return {
        "precision_95pct_race_bootstrap": interval(precision),
        "recall_95pct_race_bootstrap": interval(recall),
    }


def audit(
    *,
    cutoff: int,
    train_years: range,
    evaluation_years: range,
    seed: int,
    bootstrap_draws: int = 5_000,
) -> dict[str, Any]:
    connection = duckdb.connect(database=":memory:")
    final_laps = connection.execute(
        """
        SELECT season, round, driver_id, max(lap_number) AS final_recorded_lap
        FROM read_parquet(?)
        GROUP BY season, round, driver_id
        """,
        [str(LAP_STATE_PATH)],
    ).fetchdf()
    final_results = connection.execute(
        """
        SELECT season, round, driver_id, classified_position
        FROM read_parquet(?)
        """,
        [str(RESULTS_PATH)],
    ).fetchdf()
    outcomes = final_results.merge(
        final_laps,
        on=["season", "round", "driver_id"],
        how="left",
        validate="one_to_one",
    )
    outcome_by_driver = {
        (int(row.season), int(row.round), str(row.driver_id)): row
        for row in outcomes.itertuples(index=False)
    }
    rows: list[dict[str, Any]] = []
    for race in get_replay_races():
        year = int(race["year"])
        if year not in train_years and year not in evaluation_years:
            continue
        if int(race["max_lap"]) <= cutoff:
            continue
        try:
            snapshot = get_replay_state(year, race["event"], cutoff, race["round"])
        except (ValueError, RuntimeError):
            continue
        for driver in snapshot["drivers"]:
            outcome = outcome_by_driver.get((year, int(race["round"]), str(driver["driver_id"])))
            if outcome is None or not math.isfinite(float(outcome.final_recorded_lap)):
                continue
            classified = str(outcome.classified_position).strip().lower()
            # Retrospective proxy only: final non-classification and no lap row
            # after cutoff. Do not use this label in replay or prediction.
            nonfinisher_proxy = classified == "f" and int(outcome.final_recorded_lap) < cutoff
            completed_lap = int(driver["completed_lap"])
            laps_behind = driver.get("laps_behind_leader")
            stale_guard = (
                laps_behind is None
                or cutoff - completed_lap > int(laps_behind)
            )
            rows.append({
                "event_id": race["event_id"],
                "season": year,
                "round": int(race["round"]),
                "driver_id": str(driver["driver_id"]),
                "completed_lap_at_cutoff": completed_lap,
                "laps_behind_at_cutoff": laps_behind,
                "stale_guard": stale_guard,
                "retrospective_nonfinisher_proxy": nonfinisher_proxy,
                "final_recorded_lap_label_only": int(outcome.final_recorded_lap),
                "final_classified_position_label_only": classified,
            })
    connection.close()

    train_rows = [row for row in rows if row["season"] in train_years]
    eval_rows = [row for row in rows if row["season"] in evaluation_years]
    by_season = {
        str(year): _metrics([row for row in rows if row["season"] == year])
        for year in sorted(set(row["season"] for row in rows))
    }
    return {
        "experiment": "c002-s1-stale-state-retrospective-audit-v1",
        "cutoff_lap": cutoff,
        "feature_rule": "stale if reported laps behind is absent or cutoff minus completed lap exceeds reported laps behind",
        "retrospective_label": "final classified_position is f and final recorded lap is before cutoff; label only, never a feature",
        "training_years": [train_years.start, train_years.stop - 1],
        "evaluation_years": [evaluation_years.start, evaluation_years.stop - 1],
        "datasets": {
            "lap_state": "race-lap-state-v6-35a8f63cef1f8b03",
            "results": "race-parquet-v1-17deb502df59f2af",
        },
        "training_metrics": _metrics(train_rows),
        "evaluation_metrics": _metrics(eval_rows),
        "evaluation_95pct_race_bootstrap": _race_bootstrap_intervals(
            eval_rows, draws=bootstrap_draws, seed=seed
        ),
        "by_season": by_season,
        "limitations": [
            "Final classification and final lap coverage are retrospective labels and must never enter cutoff features.",
            "The label proxy may include a retirement during the cutoff lap; it is not a precise retirement timestamp.",
            "The stale guard is being audited, not adopted as a retirement classifier; source timing gaps remain possible.",
            "2024 was used in earlier B-004 validation; this is not an untouched cross-project holdout.",
        ],
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cutoff", type=int, default=20)
    parser.add_argument("--train-start", type=int, default=2019)
    parser.add_argument("--train-end", type=int, default=2022)
    parser.add_argument("--eval-start", type=int, default=2023)
    parser.add_argument("--eval-end", type=int, default=2024)
    parser.add_argument("--seed", type=int, default=20241221)
    parser.add_argument("--bootstrap-draws", type=int, default=5_000)
    parser.add_argument("--output", type=Path, default=Path("data/experiments/c002/s1-stale-state-audit-v1.json"))
    args = parser.parse_args()
    result = audit(
        cutoff=args.cutoff,
        train_years=range(args.train_start, args.train_end + 1),
        evaluation_years=range(args.eval_start, args.eval_end + 1),
        seed=args.seed,
        bootstrap_draws=args.bootstrap_draws,
    )
    output = args.output if args.output.is_absolute() else PROJECT_ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({
        "output": str(output),
        "training_metrics": result["training_metrics"],
        "evaluation_metrics": result["evaluation_metrics"],
        "evaluation_95pct_race_bootstrap": result["evaluation_95pct_race_bootstrap"],
        "by_season": result["by_season"],
    }, indent=2))


if __name__ == "__main__":
    main()

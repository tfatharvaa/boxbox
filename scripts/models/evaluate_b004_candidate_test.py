"""Run the locked, one-time B-004 final candidate comparison.

The selected B-004 logistic strategy candidate is calibrated on 2023 and
compared with saved B-003 logistic models on 2025–2026 only. No tuning occurs
in this script. Dataset and result artifacts are written under ignored data/.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.models.evaluate_b004_models import (
    ABLATIONS,
    fit_platt_calibrator,
    make_models,
    raw_binary_logits,
)

SEED = 42
BOOTSTRAP_DRAWS = 10_000
CUTOFFS = (5, 10, 15, 20, 25)
FEATURES = ABLATIONS["strategy_adds_tyres_pits"]
B004_FEATURES = Path("data/experiments/b004/features.parquet")
B004_MANIFEST = Path("data/experiments/b004/features.manifest.json")
B003_VERSION = Path("data/versions/race-parquet-v1-17deb502df59f2af")
B003_MODELS = Path("data/experiments/b003/models")
OUTPUT = Path("data/experiments/b004/candidate-test.json")


def add_event_id(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result["event_id"] = [
        f"{int(year)}-{int(round_number):02d}"
        for year, round_number in zip(result["season"], result["round"])
    ]
    return result


def load_filtered(path: Path, season: int, cutoff: int | None = None) -> pd.DataFrame:
    filters: list[tuple[str, str, object]] = [("season", "==", season)]
    if cutoff is not None:
        filters.append(("cutoff_lap", "==", cutoff))
    return pd.read_parquet(path, filters=filters)


def race_scores(frame: pd.DataFrame, probabilities: np.ndarray) -> pd.DataFrame:
    data = frame[["event_id", "target_winner", "position_at_cutoff"]].copy()
    data["score"] = np.asarray(probabilities, dtype=float)
    rows: list[dict[str, object]] = []
    for event_id, group in data.groupby("event_id", sort=True):
        target = group["target_winner"].astype(bool).to_numpy()
        if target.sum() != 1:
            continue
        scores = np.clip(group["score"].to_numpy(), 1e-12, None)
        scores /= scores.sum()
        order = np.argsort(-scores)
        position = pd.to_numeric(group["position_at_cutoff"], errors="coerce").to_numpy()
        leader_index = int(np.nanargmin(np.where(np.isfinite(position), position, np.inf)))
        rows.append({
            "event_id": event_id,
            "log_loss": float(-np.log(scores[target][0])),
            "multiclass_brier": float(np.square(scores - target.astype(float)).sum()),
            "top1_accuracy": float(target[order[0]]),
            "top3_accuracy": float(target[order[:3]].any()),
            "confidence": float(scores[order[0]]),
            "confidence_correct": float(target[order[0]]),
            "leader_baseline_top1": float(target[leader_index]),
        })
    return pd.DataFrame(rows)


def ece_10bin(frame: pd.DataFrame) -> float:
    if frame.empty:
        return float("nan")
    value = 0.0
    edges = np.linspace(0, 1, 11)
    for lower, upper in zip(edges[:-1], edges[1:]):
        mask = (frame.confidence >= lower) & (
            (frame.confidence < upper) if upper < 1 else (frame.confidence <= upper)
        )
        if mask.any():
            value += float(mask.mean() * abs(
                frame.loc[mask, "confidence"].mean()
                - frame.loc[mask, "confidence_correct"].mean()
            ))
    return value


def paired_summary(candidate: pd.DataFrame, incumbent: pd.DataFrame) -> dict[str, object]:
    joined = candidate.merge(
        incumbent, on=["event_id", "cutoff_lap"], suffixes=("_candidate", "_incumbent"),
        validate="one_to_one",
    )
    if joined.empty:
        raise ValueError("candidate and incumbent have no paired race/cutoff scores")
    per_race = joined.groupby("event_id", sort=True).agg(
        **{
            metric: (f"{metric}_candidate", "mean")
            for metric in ("log_loss", "multiclass_brier", "top1_accuracy", "top3_accuracy")
        },
        **{
            f"{metric}_incumbent": (f"{metric}_incumbent", "mean")
            for metric in ("log_loss", "multiclass_brier", "top1_accuracy", "top3_accuracy")
        },
    )
    events = per_race.index.to_list()
    rng = np.random.default_rng(SEED)
    indices = rng.integers(0, len(events), size=(BOOTSTRAP_DRAWS, len(events)))
    result: dict[str, object] = {"paired_races": len(events), "paired_event_cutoffs": len(joined)}
    for metric in ("log_loss", "multiclass_brier", "top1_accuracy", "top3_accuracy"):
        delta = (
            per_race[f"{metric}"] - per_race[f"{metric}_incumbent"]
        ).to_numpy(dtype=float)
        draws = delta[indices].mean(axis=1)
        result[f"delta_{metric}"] = float(delta.mean())
        result[f"delta_{metric}_race_cluster_95ci"] = [
            float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975)),
        ]
    return result


def main() -> None:
    manifest = json.loads(B004_MANIFEST.read_text())
    if manifest.get("feature_schema") != "b004-cutoff-features-v2":
        raise ValueError("unexpected B-004 feature schema")
    model_fit = pd.read_parquet(B004_FEATURES, filters=[("season", "<=", 2022)])
    calibration = load_filtered(B004_FEATURES, 2023)
    if "target_winner" not in model_fit or "target_winner" not in calibration:
        raise ValueError("winner targets are missing from B-004 feature rows")

    candidate_predictions: list[pd.DataFrame] = []
    incumbent_predictions: list[pd.DataFrame] = []
    candidate_models = make_models()
    if "logistic" not in candidate_models:
        raise RuntimeError("selected logistic candidate is unavailable")

    for cutoff in CUTOFFS:
        train = model_fit.loc[model_fit.cutoff_lap.eq(cutoff)].copy()
        calibrate = calibration.loc[calibration.cutoff_lap.eq(cutoff)].copy()
        candidate_model = candidate_models["logistic"]
        candidate_model.fit(train[FEATURES], train.target_winner.astype(int))
        calibrator = fit_platt_calibrator(
            raw_binary_logits(candidate_model, calibrate, FEATURES),
            calibrate.target_winner.astype(int),
        )
        for season in (2025, 2026):
            test = load_filtered(B004_FEATURES, season, cutoff)
            if test.empty:
                continue
            logits = raw_binary_logits(candidate_model, test, FEATURES)
            probabilities = calibrator.predict_proba(logits.reshape(-1, 1))[:, 1]
            current = add_event_id(test)
            scores = race_scores(current, probabilities)
            scores["cutoff_lap"] = cutoff
            scores["season"] = season
            candidate_predictions.append(scores)

            incumbent_rows = load_filtered(B003_VERSION / "snapshots.parquet", season, cutoff)
            results = load_filtered(B003_VERSION / "results.parquet", season)
            incumbent_rows = add_event_id(incumbent_rows)
            results = add_event_id(results)
            labels = results[["event_id", "driver_id", "position"]]
            incumbent_rows = incumbent_rows.merge(
                labels, on=["event_id", "driver_id"], how="left", validate="many_to_one",
            )
            artifact = joblib.load(B003_MODELS / f"winner-lap-{cutoff}.joblib")
            baseline_probabilities = artifact["model"].predict_proba(
                incumbent_rows[artifact["feature_columns"]]
            )[:, 1]
            incumbent_rows["target_winner"] = incumbent_rows.position.eq(1)

            # Restrict the candidate and incumbent to the identical eligible
            # field of drivers for each race before normalizing probabilities.
            baseline_keyed = incumbent_rows[[
                "event_id", "driver_id", "target_winner", "position_at_cutoff",
            ]].copy()
            baseline_keyed["score"] = baseline_probabilities
            candidate_keyed = current[[
                "event_id", "driver_id", "target_winner", "position_at_cutoff",
            ]].copy()
            candidate_keyed["score"] = probabilities
            common = candidate_keyed.merge(
                baseline_keyed[["event_id", "driver_id", "score"]].rename(columns={"score": "incumbent_score"}),
                on=["event_id", "driver_id"], how="inner", validate="one_to_one",
            )
            candidate_common = common[["event_id", "driver_id", "target_winner", "position_at_cutoff", "score"]]
            incumbent_common = common[["event_id", "driver_id", "target_winner", "position_at_cutoff", "incumbent_score"]].rename(columns={"incumbent_score": "score"})
            if not candidate_common.groupby("event_id").target_winner.sum().eq(1).all():
                raise ValueError(f"test winner labels are not unique for {season=} {cutoff=}")
            c_score = race_scores(candidate_common, candidate_common.score.to_numpy())
            i_score = race_scores(incumbent_common, incumbent_common.score.to_numpy())
            for frame in (c_score, i_score):
                frame["cutoff_lap"] = cutoff
                frame["season"] = season
            # Replace candidate score rows with the common-field result so the
            # final comparison uses identical eligible drivers.
            candidate_predictions[-1] = c_score
            incumbent_predictions.append(i_score)

    candidate = pd.concat(candidate_predictions, ignore_index=True)
    incumbent = pd.concat(incumbent_predictions, ignore_index=True)
    summary: dict[str, object] = {
        "experiment_id": "B-004-final-candidate-test-v1",
        "candidate": "B-004 logistic regression, strategy features, Platt calibration fit on 2023",
        "incumbent": "saved B-003 logistic winner models (trained on 2019–2023)",
        "candidate_fit_seasons": [2019, 2020, 2021, 2022],
        "calibration_seasons": [2023],
        "test_seasons": [2025, 2026],
        "cutoffs": list(CUTOFFS),
        "metrics": ["log_loss", "multiclass_brier", "top1_accuracy", "top3_accuracy", "calibration_ece_10bin"],
        "bootstrap": {"unit": "race; mean within race across cutoffs", "draws": BOOTSTRAP_DRAWS, "seed": SEED},
        "feature_schema": manifest["feature_schema"],
        "paired_comparison": {},
    }
    for label, candidate_subset, incumbent_subset in [
        ("combined", candidate, incumbent),
        ("2025", candidate[candidate.season.eq(2025)], incumbent[incumbent.season.eq(2025)]),
        ("2026", candidate[candidate.season.eq(2026)], incumbent[incumbent.season.eq(2026)]),
    ]:
        summary["paired_comparison"][label] = paired_summary(candidate_subset, incumbent_subset)
        summary["paired_comparison"][label]["candidate_mean_metrics"] = {
            metric: float(candidate_subset[metric].mean())
            for metric in ("log_loss", "multiclass_brier", "top1_accuracy", "top3_accuracy")
        }
        summary["paired_comparison"][label]["incumbent_mean_metrics"] = {
            metric: float(incumbent_subset[metric].mean())
            for metric in ("log_loss", "multiclass_brier", "top1_accuracy", "top3_accuracy")
        }
        summary["paired_comparison"][label]["candidate_ece_10bin"] = float(np.mean([
            ece_10bin(group) for _, group in candidate_subset.groupby("cutoff_lap")
        ]))
        summary["paired_comparison"][label]["incumbent_ece_10bin"] = float(np.mean([
            ece_10bin(group) for _, group in incumbent_subset.groupby("cutoff_lap")
        ]))
    OUTPUT.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary["paired_comparison"], indent=2, sort_keys=True))
    print(f"results={OUTPUT}")


if __name__ == "__main__":
    main()

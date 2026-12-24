"""Train initial cutoff-aware Stage B models with chronological evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
import duckdb
import pyarrow
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, mean_absolute_error, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.data.build_analytical_dataset import MODEL_FEATURE_COLUMNS

SEED = 42
TRAIN_SEASONS = list(range(2019, 2024))
VALIDATION_SEASONS = [2024]
TEST_SEASONS = [2025, 2026]
DEFAULT_CUTOFFS = [5, 10, 15, 20, 25]


def add_event_id(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["event_id"] = [f"{int(y)}-{int(r):02d}" for y, r in zip(frame["season"], frame["round"])]
    return frame


def load_version(version_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    manifest = json.loads((version_dir / "manifest.json").read_text())
    if manifest.get("dataset_version") != version_dir.name:
        raise ValueError("dataset directory and manifest versions do not match")
    snapshots = pd.read_parquet(version_dir / "snapshots.parquet")
    results = add_event_id(pd.read_parquet(version_dir / "results.parquet"))
    laps = add_event_id(pd.read_parquet(version_dir / "laps.parquet"))
    return snapshots, results, laps, manifest


def add_outcome_labels(snapshots: pd.DataFrame, results: pd.DataFrame) -> pd.DataFrame:
    labels = results[["event_id", "driver_id", "position"]].copy()
    if labels.duplicated(["event_id", "driver_id"]).any():
        raise ValueError("final results have duplicate event/driver labels")
    return snapshots.merge(labels, on=["event_id", "driver_id"], how="left", validate="many_to_one")


def build_next_lap_targets(snapshots: pd.DataFrame, laps: pd.DataFrame, cutoff: int) -> pd.DataFrame:
    future = laps.loc[laps["lap_number"] == cutoff + 1, ["event_id", "driver_id", "lap_time"]].copy()
    future = future.rename(columns={"lap_time": "target_next_lap_time_s"})
    selected = snapshots.loc[snapshots["cutoff_lap"] == cutoff].copy()
    joined = selected.merge(future, on=["event_id", "driver_id"], how="inner", validate="one_to_one")
    return joined.loc[joined["target_next_lap_time_s"].notna()].reset_index(drop=True)


def checkpoint_pace_change(
    current: pd.DataFrame, following: pd.DataFrame, same_stint: bool = False,
) -> pd.DataFrame:
    keys = ["year", "event_name", "driver"]
    if current.duplicated(keys).any() or following.duplicated(keys).any():
        raise ValueError("checkpoint data contain duplicate event/driver keys")
    features = [
        "lap_x", "position_x", "session_time_x_seconds", "gap_to_leader_seconds",
        "lap_time_x_seconds", "compound_x", "tyre_life_x", "stint_x", "fresh_tyre_x",
        "pit_in_time_present", "pit_out_time_present", "track_status_x",
    ]
    missing = sorted(set(keys + features) - set(current.columns))
    if missing:
        raise ValueError(f"checkpoint source is missing columns: {missing}")
    next_columns = keys + ["lap_time_x_seconds"]
    if same_stint:
        next_columns += ["compound_x", "tyre_life_x", "stint_x"]
    rename = {"lap_time_x_seconds": "next_checkpoint_lap_time_s"}
    if same_stint:
        rename.update({
            "compound_x": "next_compound", "tyre_life_x": "next_tyre_life", "stint_x": "next_stint",
        })
    next_times = following[next_columns].rename(columns=rename)
    joined = current[keys + features].merge(next_times, on=keys, how="inner", validate="one_to_one")
    joined["target_pace_change_s"] = joined["next_checkpoint_lap_time_s"] - joined["lap_time_x_seconds"]
    joined = joined.loc[joined["target_pace_change_s"].notna()].copy()
    if same_stint:
        age_delta = joined["next_tyre_life"] - joined["tyre_life_x"]
        joined = joined.loc[
            joined["compound_x"].eq(joined["next_compound"])
            & joined["stint_x"].eq(joined["next_stint"])
            & age_delta.between(4, 6)
        ].copy()
    joined["cutoff_lap"] = pd.to_numeric(joined["lap_x"], errors="raise").astype(int)
    return joined.reset_index(drop=True)


def load_checkpoint_pace_changes(
    interim_root: Path, same_stint: bool = False,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    records, sources = [], []
    for cutoff in [5, 10, 15, 20]:
        current_path = interim_root / f"lap{cutoff}" / f"lap{cutoff}_base.csv"
        next_path = interim_root / f"lap{cutoff + 5}" / f"lap{cutoff + 5}_base.csv"
        if not current_path.is_file() or not next_path.is_file():
            continue
        current, following = pd.read_csv(current_path), pd.read_csv(next_path)
        pair = checkpoint_pace_change(current, following, same_stint=same_stint)
        records.append(pair)
        for path, frame in ((current_path, current), (next_path, following)):
            sources.append({
                "path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "rows": len(frame),
            })
    if not records:
        return pd.DataFrame(), sources
    return pd.concat(records, ignore_index=True), sources


def evaluate_checkpoint_pace_proxy(
    interim_root: Path, artifact_dir: Path, same_stint: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    data, sources = load_checkpoint_pace_changes(interim_root, same_stint=same_stint)
    if data.empty:
        return [], sources
    numeric = [
        "lap_x", "position_x", "session_time_x_seconds", "gap_to_leader_seconds",
        "lap_time_x_seconds", "tyre_life_x", "stint_x", "fresh_tyre_x",
        "pit_in_time_present", "pit_out_time_present",
    ]
    categorical = ["compound_x", "track_status_x"]
    preprocessor = ColumnTransformer([
        ("numeric", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric),
        ("categorical", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical),
    ])
    train = data["year"].between(2019, 2021)
    model = Pipeline([("features", preprocessor), ("model", Ridge(alpha=10.0))])
    model.fit(data.loc[train, numeric + categorical], data.loc[train, "target_pace_change_s"])
    artifact_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "model": model, "feature_columns": numeric + categorical,
        "target": "next 5-lap-checkpoint lap time minus current checkpoint lap time",
        "not_tyre_degradation": True,
    }, artifact_dir / ("within-stint-pace-change-proxy.joblib" if same_stint else "checkpoint-pace-change-proxy.joblib"))
    records = []
    for split, years in (("validation", [2022]), ("test", [2023])):
        for cutoff, sample in data.loc[data["year"].isin(years)].groupby("cutoff_lap"):
            prediction = model.predict(sample[numeric + categorical])
            records.append({
                "objective": "within_stint_pace_change_proxy_not_tyre_degradation" if same_stint else "checkpoint_pace_change_proxy_not_tyre_degradation",
                "cutoff_lap": int(cutoff), "split": split, "years": years,
                "rows": len(sample),
                "mae_seconds": float(mean_absolute_error(sample["target_pace_change_s"], prediction)),
                "no_change_baseline_mae_seconds": float(mean_absolute_error(sample["target_pace_change_s"], np.zeros(len(sample)))),
            })
    return records, sources


def _classifier() -> Pipeline:
    return Pipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler()),
        ("model", LogisticRegression(max_iter=2000, random_state=SEED)),
    ])


def _regressor(alpha: float = 10.0) -> Pipeline:
    return Pipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler()),
        ("model", Ridge(alpha=alpha)),
    ])


def race_probability_metrics(frame: pd.DataFrame, probabilities: np.ndarray) -> dict[str, Any]:
    scored = frame[["event_id", "cutoff_lap", "driver_id", "target_winner", "position_at_cutoff"]].copy()
    scored["probability"] = probabilities
    scored["target_winner"] = scored["target_winner"].astype(bool)
    eligible = [
        group for _, group in scored.groupby(["event_id", "cutoff_lap"], sort=True)
        if int(group["target_winner"].sum()) == 1
    ]
    if not eligible:
        return {"eligible_races": 0, "total_races": int(scored["event_id"].nunique())}
    log_losses, briers, top1, leader_top1 = [], [], [], []
    for group in eligible:
        p = group["probability"].to_numpy(dtype=float)
        p = np.clip(p, 1e-12, None)
        p /= p.sum()
        y = group["target_winner"].to_numpy(dtype=bool)
        log_losses.append(-float(np.log(p[y][0])))
        briers.append(float(np.square(p - y.astype(float)).sum()))
        predicted = group.iloc[int(np.argmax(p))]
        top1.append(bool(predicted["target_winner"]))
        leader_index = group["position_at_cutoff"].fillna(np.inf).astype(float).idxmin()
        leader_top1.append(bool(group.loc[leader_index, "target_winner"]))
    return {
        "eligible_races": len(eligible),
        "total_races": int(scored["event_id"].nunique()),
        "winner_coverage": len(eligible) / max(1, scored["event_id"].nunique()),
        "top1_accuracy": float(np.mean(top1)),
        "log_loss": float(np.mean(log_losses)),
        "multiclass_brier": float(np.mean(briers)),
        "leader_baseline_top1": float(np.mean(leader_top1)),
    }


def evaluate_cutoff(
    cutoff: int,
    snapshots: pd.DataFrame,
    results: pd.DataFrame,
    laps: pd.DataFrame,
    artifact_dir: Path,
) -> list[dict[str, Any]]:
    labeled = add_outcome_labels(snapshots, results)
    records: list[dict[str, Any]] = []
    train_mask = labeled["season"].isin(TRAIN_SEASONS)
    split_masks = {
        "validation": labeled["season"].isin(VALIDATION_SEASONS),
        "test": labeled["season"].isin(TEST_SEASONS),
    }
    winner_model, podium_model = _classifier(), _classifier()
    winner_model.fit(labeled.loc[train_mask, MODEL_FEATURE_COLUMNS], labeled.loc[train_mask, "target_winner"].astype(int))
    podium_target = labeled["position"].le(3).fillna(False).astype(int)
    podium_model.fit(labeled.loc[train_mask, MODEL_FEATURE_COLUMNS], podium_target.loc[train_mask])
    artifact_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": winner_model, "feature_columns": MODEL_FEATURE_COLUMNS, "cutoff_lap": cutoff}, artifact_dir / f"winner-lap-{cutoff}.joblib")
    joblib.dump({"model": podium_model, "feature_columns": MODEL_FEATURE_COLUMNS, "cutoff_lap": cutoff}, artifact_dir / f"podium-lap-{cutoff}.joblib")

    finish_rows = labeled.loc[train_mask & labeled["position"].notna()].copy()
    finish_model = _regressor().fit(finish_rows[MODEL_FEATURE_COLUMNS], finish_rows["position"].astype(float))
    joblib.dump({"model": finish_model, "feature_columns": MODEL_FEATURE_COLUMNS, "cutoff_lap": cutoff}, artifact_dir / f"finish-position-lap-{cutoff}.joblib")

    pace = build_next_lap_targets(snapshots, laps, cutoff)
    pace_train = pace["season"].isin(TRAIN_SEASONS)
    pace_model = _regressor().fit(pace.loc[pace_train, MODEL_FEATURE_COLUMNS], pace.loc[pace_train, "target_next_lap_time_s"])
    joblib.dump({"model": pace_model, "feature_columns": MODEL_FEATURE_COLUMNS, "cutoff_lap": cutoff}, artifact_dir / f"next-lap-pace-lap-{cutoff}.joblib")

    for split_name, split_mask in split_masks.items():
        test = labeled.loc[split_mask].copy()
        if test.empty:
            continue
        probs = winner_model.predict_proba(test[MODEL_FEATURE_COLUMNS])[:, 1]
        metric = race_probability_metrics(test, probs)
        records.append({"objective": "winner_probability", "cutoff_lap": cutoff, "split": split_name, **metric})
        podium_y = podium_target.loc[split_mask]
        podium_probs = podium_model.predict_proba(test[MODEL_FEATURE_COLUMNS])[:, 1]
        podium_record: dict[str, Any] = {
            "objective": "podium_probability", "cutoff_lap": cutoff, "split": split_name,
            "rows": len(test), "brier": float(np.mean(np.square(podium_probs - podium_y.to_numpy()))),
            "average_precision": float(average_precision_score(podium_y, podium_probs)) if podium_y.nunique() > 1 else None,
            "roc_auc": float(roc_auc_score(podium_y, podium_probs)) if podium_y.nunique() > 1 else None,
        }
        records.append(podium_record)
        positioned = test.loc[test["position"].notna()].copy()
        if not positioned.empty:
            prediction = finish_model.predict(positioned[MODEL_FEATURE_COLUMNS])
            records.append({
                "objective": "expected_finish_position", "cutoff_lap": cutoff, "split": split_name,
                "rows": len(positioned), "mae": float(mean_absolute_error(positioned["position"], prediction)),
                "current_position_baseline_mae": float(mean_absolute_error(positioned["position"], positioned["position_at_cutoff"])),
            })
        pace_test = pace.loc[pace["season"].isin(VALIDATION_SEASONS if split_name == "validation" else TEST_SEASONS)].copy()
        if not pace_test.empty:
            pace_prediction = pace_model.predict(pace_test[MODEL_FEATURE_COLUMNS])
            records.append({
                "objective": "next_lap_pace", "cutoff_lap": cutoff, "split": split_name,
                "rows": len(pace_test), "mae_seconds": float(mean_absolute_error(pace_test["target_next_lap_time_s"], pace_prediction)),
                "last_lap_baseline_mae_seconds": float(mean_absolute_error(pace_test["target_next_lap_time_s"], pace_test["last_lap_time_s"])),
            })
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("data/experiments/b003"))
    parser.add_argument("--cutoffs", type=int, nargs="+", default=DEFAULT_CUTOFFS)
    args = parser.parse_args()
    started = time.perf_counter()
    snapshots, results, laps, manifest = load_version(args.dataset_dir)
    if "target_winner" not in snapshots or "target_winner" in MODEL_FEATURE_COLUMNS:
        raise ValueError("winner label and model features are not safely separated")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metric_rows = []
    for cutoff in args.cutoffs:
        selected = snapshots.loc[snapshots["cutoff_lap"] == cutoff].copy()
        metric_rows.extend(evaluate_cutoff(cutoff, selected, results, laps, args.output_dir / "models"))
    pace_proxy_rows, proxy_sources = evaluate_checkpoint_pace_proxy(
        PROJECT_ROOT / "data/interim", args.output_dir / "models"
    )
    metric_rows.extend(pace_proxy_rows)
    within_stint_rows, within_stint_sources = evaluate_checkpoint_pace_proxy(
        PROJECT_ROOT / "data/interim", args.output_dir / "models", same_stint=True
    )
    metric_rows.extend(within_stint_rows)
    run = {
        "experiment_id": "B003-initial-cutoff-models-v1",
        "dataset_version": manifest["dataset_version"],
        "feature_schema_version": manifest["feature_schema_version"],
        "feature_columns": MODEL_FEATURE_COLUMNS,
        "cutoffs": args.cutoffs,
        "split": {"train": TRAIN_SEASONS, "validation": VALIDATION_SEASONS, "test": TEST_SEASONS},
        "checkpoint_proxy_split": {"train": [2019, 2020, 2021], "validation": [2022], "test": [2023]},
        "seed": SEED,
        "models": {"winner": "scaled logistic regression", "podium": "scaled logistic regression", "finish_position": "scaled Ridge regression", "next_lap_pace": "scaled Ridge regression"},
        "model_config": {"logistic_regression": {"C": 1.0, "max_iter": 2000}, "ridge": {"alpha": 10.0}},
        "versions": {
            "python": __import__("sys").version,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "pyarrow": pyarrow.__version__,
            "duckdb": duckdb.__version__,
        },
        "checkpoint_proxy_sources": proxy_sources,
        "within_stint_proxy_sources": within_stint_sources,
        "elapsed_seconds": time.perf_counter() - started,
        "metrics": metric_rows,
        "limitations": [
            "Winner probability is normalized within each event/cutoff after binary logistic scoring; calibration is not established.",
            "Tyre compound, tyre life, and stint fields are absent from the versioned B-001 lap source, so no tyre degradation model is claimed.",
            "Legacy lap 5–25 snapshots support an exploratory checkpoint pace-change proxy only; traffic, weather, pits, and track evolution confound tyre attribution.",
            "Next-lap pace uses actual lap n+1 only as the target; all input columns come from the snapshot through lap n.",
        ],
    }
    (args.output_dir / "evaluation.json").write_text(json.dumps(run, indent=2, sort_keys=True, default=str) + "\n")
    pd.DataFrame(metric_rows).to_csv(args.output_dir / "metrics.csv", index=False)
    print(f"experiment=B003-initial-cutoff-models-v1 dataset={manifest['dataset_version']}")
    print(pd.DataFrame(metric_rows).to_string(index=False))
    print(f"outputs={args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

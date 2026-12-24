"""Fit an initial tyre-age-conditioned stint-slope model with a chronological split."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES = ["tyre_age_at_start", "lap_start"]
CATEGORICAL_FEATURES = ["compound", "driver_id"]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COLUMN = "slope_seconds_per_tyre_lap"


def model_pipeline() -> Pipeline:
    transform = ColumnTransformer([
        ("numeric", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), NUMERIC_FEATURES),
        ("categorical", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore")),
        ]), CATEGORICAL_FEATURES),
    ])
    return Pipeline([("features", transform), ("model", Ridge(alpha=10.0))])


def evaluate_slope_model(data: pd.DataFrame, output_dir: Path, dataset_version: str) -> dict[str, Any]:
    train = data.loc[data["season"].isin([2023, 2024])].copy()
    splits = {"validation": [2025], "test": [2026]}
    model = model_pipeline()
    model.fit(train[FEATURE_COLUMNS], train[TARGET_COLUMN])
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "model": model,
        "feature_columns": FEATURE_COLUMNS,
        "target": TARGET_COLUMN,
        "target_interpretation": "descriptive within-stint lap-time slope; not a causal tyre degradation estimate",
        "train_seasons": [2023, 2024],
    }, output_dir / "tyre-age-stint-slope.joblib")
    train_compound_median = train.groupby("compound")[TARGET_COLUMN].median().to_dict()
    global_median = float(train[TARGET_COLUMN].median())
    results = []
    for split, seasons in splits.items():
        sample = data.loc[data["season"].isin(seasons)].copy()
        prediction = model.predict(sample[FEATURE_COLUMNS])
        baseline = sample["compound"].map(train_compound_median).fillna(global_median).to_numpy(dtype=float)
        results.append({
            "split": split,
            "seasons": seasons,
            "stints": len(sample),
            "mean_observed_slope_seconds_per_tyre_lap": float(sample[TARGET_COLUMN].mean()),
            "median_observed_slope_seconds_per_tyre_lap": float(sample[TARGET_COLUMN].median()),
            "model_mae_seconds_per_tyre_lap": float(mean_absolute_error(sample[TARGET_COLUMN], prediction)),
            "compound_median_baseline_mae_seconds_per_tyre_lap": float(mean_absolute_error(sample[TARGET_COLUMN], baseline)),
            "model_r2": float(r2_score(sample[TARGET_COLUMN], prediction)),
        })
    test = data.loc[data["season"].eq(2026)].copy()
    test["predicted_slope_seconds_per_tyre_lap"] = model.predict(test[FEATURE_COLUMNS])
    by_compound = test.groupby("compound", as_index=False).agg(
        stints=(TARGET_COLUMN, "size"),
        observed_median_slope=(TARGET_COLUMN, "median"),
        predicted_median_slope=("predicted_slope_seconds_per_tyre_lap", "median"),
    )
    return {
        "experiment_id": "B003-tyre-age-stint-slope-v1",
        "tyre_dataset_version": dataset_version,
        "feature_columns": FEATURE_COLUMNS,
        "target_column": TARGET_COLUMN,
        "target_definition": "OLS slope of lap time against tyre age within each stint after omitting its first and last lap; stints need at least five interior observations.",
        "chronological_split": {"train": [2023, 2024], "validation": [2025], "test": [2026]},
        "model": "one-hot compound/driver plus scaled tyre age at stint start and race lap at stint start; Ridge(alpha=10)",
        "baseline": "training median slope by compound, with overall training median fallback",
        "versions": {"python": __import__("sys").version, "pandas": pd.__version__, "numpy": np.__version__, "scikit_learn": sklearn.__version__},
        "results": results,
        "test_by_compound": by_compound.to_dict("records"),
        "adoption_decision": "Do not adopt as a causal degradation model. Race lap, fuel burn, track evolution, traffic, and weather are not separated from tyre age.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tyre-dataset-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("data/experiments/b003/tyre-degradation"))
    args = parser.parse_args()
    manifest = json.loads((args.tyre_dataset_dir / "manifest.json").read_text())
    started = time.perf_counter()
    data = pd.read_parquet(args.tyre_dataset_dir / "stint_slopes.parquet")
    result = evaluate_slope_model(data, args.output_dir, manifest["dataset_version"])
    result["elapsed_seconds"] = time.perf_counter() - started
    (args.output_dir / "evaluation.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"experiment_id": result["experiment_id"], "dataset_version": result["tyre_dataset_version"], "results": result["results"]}, indent=2))
    print(f"outputs={args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

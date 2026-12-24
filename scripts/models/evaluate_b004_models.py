"""Train and compare cutoff-aware winner models; validation only is scored here."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
SPLITS = {"train": list(range(2019, 2024)), "validation": [2024], "test": [2025, 2026]}
FEATURES = ["position_at_cutoff", "gap_to_leader_s", "interval_to_ahead_s", "mean_lap_time_s", "best_lap_time_s", "last_lap_time_s", "rolling3_lap_time_s", "lap_time_std_s", "sector1_mean_s", "sector2_mean_s", "sector3_mean_s", "tyre_age_at_cutoff", "stint_at_cutoff", "pit_stops_so_far"]
ABLATIONS = {"position": ["position_at_cutoff"], "position_pace": ["position_at_cutoff", "gap_to_leader_s", "interval_to_ahead_s", "mean_lap_time_s", "last_lap_time_s", "rolling3_lap_time_s"], "all_available": FEATURES}


def make_models():
    models = {
        "logistic": make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(), LogisticRegression(max_iter=2000, random_state=SEED)),
        "hist_gradient_boosting": make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), HistGradientBoostingClassifier(max_iter=120, learning_rate=0.08, l2_regularization=1.0, random_state=SEED)),
        "random_forest": make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), RandomForestClassifier(n_estimators=200, min_samples_leaf=5, max_features=0.8, random_state=SEED, n_jobs=-1)),
    }
    try:
        from xgboost import XGBClassifier
        models["xgboost"] = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), XGBClassifier(n_estimators=160, max_depth=3, learning_rate=0.05, subsample=0.85, colsample_bytree=0.85, reg_lambda=2.0, eval_metric="logloss", random_state=SEED, n_jobs=4))
    except ImportError:
        pass
    return models


def race_metrics(frame, scores):
    d = frame[["event_id", "target_winner", "position_at_cutoff"]].copy()
    d["score"] = np.asarray(scores, dtype=float)
    ll, brier, top1, leader = [], [], [], []
    for _, g in d.groupby("event_id", sort=True):
        y = g.target_winner.to_numpy(bool)
        if y.sum() != 1:
            continue
        p = np.clip(g.score.to_numpy(), 1e-12, None); p /= p.sum()
        ll.append(float(-np.log(p[y][0])))
        brier.append(float(np.square(p-y.astype(float)).sum()))
        top1.append(bool(y[np.argmax(p)]))
        pos = pd.to_numeric(g.position_at_cutoff, errors="coerce").to_numpy()
        leader.append(bool(y[np.nanargmin(np.where(np.isfinite(pos), pos, np.inf))]))
    return {"eligible_races": len(ll), "log_loss": float(np.mean(ll)) if ll else None, "multiclass_brier": float(np.mean(brier)) if ll else None, "top1_accuracy": float(np.mean(top1)) if ll else None, "leader_baseline_top1": float(np.mean(leader)) if ll else None}


def main():
    started = time.perf_counter()
    path = Path("data/experiments/b004/features.parquet")
    data = pd.read_parquet(path)
    rows = []
    for cutoff in (5, 10, 15, 20, 25):
        group = data.loc[data.cutoff_lap.eq(cutoff)].copy()
        train, val = group.loc[group.season.isin(SPLITS["train"])], group.loc[group.season.isin(SPLITS["validation"])]
        for ablation, cols in ABLATIONS.items():
            for model_name, model in make_models().items():
                if train.target_winner.nunique() < 2 or val.empty:
                    continue
                model.fit(train[cols], train.target_winner.astype(int))
                score = model.predict_proba(val[cols])[:, 1]
                rows.append({"cutoff_lap": cutoff, "ablation": ablation, "model": model_name, "split": "validation", "features": cols, **race_metrics(val, score)})
    manifest = {"experiment_id": "B-004-model-family-validation-v1", "feature_schema": "b004-cutoff-features-v1", "seed": SEED, "split": SPLITS, "versions": {"python_sklearn": sklearn.__version__}, "tuning": "fixed preregistered configurations; no validation tuning; test split not opened", "metrics": rows, "elapsed_seconds": time.perf_counter()-started, "limitations": ["No calibration fit or weather/race-control features.", "LightGBM and CatBoost were unavailable in the local environment and are not silently substituted.", "Validation covers one season (2024); race-cluster uncertainty and further ablations remain before selection."]}
    out = Path("data/experiments/b004/evaluation.json")
    out.write_text(json.dumps(manifest, indent=2) + "\n")
    pd.DataFrame(rows).to_csv(out.with_name("validation_metrics.csv"), index=False)
    print(pd.DataFrame(rows).groupby(["cutoff_lap", "ablation", "model"], as_index=False)[["log_loss", "top1_accuracy"]].mean().to_string(index=False))
    print(f"results={len(rows)} output={out}")


if __name__ == "__main__":
    main()

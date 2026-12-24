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
try:
    from build_b004_temporal_features import CONTROL_FEATURES, WEATHER_FEATURES
except ModuleNotFoundError:
    from scripts.models.build_b004_temporal_features import CONTROL_FEATURES, WEATHER_FEATURES

SEED = 42
SPLITS = {"model_fit": list(range(2019, 2023)), "calibration": [2023], "validation": [2024], "test": [2025, 2026]}
POSITION = ["position_at_cutoff", "position_gain_since_start"]
GAPS = ["gap_to_leader_s", "interval_to_ahead_s", "gap_trend_s_per_lap"]
PACE = ["mean_lap_time_s", "best_lap_time_s", "last_lap_time_s", "rolling3_lap_time_s", "lap_time_std_s", "pace_trend_s_per_lap", "pace_delta_last3_vs_prior3_s", "sector1_mean_s", "sector2_mean_s", "sector3_mean_s", "sector1_std_s", "sector2_std_s", "sector3_std_s"]
TYRE_PIT = ["tyre_age_at_cutoff", "stint_at_cutoff", "pit_stops_so_far", "compound_soft", "compound_medium", "compound_hard", "compound_intermediate", "compound_wet"]
FEATURES = POSITION + GAPS + PACE + TYRE_PIT
ABLATIONS = {
    "position": POSITION,
    "position_plus_gaps": POSITION + GAPS,
    "position_gaps_pace": POSITION + GAPS + PACE,
    "strategy_adds_tyres_pits": POSITION + GAPS + PACE + TYRE_PIT,
    "weather_adds": POSITION + GAPS + PACE + TYRE_PIT + WEATHER_FEATURES,
    "race_control_adds": POSITION + GAPS + PACE + TYRE_PIT + CONTROL_FEATURES,
    "weather_and_race_control": POSITION + GAPS + PACE + TYRE_PIT + WEATHER_FEATURES + CONTROL_FEATURES,
}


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


def race_metrics(frame, scores, seed=SEED, bootstrap_draws=2000, calibration_status="diagnostic_only_uncalibrated"):
    d = frame[["event_id", "target_winner", "position_at_cutoff"]].copy()
    d["score"] = np.asarray(scores, dtype=float)
    race_rows = []
    for event_id, g in d.groupby("event_id", sort=True):
        y = g.target_winner.to_numpy(bool)
        if y.sum() != 1:
            continue
        p = np.clip(g.score.to_numpy(), 1e-12, None); p /= p.sum()
        order = np.argsort(-p)
        predicted = int(order[0])
        race_rows.append({"event_id": event_id, "log_loss": float(-np.log(p[y][0])), "multiclass_brier": float(np.square(p-y.astype(float)).sum()), "top1_accuracy": float(y[predicted]), "top3_accuracy": float(y[order[:3]].any()), "confidence": float(p[predicted]), "confidence_correct": float(y[predicted])})
        pos = pd.to_numeric(g.position_at_cutoff, errors="coerce").to_numpy()
        race_rows[-1]["leader_baseline_top1"] = float(y[np.nanargmin(np.where(np.isfinite(pos), pos, np.inf))])
    if not race_rows:
        return {"eligible_races": 0}
    scores_frame = pd.DataFrame(race_rows)
    bins = np.linspace(0, 1, 11)
    ece = 0.0
    for lower, upper in zip(bins[:-1], bins[1:]):
        mask = (scores_frame.confidence >= lower) & ((scores_frame.confidence < upper) if upper < 1 else (scores_frame.confidence <= upper))
        if mask.any():
            ece += float(mask.mean() * abs(scores_frame.loc[mask, "confidence"].mean() - scores_frame.loc[mask, "confidence_correct"].mean()))
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(scores_frame), size=(bootstrap_draws, len(scores_frame)))
    result = {"eligible_races": len(scores_frame), "calibration_ece_10bin": ece, "calibration_status": calibration_status}
    for metric in ("log_loss", "multiclass_brier", "top1_accuracy", "top3_accuracy", "leader_baseline_top1"):
        values = scores_frame[metric].to_numpy(dtype=float)
        draws = values[indices].mean(axis=1)
        result[metric] = float(values.mean())
        result[f"{metric}_race_bootstrap_95ci"] = [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))]
    result["race_level_metrics"] = scores_frame.to_dict("records")
    return result


def raw_binary_logits(model, frame, cols):
    probability = np.clip(model.predict_proba(frame[cols])[:, 1], 1e-8, 1 - 1e-8)
    return np.log(probability / (1 - probability))


def fit_platt_calibrator(logits, labels, seed=SEED):
    """Fit a separate binary score calibrator on the chronological 2023 window."""
    calibrator = LogisticRegression(max_iter=2000, random_state=seed)
    calibrator.fit(np.asarray(logits, dtype=float).reshape(-1, 1), np.asarray(labels, dtype=int))
    return calibrator


def evaluate_ranker(train, val, cols, seed=SEED):
    """Fit pairwise ranking on classified finish positions; keep labels out of X."""
    from sklearn.impute import SimpleImputer
    from xgboost import XGBRanker

    fit = train.loc[train.target_finish_position.notna()].sort_values(["event_id", "driver_id"])
    if fit.empty or fit.event_id.nunique() < 2:
        return None
    position = fit.target_finish_position.astype(float)
    relevance = fit.groupby("event_id").target_finish_position.transform("max").astype(float) + 1 - position
    groups = fit.groupby("event_id", sort=True).size().tolist()
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    x_train = imputer.fit_transform(fit[cols])
    x_val = imputer.transform(val[cols])
    model = XGBRanker(objective="rank:pairwise", n_estimators=100, max_depth=3, learning_rate=0.05, subsample=0.85, colsample_bytree=0.85, reg_lambda=2.0, random_state=seed, n_jobs=4)
    model.fit(x_train, relevance.to_numpy(), group=groups)
    raw = model.predict(x_val)
    scores = np.empty(len(val), dtype=float)
    # Convert per-event relevance scores to stable positive probabilities for
    # the shared race-level metric path. This is ranking normalization, not
    # fitted probability calibration.
    for indices in val.groupby("event_id", sort=False).indices.values():
        local = raw[indices]
        local = np.exp(np.clip(local - np.max(local), -50, 50))
        scores[indices] = local
    return scores


def paired_ablation_comparisons(rows, seed=SEED, bootstrap_draws=2000):
    """Compare added feature groups using paired race resampling across cutoffs."""
    baseline_name = "strategy_adds_tyres_pits"
    challengers = ("weather_adds", "race_control_adds", "weather_and_race_control")
    metrics = ("log_loss", "multiclass_brier", "top1_accuracy", "top3_accuracy")
    lookup = {
        (row["cutoff_lap"], row["model"], row.get("calibration", "none"), row["ablation"]): row
        for row in rows
    }
    reports = []
    scopes = sorted({(row["model"], row.get("calibration", "none")) for row in rows})
    for model_name, calibration in scopes:
        for challenger in challengers:
            per_race: dict[str, dict[str, list[float]]] = {}
            for cutoff in (5, 10, 15, 20, 25):
                base = lookup.get((cutoff, model_name, calibration, baseline_name))
                candidate = lookup.get((cutoff, model_name, calibration, challenger))
                if base is None or candidate is None:
                    continue
                base_by_event = {row["event_id"]: row for row in base.get("race_level_metrics", [])}
                candidate_by_event = {row["event_id"]: row for row in candidate.get("race_level_metrics", [])}
                for event in sorted(set(base_by_event) & set(candidate_by_event)):
                    target = per_race.setdefault(event, {metric: [] for metric in metrics})
                    for metric in metrics:
                        target[metric].append(candidate_by_event[event][metric] - base_by_event[event][metric])
            events = sorted(per_race)
            if not events:
                continue
            rng = np.random.default_rng(seed)
            indices = rng.integers(0, len(events), size=(bootstrap_draws, len(events)))
            report = {"model": model_name, "calibration": calibration, "comparison": f"{challenger} - {baseline_name}", "eligible_races": len(events)}
            for metric in metrics:
                values = np.asarray([np.mean(per_race[event][metric]) for event in events], dtype=float)
                draws = values[indices].mean(axis=1)
                report[f"delta_{metric}"] = float(values.mean())
                report[f"delta_{metric}_race_cluster_bootstrap_95ci"] = [float(np.quantile(draws, .025)), float(np.quantile(draws, .975))]
            reports.append(report)
    return reports


def main():
    started = time.perf_counter()
    path = Path("data/experiments/b004/features_with_temporal.parquet")
    # Restrict the loaded rows to train, calibration, and validation years.
    # The 2025–2026 final test seasons are not read or scored.
    data = pd.read_parquet(path, filters=[("season", "<=", 2024)])
    rows = []
    for cutoff in (5, 10, 15, 20, 25):
        group = data.loc[data.cutoff_lap.eq(cutoff)].copy()
        train = group.loc[group.season.isin(SPLITS["model_fit"])]
        calibration = group.loc[group.season.isin(SPLITS["calibration"])]
        val = group.loc[group.season.isin(SPLITS["validation"])]
        for ablation, cols in ABLATIONS.items():
            for model_name, model in make_models().items():
                if train.target_winner.nunique() < 2 or val.empty:
                    continue
                model_started = time.perf_counter()
                model.fit(train[cols], train.target_winner.astype(int))
                cal_logits = raw_binary_logits(model, calibration, cols)
                val_logits = raw_binary_logits(model, val, cols)
                score = 1 / (1 + np.exp(-np.clip(val_logits, -50, 50)))
                rows.append({"cutoff_lap": cutoff, "ablation": ablation, "model": model_name, "calibration": "none", "split": "validation", "features": cols, "runtime_seconds": time.perf_counter()-model_started, **race_metrics(val, score)})
                if calibration.target_winner.nunique() == 2:
                    calibrator = fit_platt_calibrator(cal_logits, calibration.target_winner.astype(int))
                    calibrated = calibrator.predict_proba(val_logits.reshape(-1, 1))[:, 1]
                    rows.append({"cutoff_lap": cutoff, "ablation": ablation, "model": model_name, "calibration": "platt_fit_on_2023", "split": "validation", "features": cols, "runtime_seconds": time.perf_counter()-model_started, **race_metrics(val, calibrated, calibration_status="platt_calibrated_on_2023")})
            try:
                rank_started = time.perf_counter()
                ranked_scores = evaluate_ranker(train, val, cols)
                if ranked_scores is not None:
                    rows.append({"cutoff_lap": cutoff, "ablation": ablation, "model": "xgboost_ranker", "split": "validation", "features": cols, "runtime_seconds": time.perf_counter()-rank_started, **race_metrics(val, ranked_scores)})
            except ImportError:
                pass
    versions = {"python_sklearn": sklearn.__version__, "pandas": pd.__version__, "numpy": np.__version__}
    try:
        import xgboost
        versions["xgboost"] = xgboost.__version__
    except ImportError:
        versions["xgboost"] = None
    paired = paired_ablation_comparisons(rows)
    manifest = {"experiment_id": "B-004-model-family-validation-v5-temporal", "feature_schema": "b004-cutoff-features-v3", "seed": SEED, "split": SPLITS, "calibration": "Binary Platt scaling is fitted on 2023 scores from base models trained only on 2019–2022; all 2024 validation metrics remain out of calibration fit. Per-event probabilities are then normalized for winner ranking.", "versions": versions, "tuning": "fixed preregistered configurations; no validation tuning; test split not opened", "metrics": rows, "paired_ablation_comparisons": paired, "elapsed_seconds": time.perf_counter()-started, "limitations": ["Calibration uses one chronological year (2023); 2024 is the external validation year and 2025–2026 remain untouched.", "FastF1 2021–2022 race-control timestamps have unknown timezone origins and are excluded; only UTC-verified race-control rows are used.", "OpenF1 lap date_start is documented as approximate; within-event alignment is cross-checked against independent F1Archive lap timestamps and events above a 1-second residual threshold are excluded.", "LightGBM and CatBoost were unavailable in the local environment and are not silently substituted.", "Validation covers one season (2024); no candidate is selected and the final test split remains closed."]}
    out = Path("data/experiments/b004/evaluation.json")
    out.write_text(json.dumps(manifest, indent=2) + "\n")
    pd.DataFrame(rows).drop(columns=["race_level_metrics"], errors="ignore").to_csv(out.with_name("validation_metrics.csv"), index=False)
    print(pd.DataFrame(rows).groupby(["cutoff_lap", "ablation", "model"], as_index=False)[["log_loss", "top1_accuracy"]].mean().to_string(index=False))
    print(f"results={len(rows)} output={out}")


if __name__ == "__main__":
    main()

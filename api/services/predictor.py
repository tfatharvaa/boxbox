from collections import Counter
from functools import lru_cache
import hashlib
from pathlib import Path
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

CHECKPOINTS = [5, 10, 15, 20, 25]
MODELS = ["logreg", "hgb", "xgboost"]

FEATURE_COLS = [
    "position_x",
    "session_time_x_seconds",
    "gap_to_leader_seconds",
    "lap_time_x_seconds",
    "tyre_life_x",
    "stint_x",
    "pit_in_time_present",
    "pit_out_time_present",
    "track_status_x",
    "compound_x",
]

MODEL_LABELS = {
    "logreg": "Logistic Regression",
    "hgb": "HistGradientBoosting",
    "xgboost": "XGBoost",
}


class RaceNotFoundError(ValueError):
    pass


class ModelCompatibilityError(RuntimeError):
    pass


def get_dataset_path(lap: int) -> Path:
    return ROOT / "data" / "processed" / f"lap{lap}" / "base" / "dataset_clean.csv"


def get_model_dir(model_name: str, lap: int) -> Path:
    return ROOT / "results" / "models" / f"{model_name}_lap{lap}_multilap"


def load_dataset(lap: int) -> pd.DataFrame:
    path = get_dataset_path(lap)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    stat = path.stat()
    return _checkpoint(path, stat.st_ino, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size).copy()


@lru_cache(maxsize=len(CHECKPOINTS))
def _checkpoint(path: Path, inode: int, modified: int, changed: int, size: int):
    return pd.read_csv(path)


@lru_cache(maxsize=len(CHECKPOINTS) * len(MODELS))
def _load_model(path: Path, modified_ns: int, size: int):
    del modified_ns, size
    model = joblib.load(path)
    if not callable(getattr(model, "predict_proba", None)):
        raise ModelCompatibilityError(
            f"Model artifact {path.name} does not support probability prediction."
        )
    feature_count = getattr(model, "n_features_in_", len(FEATURE_COLS))
    if feature_count != len(FEATURE_COLS):
        raise ModelCompatibilityError(
            f"Model artifact {path.name} expects {feature_count} features, "
            f"but this application supplies {len(FEATURE_COLS)}."
        )
    return model


def load_model(model_name: str, lap: int):
    model_dir = get_model_dir(model_name, lap)
    tuned = model_dir / "model_tuned.pkl"
    model_path = tuned if tuned.exists() else model_dir / "model.pkl"
    if not model_path.exists():
        raise FileNotFoundError(f"No model found in {model_dir}")

    metadata = model_path.stat()
    model = _load_model(model_path, metadata.st_mtime_ns, metadata.st_size)
    return model, model_path.name


@lru_cache(maxsize=128)
def _cached_artifact_hash(path: str, modified_ns: int, size: int) -> str:
    del modified_ns, size
    digest = hashlib.sha256()
    with Path(path).open("rb") as artifact:
        for block in iter(lambda: artifact.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def model_artifact_version(model_name: str, lap: int, filename: str) -> str | None:
    path = get_model_dir(model_name, lap) / filename
    try:
        metadata = path.stat()
        return f"sha256:{_cached_artifact_hash(str(path), metadata.st_mtime_ns, metadata.st_size)}"
    except OSError:
        return None


def get_available_races():
    df = load_dataset(10)
    races = (
        df[["year", "event_name"]]
        .drop_duplicates()
        .sort_values(["year", "event_name"])
        .reset_index(drop=True)
    )
    return races.to_dict(orient="records")


def predict_one_model_one_checkpoint(model_name: str, lap: int, year: int, event: str):
    df = load_dataset(lap)
    race_df = df[(df["year"] == year) & (df["event_name"] == event)].copy()

    if race_df.empty:
        return None

    model, model_file = load_model(model_name, lap)
    model_version = model_artifact_version(model_name, lap, model_file)

    X = race_df[FEATURE_COLS].copy()
    probs = model.predict_proba(X)[:, 1]

    race_df["pred_proba"] = probs
    race_df = race_df.sort_values("pred_proba", ascending=False).reset_index(drop=True)

    predicted = race_df.iloc[0]

    actual_driver = None
    actual_rank = None
    if "is_winner" in race_df.columns:
        actual_rows = race_df[race_df["is_winner"] == 1]
        if not actual_rows.empty:
            actual_driver = actual_rows.iloc[0]["driver"]
            actual_rank = int(race_df.index[race_df["driver"] == actual_driver][0] + 1)

    top5 = (
        race_df[
            [
                c
                for c in [
                    "driver",
                    "driver_number",
                    "pred_proba",
                    "position_x",
                    "gap_to_leader_seconds",
                    "compound_x",
                    "tyre_life_x",
                    "stint_x",
                ]
                if c in race_df.columns
            ]
        ]
        .head(5)
        .copy()
    )

    top5 = top5.rename(columns={"pred_proba": "win_probability"})

    return {
        "model": model_name,
        "lap": lap,
        "model_file": model_file,
        "model_version": model_version,
        "predicted_winner": predicted["driver"],
        "predicted_driver_number": int(predicted["driver_number"])
        if pd.notna(predicted["driver_number"])
        else None,
        "predicted_win_probability": float(predicted["pred_proba"]),
        "driver_probabilities": dict(zip(race_df["driver"], race_df["pred_proba"])),
        "actual_winner": actual_driver,
        "actual_rank": actual_rank,
        "top5": top5.to_dict(orient="records"),
    }


def choose_final_prediction(latest_df: pd.DataFrame):
    votes = latest_df["predicted_winner"].tolist()
    counts = Counter(votes)
    winner, count = counts.most_common(1)[0]

    if count >= 2:
        return winner, "Majority vote at latest checkpoint", count

    xgb_row = latest_df[latest_df["model"] == "xgboost"]
    if not xgb_row.empty:
        return xgb_row.iloc[0]["predicted_winner"], "Tie-breaker: XGBoost at latest checkpoint", 1

    return (
        latest_df.iloc[0]["predicted_winner"],
        "Fallback: first available latest-checkpoint prediction",
        1,
    )


def run_ensemble_prediction(year: int, event: str):
    results = []

    for lap in CHECKPOINTS:
        for model_name in MODELS:
            r = predict_one_model_one_checkpoint(model_name, lap, year, event)
            if r is not None:
                results.append(r)

    if not results:
        raise RaceNotFoundError(f"No predictions are available for {year} {event}.")

    summary_df = (
        pd.DataFrame(
            [
                {
                    "lap": r["lap"],
                    "model": MODEL_LABELS[r["model"]],
                    "predicted_winner": r["predicted_winner"],
                    "win_probability": round(r["predicted_win_probability"], 4),
                    "model_version": r.get("model_version"),
                    "actual_winner": r["actual_winner"],
                    "actual_rank": r["actual_rank"],
                }
                for r in results
            ]
        )
        .sort_values(["lap", "model"])
        .reset_index(drop=True)
    )

    latest_lap = summary_df["lap"].max()

    latest_raw_df = pd.DataFrame(
        [
            {
                "lap": r["lap"],
                "model": r["model"],
                "predicted_winner": r["predicted_winner"],
                "predicted_win_probability": r["predicted_win_probability"],
            }
            for r in results
            if r["lap"] == latest_lap
        ]
    )

    final_winner, decision_reason, agreement_count = choose_final_prediction(latest_raw_df)

    xgb_result = next(
        (
            result
            for result in results
            if result["lap"] == latest_lap and result["model"] == "xgboost"
        ),
        None,
    )
    if xgb_result is not None:
        confidence_value = float(xgb_result["driver_probabilities"].get(final_winner, 0.0))
        confidence_label = "Confidence (XGBoost)"
    else:
        winning_model = next(
            result
            for result in results
            if result["lap"] == latest_lap and result["predicted_winner"] == final_winner
        )
        confidence_value = winning_model["predicted_win_probability"]
        confidence_label = f"Confidence ({MODEL_LABELS[winning_model['model']]})"

    actual_winner = None
    actuals = summary_df["actual_winner"].dropna().unique().tolist()
    if actuals:
        actual_winner = actuals[0]

    latest_top5 = {MODEL_LABELS[r["model"]]: r["top5"] for r in results if r["lap"] == latest_lap}

    return {
        "summary": summary_df.to_dict(orient="records"),
        "latest_lap": int(latest_lap),
        "final_winner": final_winner,
        "decision_reason": decision_reason,
        "actual_winner": actual_winner,
        "agreement_count": int(agreement_count),
        "confidence_value": confidence_value,
        "confidence_label": confidence_label,
        "latest_top5": latest_top5,
    }


def run_single_model_prediction(year: int, event: str, selected_model: str):
    results = []

    for lap in CHECKPOINTS:
        r = predict_one_model_one_checkpoint(selected_model, lap, year, event)
        if r is not None:
            results.append(r)

    if not results:
        raise RaceNotFoundError(f"No predictions are available for {year} {event}.")

    summary_df = (
        pd.DataFrame(
            [
                {
                    "lap": r["lap"],
                    "predicted_winner": r["predicted_winner"],
                    "win_probability": round(r["predicted_win_probability"], 4),
                    "model_version": r.get("model_version"),
                    "actual_winner": r["actual_winner"],
                    "actual_rank": r["actual_rank"],
                }
                for r in results
            ]
        )
        .sort_values("lap")
        .reset_index(drop=True)
    )

    latest = max(results, key=lambda x: x["lap"])
    public_latest = {key: value for key, value in latest.items() if key != "driver_probabilities"}

    return {
        "summary": summary_df.to_dict(orient="records"),
        "latest": public_latest,
    }

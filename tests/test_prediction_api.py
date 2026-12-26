from fastapi.testclient import TestClient
import hashlib

from api import main
from api.services import predictor

client = TestClient(main.app)


def prediction(model, driver, probability, probabilities=None):
    return {
        "model": model,
        "lap": 25,
        "model_file": "model.pkl",
        "predicted_winner": driver,
        "predicted_driver_number": None,
        "predicted_win_probability": probability,
        "driver_probabilities": probabilities or {driver: probability},
        "actual_winner": "VET",
        "actual_rank": 1,
        "top5": [{"driver": driver, "win_probability": probability}],
    }


def test_ensemble_confidence_is_for_the_selected_driver(monkeypatch):
    predictions = {
        "logreg": prediction("logreg", "VET", 0.61),
        "hgb": prediction("hgb", "VET", 0.58),
        "xgboost": prediction("xgboost", "VER", 0.52, {"VER": 0.52, "VET": 0.31}),
    }
    monkeypatch.setattr(predictor, "CHECKPOINTS", [25])
    monkeypatch.setattr(
        predictor,
        "predict_one_model_one_checkpoint",
        lambda model, lap, year, event: predictions[model],
    )

    response = predictor.run_ensemble_prediction(2019, "Brazilian Grand Prix")

    assert response["final_winner"] == "VET"
    assert response["confidence_value"] == 0.31
    assert response["confidence_label"] == "Confidence (XGBoost)"


def test_ensemble_confidence_uses_winning_model_when_no_xgboost(monkeypatch):
    predictions = {
        "logreg": prediction("logreg", "VET", 0.61),
        "hgb": prediction("hgb", "VET", 0.58),
    }
    monkeypatch.setattr(predictor, "CHECKPOINTS", [25])
    monkeypatch.setattr(predictor, "MODELS", ["logreg", "hgb"])
    monkeypatch.setattr(
        predictor,
        "predict_one_model_one_checkpoint",
        lambda model, lap, year, event: predictions[model],
    )

    response = predictor.run_ensemble_prediction(2019, "Brazilian Grand Prix")

    assert response["final_winner"] == "VET"
    assert response["confidence_value"] == 0.61
    assert response["confidence_label"] == "Confidence (Logistic Regression)"


def test_missing_race_returns_not_found(monkeypatch):
    monkeypatch.setattr(predictor, "CHECKPOINTS", [25])
    monkeypatch.setattr(predictor, "predict_one_model_one_checkpoint", lambda *args: None)
    payload = {"year": 2024, "event": "Missing Grand Prix"}

    assert client.post("/predict/ensemble", json=payload).status_code == 404
    assert client.post("/predict/single-model", json={**payload, "model": "logreg"}).status_code == 404


def test_incompatible_model_returns_service_unavailable(monkeypatch):
    def unavailable(*args):
        raise predictor.ModelCompatibilityError("Private model path")

    monkeypatch.setattr(predictor, "predict_one_model_one_checkpoint", unavailable)
    payload = {"year": 2023, "event": "Bahrain Grand Prix"}
    for path, body in (
        ("/predict/ensemble", payload),
        ("/predict/single-model", {**payload, "model": "logreg"}),
    ):
        response = client.post(path, json=body)
        assert response.status_code == 503
        assert "Private model path" not in response.text


def test_unknown_model_is_rejected_as_invalid_request():
    response = client.post(
        "/predict/single-model",
        json={"year": 2023, "event": "Bahrain Grand Prix", "model": "missing"},
    )

    assert response.status_code == 422


def test_prediction_without_required_year_is_rejected():
    response = client.post("/predict/ensemble", json={"event": "Bahrain Grand Prix"})

    assert response.status_code == 422



def test_repeated_ensemble_predictions_are_deterministic(monkeypatch):
    predictions = {
        "logreg": prediction("logreg", "VER", 0.71),
        "hgb": prediction("hgb", "VER", 0.68),
        "xgboost": prediction("xgboost", "VER", 0.65),
    }
    monkeypatch.setattr(predictor, "CHECKPOINTS", [25])
    monkeypatch.setattr(
        predictor,
        "predict_one_model_one_checkpoint",
        lambda model, lap, year, event: predictions[model],
    )

    first = predictor.run_ensemble_prediction(2023, "Bahrain Grand Prix")
    second = predictor.run_ensemble_prediction(2023, "Bahrain Grand Prix")

    assert first == second
    assert first["final_winner"] == "VER"
    assert 0 <= first["confidence_value"] <= 1


def test_checkpoint_uses_only_its_snapshot_and_serving_features(monkeypatch):
    import numpy as np
    import pandas as pd

    rows = pd.DataFrame([
        dict.fromkeys(predictor.FEATURE_COLS, 1) | {
            "year": 2023, "event_name": "Bahrain Grand Prix",
            "driver": driver, "driver_number": number,
            "is_winner": winner, "future_position": position,
        }
        for driver, number, winner, position in [("VER", 1, 1, 1), ("PER", 11, 0, 2)]
    ])

    def dataset(lap):
        assert lap == 5
        return rows

    class Model:
        def predict_proba(self, features):
            assert list(features.columns) == predictor.FEATURE_COLS
            return np.array([[0.35, 0.65], [0.8, 0.2]])

    monkeypatch.setattr(predictor, "load_dataset", dataset)
    monkeypatch.setattr(predictor, "load_model", lambda *args: (Model(), "model.pkl"))
    result = predictor.predict_one_model_one_checkpoint("logreg", 5, 2023, "Bahrain Grand Prix")
    assert result["predicted_winner"] == "VER"
    assert result["driver_probabilities"] == {"VER": 0.65, "PER": 0.2}


def test_checkpoint_exposes_hash_of_the_loaded_model_artifact(monkeypatch, tmp_path):
    import numpy as np
    import pandas as pd

    artifact = tmp_path / "model.pkl"
    artifact.write_bytes(b"immutable model artifact fixture")
    rows = pd.DataFrame([
        dict.fromkeys(predictor.FEATURE_COLS, 1) | {
            "year": 2023, "event_name": "Bahrain Grand Prix",
            "driver": "VER", "driver_number": 1, "is_winner": 1,
        },
    ])

    class Model:
        def predict_proba(self, features):
            return np.array([[0.2, 0.8]])

    monkeypatch.setattr(predictor, "load_dataset", lambda lap: rows)
    monkeypatch.setattr(predictor, "load_model", lambda *args: (Model(), "model.pkl"))
    monkeypatch.setattr(predictor, "get_model_dir", lambda *args: tmp_path)

    result = predictor.predict_one_model_one_checkpoint("logreg", 5, 2023, "Bahrain Grand Prix")

    assert result["model_version"] == f"sha256:{hashlib.sha256(artifact.read_bytes()).hexdigest()}"


def test_checkpoint_cache_returns_private_frames(tmp_path, monkeypatch):
    path = tmp_path / "data.csv"
    monkeypatch.setattr(predictor, "get_dataset_path", lambda lap: path)
    path.write_text("year\n2023\n")
    predictor.load_dataset(10).loc[0, "year"] = 0
    assert predictor.load_dataset(10).iloc[0].year == 2023
    other = tmp_path / "replacement.csv"
    other.write_text("year\n2024\n")
    other.replace(path)
    assert predictor.load_dataset(10).iloc[0].year == 2024


def test_two_full_checkpoint_passes_read_each_csv_once(tmp_path, monkeypatch):
    from unittest.mock import patch

    monkeypatch.setattr(predictor, "get_dataset_path", lambda lap: tmp_path / str(lap))
    for lap in predictor.CHECKPOINTS:
        (tmp_path / str(lap)).write_text("year\n2024\n")
    with patch.object(predictor.pd, "read_csv", wraps=predictor.pd.read_csv) as read:
        for lap in predictor.CHECKPOINTS * 2:
            predictor.load_dataset(lap)
        assert read.call_count == len(predictor.CHECKPOINTS)

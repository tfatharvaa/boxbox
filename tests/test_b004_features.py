import pandas as pd
import pytest

from scripts.models.build_b004_features import FEATURES, build_features
from scripts.models.evaluate_b004_models import fit_platt_calibrator, race_metrics


def test_features_use_only_rows_through_cutoff_and_keep_final_label_separate():
    laps = pd.DataFrame({
        "season": [2024] * 3, "round": [1] * 3, "event_name": ["Race"] * 3,
        "driver_id": ["a"] * 3, "lap_number": [1, 2, 3],
        "lap_time": [90.0, 91.0, 60.0], "position": [2, 1, 1],
        "tyre_age": [1, 2, 3], "pit_stops_to_lap": [0, 0, 1],
    })
    results = pd.DataFrame({"season": [2024], "round": [1], "driver_id": ["a"], "position": [1]})
    row = build_features(laps, results, (2,)).iloc[0]
    assert row.last_lap_time_s == 91.0
    assert row.rolling3_lap_time_s == 90.5
    assert row.pit_stops_so_far == 0
    assert row.position_gain_since_start == 1
    assert row.compound_soft == 0
    assert bool(row.target_winner)
    assert row.target_finish_position == 1
    assert "target_finish_position" not in FEATURES


def test_engineered_pace_trends_stop_at_the_requested_cutoff():
    laps = pd.DataFrame({
        "season": [2024] * 7, "round": [1] * 7, "event_name": ["Race"] * 7,
        "driver_id": ["a"] * 7, "lap_number": range(1, 8),
        "lap_time": [100, 99, 98, 97, 96, 95, 50],
        "position": [10, 9, 8, 7, 6, 5, 1],
        "lap_line_gap_to_leader_s": [20, 18, 16, 14, 12, 10, 0],
        "compound": ["MEDIUM"] * 7,
    })
    results = pd.DataFrame({"season": [2024], "round": [1], "driver_id": ["a"], "position": [1]})
    row = build_features(laps, results, (6,)).iloc[0]
    assert row.pace_trend_s_per_lap == pytest.approx(-1.0)
    assert row.pace_delta_last3_vs_prior3_s == pytest.approx(-3.0)
    assert row.position_gain_since_start == 5
    assert row.compound_medium == 1


def test_duplicate_lap_keys_are_rejected():
    laps = pd.DataFrame({"season": [2024, 2024], "round": [1, 1], "event_name": ["R", "R"], "driver_id": ["a", "a"], "lap_number": [1, 1], "lap_time": [90, 91], "position": [1, 1]})
    results = pd.DataFrame({"season": [2024], "round": [1], "driver_id": ["a"], "position": [1]})
    with pytest.raises(ValueError, match="duplicate"):
        build_features(laps, results, (1,))


def test_model_metrics_include_race_bootstrap_uncertainty_and_calibration_diagnostic():
    frame = pd.DataFrame({
        "event_id": ["a", "a", "b", "b", "c", "c", "d", "d"],
        "target_winner": [True, False, False, True, True, False, False, True],
        "position_at_cutoff": [1, 2, 1, 2, 1, 2, 1, 2],
    })
    result = race_metrics(frame, [0.8, 0.2, 0.9, 0.1, 0.6, 0.4, 0.7, 0.3], seed=3, bootstrap_draws=100)
    assert result["eligible_races"] == 4
    assert result["top3_accuracy"] == 1.0
    assert result["calibration_status"] == "diagnostic_only_uncalibrated"
    assert len(result["log_loss_race_bootstrap_95ci"]) == 2
    assert result == race_metrics(frame, [0.8, 0.2, 0.9, 0.1, 0.6, 0.4, 0.7, 0.3], seed=3, bootstrap_draws=100)


def test_platt_calibrator_fits_only_supplied_chronological_scores():
    logits = [-2.0, -1.0, -0.5, 0.2, 1.0, 2.0, 2.5, -1.5]
    labels = [0, 0, 0, 0, 1, 1, 1, 0]
    model = fit_platt_calibrator(logits, labels, seed=7)
    probabilities = model.predict_proba([[-1.0], [1.0]])[:, 1]
    assert probabilities[0] < 0.5 < probabilities[1]

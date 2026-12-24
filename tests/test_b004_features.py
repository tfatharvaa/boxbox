import pandas as pd
import pytest
import json

from scripts.models.build_b004_features import FEATURES, build_features
from scripts.models.evaluate_b004_models import fit_platt_calibrator, paired_ablation_comparisons, race_metrics
from scripts.models.build_b004_temporal_features import attach_temporal_features, build_cutoff_times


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


def test_temporal_join_aligns_elapsed_weather_and_excludes_future_or_unknown_control():
    cutoffs = pd.DataFrame([{
        "event_id": "2019-01", "driver_id": "alpha", "cutoff_lap": 5,
        "cutoff_utc": pd.Timestamp("2019-03-17T10:01:00Z"),
        "cutoff_session_elapsed_s": 60.0,
    }])
    weather = pd.DataFrame([
        {"event_id": "2019-01", "source_type": "observed_session", "source_time_kind": "session_elapsed_seconds",
         "session_elapsed_s": 55.0, "air_temperature": 22.0, "track_temperature": 31.0},
        {"event_id": "2019-01", "source_type": "observed_session", "source_time_kind": "session_elapsed_seconds",
         "session_elapsed_s": 61.0, "air_temperature": 99.0, "track_temperature": 99.0},
        {"event_id": "2019-01", "source_type": "modeled_reanalysis", "source_time_kind": "local_hour",
         "source_timestamp": "2019-03-17T10:00", "air_temperature": -1.0},
    ])
    control = pd.DataFrame([
        {"event_id": "2019-01", "source_type": "observed_session", "source_time_kind": "utc_timestamp",
         "source_timestamp": "2019-03-17T10:00:30Z", "message": "YELLOW FLAG", "flag": "YELLOW"},
        {"event_id": "2019-01", "source_type": "observed_session", "source_time_kind": "utc_timestamp",
         "source_timestamp": "2019-03-17T10:01:01Z", "message": "RED FLAG", "flag": "RED"},
        {"event_id": "2019-01", "source_type": "observed_session", "source_time_kind": "unknown",
         "source_timestamp": None, "message": "SAFETY CAR", "flag": "SC"},
    ])

    result = attach_temporal_features(
        cutoffs, weather, control,
        {"2019-01": pd.Timestamp("2019-03-17T10:00:00Z")},
    ).iloc[0]

    assert result.weather_air_temperature_c == 22.0
    assert result.weather_track_temperature_c == 31.0
    assert result.weather_age_s == 5.0
    assert result.control_messages_so_far == 1
    assert result.control_yellow_messages_so_far == 1
    assert result.control_red_flag_messages_so_far == 0


def test_temporal_join_parses_mixed_utc_timestamp_precision():
    cutoffs = pd.DataFrame([{
        "event_id": "2024-01", "driver_id": "alpha", "cutoff_lap": 5,
        "cutoff_utc": pd.Timestamp("2024-03-02T12:00:30Z"),
    }])
    weather = pd.DataFrame([
        {"event_id": "2024-01", "source_type": "observed_session", "source_time_kind": "utc_timestamp",
         "source_timestamp": "2024-03-02T12:00:00Z", "air_temperature": 20.0},
        {"event_id": "2024-01", "source_type": "observed_session", "source_time_kind": "utc_timestamp",
         "source_timestamp": "2024-03-02T12:01:00.000000+00:00", "air_temperature": 99.0},
    ])
    control = pd.DataFrame(columns=["event_id", "source_type", "source_time_kind", "source_timestamp"])

    result = attach_temporal_features(cutoffs, weather, control, {}).iloc[0]

    assert result.weather_air_temperature_c == 20.0
    assert result.weather_age_s == 30.0


def test_paired_ablation_bootstrap_clusters_cutoffs_by_race():
    race_metrics = [
        {"event_id": event, "log_loss": base_loss, "multiclass_brier": 0.5,
         "top1_accuracy": 0.5, "top3_accuracy": 0.9}
        for event, base_loss in (("a", 1.2), ("b", 1.0), ("c", 0.8))
    ]
    improved = [{**row, "log_loss": row["log_loss"] - 0.1} for row in race_metrics]
    rows = []
    for cutoff in (5, 10):
        rows.extend([
            {"cutoff_lap": cutoff, "model": "logistic", "calibration": "none",
             "ablation": "strategy_adds_tyres_pits", "race_level_metrics": race_metrics},
            {"cutoff_lap": cutoff, "model": "logistic", "calibration": "none",
             "ablation": "weather_adds", "race_level_metrics": improved},
        ])

    result = paired_ablation_comparisons(rows, bootstrap_draws=100)[0]

    assert result["eligible_races"] == 3
    assert result["delta_log_loss"] == pytest.approx(-0.1)
    assert result["delta_log_loss_race_cluster_bootstrap_95ci"] == pytest.approx([-0.1, -0.1])


def test_cutoff_clock_builder_excludes_individually_misaligned_openf1_lap(tmp_path):
    archive_root = tmp_path / "archive_laps"
    intervals_root = tmp_path / "intervals"
    detail_root = tmp_path / "openf1"
    archive_2023 = archive_root / "season=2023" / "round=01" / "laps.json"
    archive_2023.parent.mkdir(parents=True)
    detail_path = detail_root / "2023" / "999.json"
    detail_path.parent.mkdir(parents=True)
    archive_rows, openf1_rows = [], []
    start = pd.Timestamp("2023-03-01T00:00:00Z")
    for lap in range(1, 52):
        archive_start = lap * 90_000_000_000
        archive_rows.append({"driver": "44", "lap": lap, "start_ns": archive_start, "end_ns": archive_start + 90_000_000_000})
        lap_start = start + pd.to_timedelta(lap * 90 + (2 if lap == 51 else 0), unit="s")
        openf1_rows.append({
            "driver_number": 44, "lap_number": lap,
            "date_start": lap_start.isoformat(), "lap_duration": 90.0,
        })
    archive_2023.write_text(json.dumps(archive_rows))
    (intervals_root).mkdir()
    (intervals_root / "manifest.json").write_text(json.dumps({"sessions": []}))
    (detail_path).write_text(json.dumps({"session": {"session_key": 999}, "endpoints": {"laps": {"records": openf1_rows}}}))
    stints_path = tmp_path / "stints.parquet"
    pd.DataFrame([{"session_key": 999, "event_id": "2023-01", "season": 2023, "round": 1}]).to_parquet(stints_path)
    driver_map = pd.DataFrame([{"event_id": "2023-01", "driver_number": 44, "driver_id": "alpha"}])

    cutoffs, alignment = build_cutoff_times(driver_map, archive_root, intervals_root, detail_root, stints_path)

    assert alignment["2023-01"] == pytest.approx(0.0)
    assert cutoffs.loc[cutoffs.cutoff_lap.eq(1), "cutoff_utc"].notna().all()
    assert cutoffs.loc[cutoffs.cutoff_lap.eq(51), "cutoff_utc"].isna().all()

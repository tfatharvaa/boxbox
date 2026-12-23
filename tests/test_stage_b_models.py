import pandas as pd

from scripts.models.train_stage_b_models import (
    MODEL_FEATURE_COLUMNS,
    add_outcome_labels,
    checkpoint_pace_change,
    build_next_lap_targets,
)


def snapshot_fixture():
    snapshots = pd.DataFrame([
        {"event_id": "2024-01", "season": 2024, "round": 1, "event_name": "Example GP",
         "cutoff_lap": 2, "driver_id": "alpha", "observed_laps": 2,
         "position_at_cutoff": 1, "mean_lap_time_s": 89.5, "best_lap_time_s": 89.0,
         "last_lap_time_s": 89.0, "lap_time_std_s": 0.5, "target_winner": True},
        {"event_id": "2024-01", "season": 2024, "round": 1, "event_name": "Example GP",
         "cutoff_lap": 2, "driver_id": "bravo", "observed_laps": 2,
         "position_at_cutoff": 2, "mean_lap_time_s": 90.5, "best_lap_time_s": 90.0,
         "last_lap_time_s": 90.0, "lap_time_std_s": 0.5, "target_winner": False},
    ])
    laps = pd.DataFrame([
        {"event_id": "2024-01", "driver_id": driver, "lap_number": number, "lap_time": value}
        for driver, values in {"alpha": [88.0, 89.0, 100.0], "bravo": [90.0, 91.0, 101.0]}.items()
        for number, value in enumerate(values, 1)
    ])
    return snapshots, laps


def test_outcome_labels_stay_outside_model_feature_columns():
    snapshots, _ = snapshot_fixture()
    results = pd.DataFrame([
        {"event_id": "2024-01", "driver_id": "alpha", "position": 1},
        {"event_id": "2024-01", "driver_id": "bravo", "position": 2},
    ])
    labeled = add_outcome_labels(snapshots, results)
    assert labeled["position"].tolist() == [1, 2]
    assert "position" not in MODEL_FEATURE_COLUMNS
    assert "target_winner" not in MODEL_FEATURE_COLUMNS


def test_next_lap_target_is_separate_from_cutoff_features():
    snapshots, laps = snapshot_fixture()
    before = build_next_lap_targets(snapshots, laps, cutoff=2)
    later = laps.copy()
    later.loc[later["lap_number"] == 3, "lap_time"] += 50
    after = build_next_lap_targets(snapshots, later, cutoff=2)

    pd.testing.assert_frame_equal(before[MODEL_FEATURE_COLUMNS], after[MODEL_FEATURE_COLUMNS])
    assert before["target_next_lap_time_s"].tolist() == [100.0, 101.0]
    assert after["target_next_lap_time_s"].tolist() == [150.0, 151.0]


def test_checkpoint_pace_change_uses_current_checkpoint_features_only():
    keys = {"year": 2023, "event_name": "Example GP", "driver": "alpha"}
    current = pd.DataFrame([{
        **keys, "lap_x": 10, "position_x": 1, "session_time_x_seconds": 600.0,
        "gap_to_leader_seconds": 0.0, "lap_time_x_seconds": 90.0, "compound_x": "MEDIUM",
        "tyre_life_x": 8, "stint_x": 1, "fresh_tyre_x": False,
        "pit_in_time_present": False, "pit_out_time_present": False, "track_status_x": 1,
    }])
    following = pd.DataFrame([{**keys, "lap_time_x_seconds": 92.0}])
    changed_future = pd.DataFrame([{**keys, "lap_time_x_seconds": 102.0}])
    before = checkpoint_pace_change(current, following)
    after = checkpoint_pace_change(current, changed_future)

    feature_columns = [column for column in before.columns if column not in {"next_checkpoint_lap_time_s", "target_pace_change_s"}]
    pd.testing.assert_frame_equal(before[feature_columns], after[feature_columns])
    assert before["target_pace_change_s"].tolist() == [2.0]
    assert after["target_pace_change_s"].tolist() == [12.0]


def test_within_stint_pace_proxy_excludes_pit_or_compound_changes():
    current = pd.DataFrame([
        {"year": 2023, "event_name": "Example GP", "driver": driver, "lap_x": 10,
         "position_x": 1, "session_time_x_seconds": 600.0, "gap_to_leader_seconds": 0.0,
         "lap_time_x_seconds": 90.0, "compound_x": "MEDIUM", "tyre_life_x": 8,
         "stint_x": 1, "fresh_tyre_x": False, "pit_in_time_present": False,
         "pit_out_time_present": False, "track_status_x": 1}
        for driver in ["same", "compound-change", "new-stint"]
    ])
    following = pd.DataFrame([
        {"year": 2023, "event_name": "Example GP", "driver": "same", "lap_time_x_seconds": 92.0,
         "compound_x": "MEDIUM", "tyre_life_x": 13, "stint_x": 1},
        {"year": 2023, "event_name": "Example GP", "driver": "compound-change", "lap_time_x_seconds": 95.0,
         "compound_x": "SOFT", "tyre_life_x": 5, "stint_x": 2},
        {"year": 2023, "event_name": "Example GP", "driver": "new-stint", "lap_time_x_seconds": 95.0,
         "compound_x": "MEDIUM", "tyre_life_x": 5, "stint_x": 2},
    ])
    result = checkpoint_pace_change(current, following, same_stint=True)
    assert result["driver"].tolist() == ["same"]
    assert result["target_pace_change_s"].tolist() == [2.0]

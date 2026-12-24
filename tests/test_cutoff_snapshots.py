import json

import duckdb
import pandas as pd
import pytest

from scripts.data.build_analytical_dataset import (
    FEATURE_COLUMNS,
    build_cutoff_snapshots,
    build_dataset,
    create_duckdb,
)


def fixtures():
    results = pd.DataFrame([
        {"season": 2024, "round": 1, "event_name": "Example GP", "driver_id": "alpha", "position": 1},
        {"season": 2024, "round": 1, "event_name": "Example GP", "driver_id": "bravo", "position": 2},
    ])
    laps = pd.DataFrame([
        {"season": 2024, "round": 1, "event_name": "Example GP", "driver_id": driver,
         "lap_number": number, "lap_time": lap_time, "position": position}
        for driver, values in {
            "alpha": [(1, 90.0, 1), (2, 89.0, 1), (3, 88.0, 1)],
            "bravo": [(1, 91.0, 2), (2, 90.0, 2), (3, 89.0, 2)],
        }.items()
        for number, lap_time, position in values
    ])
    return results, laps


def test_snapshot_uses_only_observations_at_or_before_cutoff():
    results, laps = fixtures()
    before = build_cutoff_snapshots(results, laps, [2], "test-version")
    mutated = laps.copy()
    mutated.loc[mutated["lap_number"] == 3, "lap_time"] = 10.0
    mutated.loc[mutated["lap_number"] == 3, "position"] = 99
    after = build_cutoff_snapshots(results, mutated, [2], "test-version")

    feature_cols = [column for column in FEATURE_COLUMNS if column != "target_winner"]
    pd.testing.assert_frame_equal(before[feature_cols], after[feature_cols])
    assert before["observed_laps"].tolist() == [2, 2]
    assert before["mean_lap_time_s"].tolist() == [89.5, 90.5]
    assert "position" not in feature_cols


def test_final_result_is_kept_as_label_only():
    results, laps = fixtures()
    snapshots = build_cutoff_snapshots(results, laps, [1], "test-version")
    reversed_results = results.copy()
    reversed_results["position"] = [2, 1]
    revised = build_cutoff_snapshots(reversed_results, laps, [1], "test-version")
    feature_cols = [column for column in FEATURE_COLUMNS if column != "target_winner"]
    pd.testing.assert_frame_equal(snapshots[feature_cols], revised[feature_cols])
    assert snapshots["target_winner"].tolist() == [True, False]
    assert revised["target_winner"].tolist() == [False, True]


@pytest.mark.parametrize("cutoffs", [[], [0], [-1], [1.5]])
def test_rejects_invalid_cutoffs(cutoffs):
    results, laps = fixtures()
    with pytest.raises(ValueError, match="positive integer"):
        build_cutoff_snapshots(results, laps, cutoffs, "test-version")


def test_rejects_duplicate_event_driver_lap_keys():
    results, laps = fixtures()
    laps = pd.concat([laps, laps.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate event/driver/lap"):
        build_cutoff_snapshots(results, laps, [2], "test-version")


def test_build_is_versioned_reproducible_and_queryable(tmp_path):
    results, laps = fixtures()
    raw_root = tmp_path / "raw"
    event_dir = raw_root / "season=2024" / "round=01-example-gp"
    event_dir.mkdir(parents=True)
    results.to_csv(event_dir / "results.csv", index=False)
    laps.to_csv(event_dir / "laps.csv", index=False)
    (event_dir / "event.json").write_text(json.dumps({
        "status": "complete", "season": 2024, "round": 1,
        "event_date": "2024-03-02", "source": "synthetic fixture",
        "source_schema_version": "fixture-v1", "dump_sha256": "fixture-sha",
    }))
    versions_root = tmp_path / "versions"

    first = build_dataset(raw_root, versions_root, [1, 2])
    first_manifest = json.loads((first / "manifest.json").read_text())
    second = build_dataset(raw_root, tmp_path / "reproduced-versions", [1, 2])
    second_manifest = json.loads((second / "manifest.json").read_text())

    assert first.name == second.name
    assert first_manifest["dataset_version"] == second_manifest["dataset_version"]
    assert first_manifest["files"] == second_manifest["files"]
    assert first_manifest["covered_events"] == ["2024-01"]
    assert first_manifest["snapshot_rows"] == 4
    assert first_manifest["source_records"][0]["source"] == "synthetic fixture"
    assert "target_winner" not in first_manifest["feature_columns"]

    database = first / "analytics.duckdb"
    create_duckdb(first, database)
    connection = duckdb.connect(str(database), read_only=True)
    try:
        assert connection.execute("select count(*) from results").fetchone()[0] == 2
        assert connection.execute("select count(*) from snapshots where cutoff_lap = 2").fetchone()[0] == 2
    finally:
        connection.close()

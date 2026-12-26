import json

import pandas as pd

from scripts.data.build_openf1_tyre_dataset import (
    build_tyre_dataset,
    estimate_stint_slopes,
    expand_tyre_laps,
    normalize_stints,
)
from scripts.models.train_tyre_slope_model import FEATURE_COLUMNS, TARGET_COLUMN, evaluate_slope_model
from scripts.data.ingest_openf1_stints import ingest_year


def test_openf1_stints_join_to_laps_and_estimate_within_stint_slope(tmp_path):
    payload = {
        "source": "OpenF1 public API /v1/stints",
        "year": 2023,
        "sessions": [{
            "session": {
                "year": 2023, "date_start": "2023-03-05T15:00:00+00:00",
                "session_key": 7953, "meeting_key": 1141,
            },
            "stints": [{
                "driver_number": 7, "stint_number": 1, "lap_start": 1, "lap_end": 7,
                "compound": "MEDIUM", "tyre_age_at_start": 2,
            }],
        }],
    }
    (tmp_path / "openf1-stints-2023.json").write_text(json.dumps(payload))
    laps = pd.DataFrame([
        {"event_id": "2023-01", "season": 2023, "round": 1, "event_name": "Bahrain Grand Prix",
         "driver_id": "alpha", "driver_number": 7, "lap_number": lap,
         "lap_time": 90.0 + 0.5 * lap, "position": 1}
        for lap in range(1, 8)
    ])
    results = pd.DataFrame([{"event_id": "2023-01", "event_name": "Bahrain Grand Prix"}])
    base_manifest = {"source_records": [{"event_id": "2023-01", "event_date": "2023-03-05"}]}

    stints, _, coverage = normalize_stints(tmp_path, laps, results, base_manifest)
    tyre_laps, overlap_coverage = expand_tyre_laps(stints, laps)
    slopes = estimate_stint_slopes(tyre_laps)

    assert coverage == {
        "raw_stint_rows": 1, "matched_stint_rows": 1,
        "unmatched_driver_stints": 0, "invalid_stints": 0,
    }
    assert overlap_coverage == {
        "overlap_event_driver_laps": 0,
        "overlap_source_lap_rows_dropped": 0,
        "stints_without_expanded_laps": 0,
        "unexpanded_stint_keys": [],
    }
    assert tyre_laps["tyre_age"].tolist() == [3, 4, 5, 6, 7, 8, 9]
    assert slopes["sample_laps"].tolist() == [5]
    assert abs(slopes["slope_seconds_per_tyre_lap"].iloc[0] - 0.5) < 1e-9


def test_unknown_compound_is_null_but_tyre_age_rows_are_preserved(tmp_path):
    payload = {
        "source": "OpenF1 public API /v1/stints",
        "year": 2023,
        "sessions": [{
            "session": {
                "year": 2023, "date_start": "2023-03-05T15:00:00+00:00",
                "session_key": 7953, "meeting_key": 1141,
            },
            "stints": [{
                "driver_number": 7, "stint_number": 1, "lap_start": 1, "lap_end": 2,
                "compound": " Unknown ", "tyre_age_at_start": 0,
            }],
        }],
    }
    (tmp_path / "openf1-stints-2023.json").write_text(json.dumps(payload))
    laps = pd.DataFrame([{
        "event_id": "2023-01", "season": 2023, "round": 1,
        "event_name": "Bahrain Grand Prix", "driver_id": "alpha",
        "driver_number": 7, "lap_number": lap, "lap_time": 90.0, "position": 1,
    } for lap in (1, 2)])
    results = pd.DataFrame([{"event_id": "2023-01", "event_name": "Bahrain Grand Prix"}])
    source_manifest = {"source_records": [{"event_id": "2023-01", "event_date": "2023-03-05"}]}

    stints, _, coverage = normalize_stints(tmp_path, laps, results, source_manifest)
    tyre_laps, _ = expand_tyre_laps(stints, laps)

    assert coverage["invalid_stints"] == 0
    assert len(tyre_laps) == 2
    assert tyre_laps["compound"].isna().all()
    assert tyre_laps["tyre_age"].tolist() == [1.0, 2.0]


def test_overlapping_stint_ranges_are_quarantined():
    stints = pd.DataFrame([
        {"event_id": "2023-01", "driver_id": "alpha", "driver_number": 7,
         "stint_number": 1, "lap_start": 1, "lap_end": 4, "compound": "SOFT",
         "tyre_age_at_start": 0, "source": "OpenF1"},
        {"event_id": "2023-01", "driver_id": "alpha", "driver_number": 7,
         "stint_number": 2, "lap_start": 4, "lap_end": 6, "compound": "MEDIUM",
         "tyre_age_at_start": 0, "source": "OpenF1"},
    ])
    laps = pd.DataFrame([
        {"event_id": "2023-01", "driver_id": "alpha", "driver_number": 7,
         "lap_number": lap, "lap_time": 90.0, "position": 1, "event_name": "Example GP"}
        for lap in range(1, 7)
    ])
    tyre_laps, coverage = expand_tyre_laps(stints, laps)
    assert coverage["overlap_event_driver_laps"] == 1
    assert coverage["overlap_source_lap_rows_dropped"] == 2
    assert coverage["stints_without_expanded_laps"] == 0
    assert coverage["unexpanded_stint_keys"] == []
    assert 4 not in tyre_laps["lap_number"].tolist()


def test_single_lap_stints_removed_by_overlap_are_counted_as_unexpanded():
    stints = pd.DataFrame([
        {"event_id": "2023-01", "driver_id": "alpha", "driver_number": 7,
         "stint_number": number, "lap_start": 4, "lap_end": 4, "compound": compound,
         "tyre_age_at_start": age, "source": "OpenF1"}
        for number, compound, age in [(1, "INTERMEDIATE", 0), (2, "INTERMEDIATE", 2)]
    ])
    laps = pd.DataFrame([{
        "event_id": "2023-01", "driver_id": "alpha", "driver_number": 7,
        "lap_number": 4, "lap_time": 100.0, "position": 1, "event_name": "Example GP",
    }])

    tyre_laps, coverage = expand_tyre_laps(stints, laps)

    assert tyre_laps.empty
    assert coverage["overlap_event_driver_laps"] == 1
    assert coverage["overlap_source_lap_rows_dropped"] == 2
    assert coverage["stints_without_expanded_laps"] == 2


def test_tyre_slope_model_uses_only_stint_start_features(tmp_path):
    rows = []
    for season in [2023, 2024, 2025, 2026]:
        for index in range(12):
            rows.append({
                "season": season, "compound": "SOFT" if index % 2 else "MEDIUM",
                "driver_id": f"driver-{index % 4}", "tyre_age_at_start": index % 3,
                "lap_start": 1 + index, TARGET_COLUMN: 0.02 * (index % 3) + (0.01 if season == 2026 else 0.0),
            })
    data = pd.DataFrame(rows)
    result = evaluate_slope_model(data, tmp_path, "openf1-tyre-fixture")

    assert TARGET_COLUMN not in FEATURE_COLUMNS
    assert result["chronological_split"] == {"train": [2023, 2024], "validation": [2025], "test": [2026]}
    assert result["results"][-1]["stints"] == 12


def test_openf1_ingest_is_resumable_and_skips_cancelled_sessions(tmp_path, monkeypatch):
    import scripts.data.ingest_openf1_stints as ingest

    calls = []
    class Response:
        status_code = 200
        headers = {}

        def __init__(self, value):
            self.value = value

        def raise_for_status(self):
            return None

        def json(self):
            return self.value

    def get(url, **_):
        calls.append(url)
        if "/sessions?" in url:
            return Response([
                {"year": 2023, "session_key": 1, "is_cancelled": False},
                {"year": 2023, "session_key": 2, "is_cancelled": True},
            ])
        return Response([{"session_key": 1, "compound": "MEDIUM"}])

    monkeypatch.setattr(ingest.requests, "get", get)
    path = ingest_year(2023, tmp_path, delay=0)
    assert len(calls) == 2
    document = json.loads(path.read_text())
    assert len(document["sessions"]) == 1
    assert document["sessions"][0]["stints"][0]["compound"] == "MEDIUM"

    ingest_year(2023, tmp_path, delay=0)
    assert len(calls) == 2


def test_tyre_dataset_build_publishes_versioned_parquet_tables(tmp_path):
    analytical = tmp_path / "analytical"
    analytical.mkdir()
    manifest = {
        "dataset_version": "race-fixture-v1",
        "source_records": [{"event_id": "2023-01", "event_date": "2023-03-05"}],
    }
    (analytical / "manifest.json").write_text(json.dumps(manifest))
    laps = pd.DataFrame([
        {"season": 2023, "round": 1, "event_name": "Bahrain Grand Prix", "driver_id": "alpha",
         "driver_number": 7, "lap_number": lap, "lap_time": 90.0 + 0.5 * lap, "position": 1}
        for lap in range(1, 8)
    ])
    results = pd.DataFrame([{
        "season": 2023, "round": 1, "event_name": "Bahrain Grand Prix",
        "driver_id": "alpha", "driver_number": 7, "position": 1,
    }])
    laps.to_parquet(analytical / "laps.parquet", index=False)
    results.to_parquet(analytical / "results.parquet", index=False)
    source = tmp_path / "source"
    source.mkdir()
    (source / "openf1-stints-2023.json").write_text(json.dumps({
        "source": "OpenF1 public API /v1/stints", "year": 2023,
        "sessions": [{
            "session": {"year": 2023, "date_start": "2023-03-05T15:00:00+00:00", "session_key": 7953, "meeting_key": 1141},
            "stints": [{"driver_number": 7, "stint_number": 1, "lap_start": 1, "lap_end": 7,
                        "compound": "MEDIUM", "tyre_age_at_start": 2}],
        }],
    }))

    version = build_tyre_dataset(analytical, source, tmp_path / "versions")
    built = json.loads((version / "manifest.json").read_text())
    assert built["dataset_version"] == version.name
    assert built["event_count"] == 1
    assert built["stint_rows"] == 1
    assert built["tyre_lap_rows"] == 7
    assert built["slope_rows"] == 1

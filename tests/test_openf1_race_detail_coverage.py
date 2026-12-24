from __future__ import annotations

from scripts.data.report_openf1_race_detail_coverage import summarize_document


def test_report_keeps_interval_gap_semantics_and_counts_field_coverage():
    document = {
        "session": {"year": 2023, "session_key": 7953, "meeting_key": 1141, "country": "Bahrain"},
        "endpoints": {
            "intervals": {"status": "ok", "http_status": 200, "records": [
                {"driver_number": 1, "date": "t1", "interval": 0.0, "gap_to_leader": 0.0},
                {"driver_number": 11, "date": "t2", "interval": 0.6, "gap_to_leader": 18.4},
            ]},
            "laps": {"status": "ok", "http_status": 200, "records": [
                {"lap_number": 1, "duration_sector_1": 25.0, "duration_sector_2": 39.0, "duration_sector_3": 26.0},
            ]},
            "pit": {"status": "no_results", "http_status": 404, "records": []},
        },
    }
    rows, session = summarize_document(document)
    intervals = next(row for row in rows if row["endpoint"] == "intervals")
    laps = next(row for row in rows if row["endpoint"] == "laps")
    assert intervals["records"] == 2
    assert intervals["nonnull_interval"] == 2
    assert intervals["nonnull_gap_to_leader"] == 2
    assert session["intervals_records"] == 2
    assert laps["nonnull_duration_sector_1"] == 1


def test_report_marks_endpoints_not_yet_ingested_explicitly():
    rows, _ = summarize_document({
        "session": {"year": 2024, "session_key": 1},
        "endpoints": {"intervals": {"status": "empty", "records": []}},
    })
    pit = next(row for row in rows if row["endpoint"] == "pit")
    assert pit["status"] == "not_ingested"
    assert pit["records"] == 0

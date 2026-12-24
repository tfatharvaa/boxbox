import pandas as pd

from scripts.simulation.estimate_pit_loss import estimate_stop_residuals
from scripts.simulation.evaluate_s1_pit_scenario import build_same_compound_plan


def _lap(lap: int, time: float, stint: int, *, pit: int = 0, status: str = "1") -> dict:
    return {
        "season": 2024,
        "round": 1,
        "event_name": "Synthetic Grand Prix",
        "driver_id": "driver",
        "lap_number": lap,
        "lap_time": time,
        "stint_number": stint,
        "track_status_code": status,
        "pit_stop_count_on_lap": pit,
        "jolpica_stop_duration_s": 24.0 if pit else None,
        "openf1_lane_duration_s": 24.1 if pit else None,
    }


def test_estimates_in_lap_and_out_lap_residual_against_clean_stints():
    rows = [_lap(lap, 100.0, 1) for lap in range(1, 5)]
    rows.extend([_lap(5, 102.0, 1, pit=1), _lap(6, 122.0, 2)])
    rows.extend(_lap(lap, 98.0, 2) for lap in range(7, 12))

    estimates = estimate_stop_residuals(pd.DataFrame(rows))

    assert len(estimates) == 1
    assert estimates[0]["residual_estimate_s"] == 26.0
    assert estimates[0]["openf1_lane_duration_s"] == 24.1


def test_skips_stops_without_enough_clean_same_stint_laps():
    rows = [_lap(lap, 100.0, 1) for lap in range(2, 5)]
    rows.extend([_lap(5, 102.0, 1, pit=1), _lap(6, 122.0, 2)])
    rows.extend(_lap(lap, 98.0, 2) for lap in range(7, 10))
    rows[0]["track_status_code"] = "4"
    rows[1]["track_status_code"] = "4"

    assert estimate_stop_residuals(pd.DataFrame(rows)) == []


def test_skips_stops_crossing_non_green_pit_laps():
    rows = [_lap(lap, 100.0, 1) for lap in range(1, 5)]
    rows.extend([_lap(5, 102.0, 1, pit=1), _lap(6, 122.0, 2, status="4")])
    rows.extend(_lap(lap, 98.0, 2) for lap in range(7, 12))

    assert estimate_stop_residuals(pd.DataFrame(rows)) == []


def test_pit_scenario_rule_uses_only_cutoff_tyre_age_and_explicit_loss():
    drivers = [
        {"driver_id": "aged", "tyre_age": 18.0},
        {"driver_id": "younger", "tyre_age": 17.0},
        {"driver_id": "unknown", "tyre_age": None},
    ]

    plan = build_same_compound_plan(
        drivers, stop_lap=25, pit_loss_s=22.9, min_tyre_age=18.0
    )

    assert list(plan) == ["aged"]
    assert plan["aged"][0].lap == 25
    assert plan["aged"][0].loss_s == 22.9

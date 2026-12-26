import pytest

from scripts.simulation.evaluate_s1_alternate_compound import build_alternate_compound_plan


def _paired_rows(drivers=3):
    rows = []
    for index, driver_id in enumerate(("aged", "peer-a", "peer-b")[:drivers]):
        offset = index * 0.2
        for compound, fresh, slope, stint in (
            ("MEDIUM", 90.0 + offset, 0.05, 1),
            ("HARD", 89.5 + offset, 0.04, 2),
        ):
            for age in range(1, 4):
                rows.append({
                    "driver_id": driver_id,
                    "lap_number": (stint - 1) * 3 + age,
                    "lap_time": fresh + slope * age,
                    "tyre_age": age,
                    "stint_number": stint,
                    "compound": compound,
                    "pit_stop_count_on_lap": 0,
                    "track_status_code": "1",
                })
    return rows


def test_alternate_compound_plan_uses_paired_cutoff_profiles_and_explicit_adjustments():
    profiles = [{
        "driver_id": "aged",
        "compound": "MEDIUM",
        "tyre_age": 18,
    }]

    plan, evidence = build_alternate_compound_plan(
        profiles,
        _paired_rows(),
        cutoff=20,
        stop_lap=25,
        pit_loss_s=22.9,
    )

    stop = plan["aged"][0]
    assert stop.lap == 25
    assert stop.loss_s == 22.9
    assert stop.compound == "HARD"
    assert stop.pace_delta_s == -0.5
    assert stop.degradation_s_per_lap == pytest.approx(0.04)
    assert evidence["aged"]["paired_driver_count"] == 3


def test_alternate_compound_plan_leaves_insufficient_peer_evidence_unchanged():
    profiles = [{
        "driver_id": "aged",
        "compound": "MEDIUM",
        "tyre_age": 18,
    }]

    plan, evidence = build_alternate_compound_plan(
        profiles,
        _paired_rows(drivers=2),
        cutoff=20,
        stop_lap=25,
        pit_loss_s=22.9,
    )

    assert plan == {}
    assert evidence == {}

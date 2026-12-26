import pytest

from api.services.s1_simulation import (
    PitStop,
    SimulationInputError,
    _driver_profile,
    _explicit_retirement_evidence,
    _clean_laps,
    simulate_s1,
)


def _drivers():
    return [
        {
            "driver_id": "ver", "position": 1, "completed_lap": 5,
            "pace_lap_time_s": 90.0, "pace_sigma_s": 0.8,
            "degradation_s_per_lap": 0.04, "tyre_age": 5,
            "gap_to_leader_s": 0.0, "laps_behind_leader": 0,
        },
        {
            "driver_id": "per", "position": 2, "completed_lap": 5,
            "pace_lap_time_s": 90.3, "pace_sigma_s": 0.8,
            "degradation_s_per_lap": 0.03, "tyre_age": 4,
            "gap_to_leader_s": 1.2, "laps_behind_leader": 0,
        },
    ]


def test_profile_clean_laps_require_explicit_green_status():
    rows = [
        {"lap_number": 1, "lap_time": 90.0, "pit_stop_count_on_lap": 0, "track_status_code": "1"},
        {"lap_number": 2, "lap_time": 90.1, "pit_stop_count_on_lap": 0, "track_status_code": None},
        {"lap_number": 3, "lap_time": 90.2, "pit_stop_count_on_lap": 0, "track_status_code": "None"},
        {"lap_number": 4, "lap_time": 90.3, "pit_stop_count_on_lap": 0, "track_status_code": "4"},
        {"lap_number": 5, "lap_time": 90.4, "pit_stop_count_on_lap": 1, "track_status_code": "1"},
    ]

    assert [row["lap_number"] for row in _clean_laps(rows, cutoff_lap=5)] == [1]


def test_fixed_seed_repeats_and_changed_seed_changes_sampled_continuation():
    first = simulate_s1(_drivers(), cutoff_lap=5, max_lap=30, seed=42, samples=1_000)
    repeated = simulate_s1(_drivers(), cutoff_lap=5, max_lap=30, seed=42, samples=1_000)
    different = simulate_s1(_drivers(), cutoff_lap=5, max_lap=30, seed=43, samples=1_000)

    assert first == repeated
    assert first != different
    assert sum(row["win_probability"] for row in first["results"]) == 1.0
    assert all(0 <= row["podium_probability"] <= 1 for row in first["results"])


def test_seeded_scenarios_use_common_random_numbers_and_apply_explicit_pit_loss():
    drivers = [driver | {"degradation_s_per_lap": 0.0} for driver in _drivers()]
    baseline = simulate_s1(drivers, cutoff_lap=5, max_lap=10, seed=12, samples=500)
    pitted = simulate_s1(
        drivers, cutoff_lap=5, max_lap=10, seed=12, samples=500,
        pit_plan={"ver": [PitStop(lap=7, loss_s=20.0)]},
    )

    before = baseline["results"][0]["remaining_time_distribution_s"]["p50"]
    after = pitted["results"][0]["remaining_time_distribution_s"]["p50"]
    assert after - before == pytest.approx(20.0)
    assert pitted["seed"] == baseline["seed"]


def test_linear_tyre_degradation_increases_projected_time():
    degraded = _drivers()[0]
    constant_pace = degraded | {"degradation_s_per_lap": 0.0}
    degradation_result = simulate_s1([degraded], cutoff_lap=5, max_lap=10, seed=3, samples=100)
    constant_result = simulate_s1([constant_pace], cutoff_lap=5, max_lap=10, seed=3, samples=100)

    degraded_time = degradation_result["results"][0]["remaining_time_distribution_s"]["p50"]
    constant_time = constant_result["results"][0]["remaining_time_distribution_s"]["p50"]
    assert degraded_time > constant_time
    assert degradation_result["results"][0]["expected_finish_position"] == 1.0


def test_each_driver_simulates_only_the_laps_remaining_from_its_own_state():
    driver = _drivers()[0] | {
        "completed_lap": 4,
        "pace_sigma_s": 0.0,
        "degradation_s_per_lap": 0.0,
        "laps_behind_leader": 1,
    }
    two_laps = simulate_s1([driver], cutoff_lap=5, max_lap=6, seed=2, samples=100)
    three_laps = simulate_s1(
        [driver | {"completed_lap": 3, "laps_behind_leader": 2}],
        cutoff_lap=5, max_lap=6, seed=2, samples=100,
    )

    two_lap_time = two_laps["results"][0]["remaining_time_distribution_s"]["p50"]
    three_lap_time = three_laps["results"][0]["remaining_time_distribution_s"]["p50"]
    assert three_lap_time - two_lap_time == pytest.approx(90.0)


def test_cutoff_lap_deficit_is_retained_and_finish_order_is_valid():
    leader, lapped = _drivers()
    lapped |= {
        "pace_lap_time_s": 60.0,
        "pace_sigma_s": 0.0,
        "degradation_s_per_lap": 0.0,
        "laps_behind_leader": 1,
    }
    result = simulate_s1(
        [leader | {"pace_sigma_s": 0.0, "degradation_s_per_lap": 0.0}, lapped],
        cutoff_lap=5, max_lap=6, seed=1, samples=100,
    )

    assert result["results"][0]["driver_id"] == "ver"
    assert result["results"][0]["win_probability"] == 1.0
    assert result["results"][1]["expected_finish_position"] == 2.0
    assert sum(row["expected_finish_position"] for row in result["results"]) == 3.0
    assert any("Retirement risk is not modeled" in item for item in result["assumptions"])


def test_unresolved_stale_state_is_rejected_instead_of_counted_as_a_finisher():
    stalled_driver = _drivers()[1] | {"completed_lap": 2, "laps_behind_leader": 0}
    with pytest.raises(SimulationInputError, match="retirement or timing gap cannot be resolved"):
        simulate_s1(
            [_drivers()[0], stalled_driver],
            cutoff_lap=5, max_lap=10, seed=1, samples=100,
        )


@pytest.mark.parametrize(
    "driver,event,cutoff,expected",
    [
        (
            {"driver_id": "per", "driver_number": 11, "completed_lap": 3},
            {"kind": "race_control", "lap": 4, "driver_number": 11,
             "message": "CAR 11 (PER) WITHDRAWN - GRID CLOSED UP", "source_type": "observed_session",
             "source_time_kind": "utc_timestamp"},
            5, True,
        ),
        (
            {"driver_id": "per", "driver_number": 11, "completed_lap": 3},
            {"kind": "race_control", "lap": 4, "driver_number": 11,
             "message": "CAR 11 (PER) STOPPED AT TURN 10", "source_type": "observed_session",
             "source_time_kind": "utc_timestamp"},
            5, False,
        ),
        (
            {"driver_id": "per", "driver_number": 11, "completed_lap": 3},
            {"kind": "race_control", "lap": 6, "driver_number": 11,
             "message": "CAR 11 (PER) RETIRED", "source_type": "observed_session",
             "source_time_kind": "utc_timestamp"},
            5, False,
        ),
        (
            {"driver_id": "per", "driver_number": 11, "completed_lap": 3},
            {"kind": "race_control", "lap": 4, "driver_number": 44,
             "message": "CAR 44 (HAM) RETIRED", "source_type": "observed_session",
             "source_time_kind": "utc_timestamp"},
            5, False,
        ),
        (
            {"driver_id": "per", "driver_number": 11, "completed_lap": 5},
            {"kind": "race_control", "lap": 4, "driver_number": 11,
             "message": "CAR 11 (PER) RETIRED", "source_type": "observed_session",
             "source_time_kind": "utc_timestamp"},
            5, False,
        ),
        (
            {"driver_id": "per", "driver_number": 11, "completed_lap": 4},
            {"kind": "race_control", "lap": 4, "driver_number": 11,
             "message": "CAR 11 (PER) RETIRED", "source_type": "observed_session",
             "source_time_kind": "utc_timestamp"},
            5, False,
        ),
        (
            {"driver_id": "per", "driver_number": 11, "completed_lap": 3},
            {"kind": "race_control", "lap": 4, "driver_number": 11,
             "message": "CAR 11 (PER) RETIRED", "source_type": "observed_session",
             "source_time_kind": "unknown"},
            5, False,
        ),
    ],
)
def test_explicit_retirement_evidence_is_exact_and_cutoff_bounded(driver, event, cutoff, expected):
    evidence = _explicit_retirement_evidence(driver, [event], cutoff)
    assert (evidence is not None) is expected


def test_thin_current_stint_uses_only_same_race_compound_and_driver_history():
    history = []
    for lap, time in enumerate((91.0, 91.4, 91.3, 91.7), start=1):
        history.append({
            "driver_id": "ver", "lap_number": lap, "lap_time": time,
            "tyre_age": lap, "stint_number": 1, "compound": "MEDIUM",
            "pit_stop_count_on_lap": 0, "track_status_code": "1",
        })
    history.append({
        "driver_id": "ver", "lap_number": 5, "lap_time": 90.2,
        "tyre_age": 1, "stint_number": 2, "compound": "HARD",
        "pit_stop_count_on_lap": 0, "track_status_code": "1",
    })
    race_history = list(history)
    for driver_id, slope in (("per", 0.03), ("ham", 0.04), ("alo", 0.05)):
        for age in range(1, 5):
            race_history.append({
                "driver_id": driver_id, "lap_number": age, "lap_time": 90 + slope * age,
                "tyre_age": age, "stint_number": 1, "compound": "HARD",
                "pit_stop_count_on_lap": 0, "track_status_code": "1",
            })
    driver = {
        "driver_id": "ver", "completed_lap": 5, "stint_number": 2,
        "compound": "HARD", "tyre_age": 1,
    }

    profile = _driver_profile(history, driver, race_history)

    assert profile["observations"] == 1
    assert profile["pace_lap_time_s"] == pytest.approx(90.2)
    assert profile["degradation_s_per_lap"] == pytest.approx(0.04)
    assert profile["degradation_source"] == "same_race_compound_stints"
    assert profile["pace_variation_source"] == "same_driver_prior_stints"
    assert profile["pace_sigma_s"] == pytest.approx(0.75)
    assert profile["pace_sigma_floor_applied"] is True


@pytest.mark.parametrize("overrides", [
    {"pace_lap_time_s": None},
    {"pace_sigma_s": float("nan")},
    {"degradation_s_per_lap": -0.1},
    {"completed_lap": 31},
    {"tyre_age": None},
    {"gap_to_leader_s": None},
    {"laps_behind_leader": None},
])
def test_missing_or_invalid_cutoff_inputs_are_rejected(overrides):
    driver = _drivers()[0] | overrides
    with pytest.raises(SimulationInputError):
        simulate_s1([driver], cutoff_lap=5, max_lap=30, seed=1, samples=100)


def test_pit_plan_requires_future_laps_and_an_explicit_positive_loss():
    with pytest.raises(SimulationInputError, match="ordered after the cutoff"):
        simulate_s1(
            _drivers(), cutoff_lap=5, max_lap=10, seed=1, samples=100,
            pit_plan={"ver": [PitStop(lap=5, loss_s=20.0)]},
        )
    with pytest.raises(SimulationInputError, match="positive explicit loss"):
        simulate_s1(
            _drivers(), cutoff_lap=5, max_lap=10, seed=1, samples=100,
            pit_plan={"ver": [PitStop(lap=7, loss_s=0.0)]},
        )


def test_compound_change_requires_and_uses_explicit_cutoff_safe_profile():
    driver = _drivers()[0] | {"compound": "MEDIUM"}
    with pytest.raises(SimulationInputError, match="explicit pace and degradation"):
        simulate_s1(
            [driver], cutoff_lap=5, max_lap=10, seed=1, samples=100,
            pit_plan={"ver": [PitStop(lap=7, loss_s=20.0, compound="HARD")]},
        )
    changed = simulate_s1(
        [driver], cutoff_lap=5, max_lap=10, seed=1, samples=100,
        pit_plan={"ver": [PitStop(
            lap=7, loss_s=20.0, compound="HARD",
            pace_delta_s=0.3, degradation_s_per_lap=0.02,
        )]},
    )
    baseline = simulate_s1(
        [driver], cutoff_lap=5, max_lap=10, seed=1, samples=100,
    )
    assert changed["results"][0]["remaining_time_distribution_s"]["p50"] > (
        baseline["results"][0]["remaining_time_distribution_s"]["p50"]
    )


def test_sample_count_is_bounded_and_driver_ids_must_be_unique():
    with pytest.raises(SimulationInputError, match="between 100 and 10000"):
        simulate_s1(_drivers(), cutoff_lap=5, max_lap=10, seed=1, samples=10)
    duplicate = _drivers()[1]
    with pytest.raises(SimulationInputError, match="unique"):
        simulate_s1([duplicate, duplicate], cutoff_lap=5, max_lap=10, seed=1, samples=100)
    with pytest.raises(SimulationInputError, match="seed must be"):
        simulate_s1(_drivers(), cutoff_lap=5, max_lap=10, seed=-1, samples=100)


def test_partial_pooling_preserves_pace_and_limits_short_stint_extrapolation():
    from api.services.s1_simulation import _pool_slopes
    rows = [dict(compound="HARD", observations=4, degradation_s_per_lap=v,
                 pace_lap_time_s=90.) for v in (.01, .02, .02, .15)]
    rows.append(dict(rows[0], compound="WET", degradation_s_per_lap=.14))
    pooled = _pool_slopes(rows, 36)
    assert pooled[3]["degradation_s_per_lap"] == pytest.approx(.033)
    assert pooled[3]["pace_lap_time_s"] == 90
    assert rows[3]["degradation_s_per_lap"] == .15
    assert pooled[-1] == rows[-1]


def test_two_prior_laps_estimate_spread_without_fitting_a_trend():
    driver = dict(driver_id="a", completed_lap=4, compound="INTERMEDIATE", stint_number=2, tyre_age=2)
    rows = [dict(driver_id="a", lap_number=i, lap_time=t, track_status_code="1",
                 pit_stop_count_on_lap=0, compound="HARD" if i<3 else "INTERMEDIATE",
                 stint_number=1 if i<3 else 2, tyre_age=1+(i-1)%2)
            for i,t in enumerate([93,95,110,111],1)]
    peers = [dict(rows[-1], driver_id=k, lap_number=i, tyre_age=i, lap_time=109+i*.02)
             for k in "bcd" for i in range(1,4)]
    profile = _driver_profile(rows, driver, peers)
    assert profile["pace_sigma_s"] == pytest.approx(2**.5)
    assert profile["pace_variation_source"] == "same_driver_prior_pair"
    with pytest.raises(SimulationInputError, match="pace variation"):
        _driver_profile(rows[1:]+[dict(rows[0],lap_number=5)],driver,peers)


def test_common_clock_credits_partial_lap_and_allows_follower_to_win():
    leader, follower = _drivers()
    for driver in (leader, follower):
        driver.update(pace_sigma_s=0, degradation_s_per_lap=0, elapsed_since_line_s=0)
    follower.update(completed_lap=4, elapsed_since_line_s=88, pace_lap_time_s=89,
                    laps_behind_leader=1)
    result = simulate_s1([leader, follower], cutoff_lap=5, max_lap=8, seed=1)
    assert result["results"][1]["remaining_time_distribution_s"]["p50"] == 268
    assert result["results"][1]["win_probability"] == 1


def test_seeded_quantiles_preserve_driver_axis():
    rows = simulate_s1(_drivers(), cutoff_lap=5, max_lap=30, seed=42, samples=1000)["results"]
    assert [r["finish_position_distribution"]["p50"] for r in rows] == [1, 2]
    assert rows[0]["remaining_time_distribution_s"] == pytest.approx(
        {"p10": 2257.759526, "p50": 2263.203495, "p90": 2268.036728}
    )


def test_draw_batches_preserve_seeded_results(monkeypatch):
    from api.services import s1_simulation as engine
    options = dict(cutoff_lap=5, max_lap=30, seed=7, samples=1103)
    reference = simulate_s1(_drivers(), **options)
    monkeypatch.setattr(engine, "DRAW_BATCH", 1103)
    assert simulate_s1(_drivers(), **options) == reference

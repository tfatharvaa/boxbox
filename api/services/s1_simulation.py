"""Deterministic Monte Carlo race continuations for the S1 product slice.

This module intentionally models only per-driver pace variation, linear tyre
degradation, explicit scheduled pit loss, and remaining race distance. S2
interactions such as traffic, weather and safety cars are outside this model.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

import numpy as np
import duckdb

from api.services.race_replay import _lap_dataset, get_replay_state

MIN_SAMPLES = 100
MAX_SAMPLES = 10_000
# A small number of clean laps can produce zero or implausibly tiny residual
# spread. This floor was selected on 2019–2022 walk-forward diagnostics.
MIN_PACE_SIGMA_S = 0.75
EXPLICIT_RETIREMENT_MESSAGE = re.compile(
    r"^\s*CAR\s+(?P<number>\d+)\s+\([^)]*\)\s+(?:WITHDRAWN|RETIRED)\b",
    re.IGNORECASE,
)


class SimulationInputError(ValueError):
    """The selected cutoff does not contain enough supported inputs."""


def _explicit_retirement_evidence(
    driver: dict[str, Any],
    events: list[dict[str, Any]],
    cutoff_lap: int,
) -> dict[str, Any] | None:
    """Return only exact, observed, pre-cutoff withdrawal/retirement evidence."""
    driver_number = _number_or_none(driver.get("driver_number"))
    if driver_number is None or not float(driver_number).is_integer():
        return None
    for event in events:
        if event.get("kind") != "race_control":
            continue
        if event.get("source_type") != "observed_session":
            continue
        if event.get("source_time_kind") in {None, "unknown", "modeled_reanalysis"}:
            continue
        event_lap = _number_or_none(event.get("lap"))
        if event_lap is None or event_lap > cutoff_lap:
            continue
        message = str(event.get("message") or "")
        match = EXPLICIT_RETIREMENT_MESSAGE.match(message)
        if match is None:
            continue
        message_number = int(match.group("number"))
        event_number = _number_or_none(event.get("driver_number"))
        if event_number is not None:
            if not float(event_number).is_integer() or int(event_number) != message_number:
                continue
        if int(driver_number) != message_number:
            continue
        completed_lap = _number_or_none(driver.get("completed_lap"))
        if completed_lap is not None and completed_lap >= event_lap:
            continue
        return {
            "lap": int(event_lap),
            "message": message,
            "source": event.get("source"),
            "source_timestamp": event.get("source_timestamp"),
            "source_time_kind": event.get("source_time_kind"),
        }
    return None


def _number_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if np.isfinite(result) else None


@dataclass(frozen=True)
class PitStop:
    lap: int
    loss_s: float
    compound: str | None = None
    pace_delta_s: float | None = None
    degradation_s_per_lap: float | None = None


def _finite_number(value: Any, field: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise SimulationInputError(f"{field} must be a finite number") from error
    if not np.isfinite(number):
        raise SimulationInputError(f"{field} must be a finite number")
    return number


def _validate_inputs(
    drivers: list[dict[str, Any]],
    *,
    cutoff_lap: int,
    max_lap: int,
    seed: int,
    samples: int,
    pit_plan: dict[str, list[PitStop]],
) -> list[dict[str, Any]]:
    if not drivers:
        raise SimulationInputError("at least one driver is required")
    if cutoff_lap < 1 or max_lap < cutoff_lap:
        raise SimulationInputError("race distance must be at or after the selected cutoff")
    if not MIN_SAMPLES <= samples <= MAX_SAMPLES:
        raise SimulationInputError(f"samples must be between {MIN_SAMPLES} and {MAX_SAMPLES}")
    if not 0 <= seed <= 2**32 - 1:
        raise SimulationInputError("seed must be between 0 and 4294967295")

    normalized: list[dict[str, Any]] = []
    seen: set[str] = set()
    for driver in drivers:
        driver_id = str(driver.get("driver_id", ""))
        if not driver_id or driver_id in seen:
            raise SimulationInputError("driver IDs must be present and unique")
        seen.add(driver_id)
        completed_lap = int(driver.get("completed_lap", 0))
        if completed_lap < 1 or completed_lap > cutoff_lap:
            raise SimulationInputError(f"{driver_id} has an invalid completed lap")
        pace = _finite_number(driver.get("pace_lap_time_s"), f"{driver_id} pace")
        sigma = _finite_number(driver.get("pace_sigma_s"), f"{driver_id} pace variation")
        degradation = _finite_number(
            driver.get("degradation_s_per_lap"), f"{driver_id} tyre degradation"
        )
        if pace <= 0 or sigma < 0 or degradation < 0:
            raise SimulationInputError(f"{driver_id} pace inputs are outside valid ranges")
        tyre_age = _finite_number(driver.get("tyre_age"), f"{driver_id} tyre age")
        if tyre_age < 0:
            raise SimulationInputError(f"{driver_id} tyre age cannot be negative")
        gap = _finite_number(driver.get("gap_to_leader_s"), f"{driver_id} leader gap")
        if gap < 0:
            raise SimulationInputError(f"{driver_id} leader gap cannot be negative")
        laps_behind_value = _finite_number(
            driver.get("laps_behind_leader"), f"{driver_id} lap deficit"
        )
        laps_behind = int(laps_behind_value)
        if laps_behind != laps_behind_value:
            raise SimulationInputError(f"{driver_id} lap deficit must be a whole number")
        if laps_behind < 0:
            raise SimulationInputError(f"{driver_id} lap deficit cannot be negative")
        if cutoff_lap - completed_lap > laps_behind:
            raise SimulationInputError(
                f"{driver_id} state is behind the cutoff beyond its reported lap deficit; "
                "retirement or timing gap cannot be resolved"
            )

        stops = sorted(pit_plan.get(driver_id, []), key=lambda stop: stop.lap)
        last_stop_lap = cutoff_lap
        current_compound = driver.get("compound")
        current_degradation = degradation
        for stop in stops:
            if stop.lap <= last_stop_lap or stop.lap > max_lap:
                raise SimulationInputError(
                    f"{driver_id} pit stops must be ordered after the cutoff and within race distance"
                )
            if not np.isfinite(stop.loss_s) or stop.loss_s <= 0:
                raise SimulationInputError("each planned pit stop needs a positive explicit loss")
            if stop.degradation_s_per_lap is not None and (
                not np.isfinite(stop.degradation_s_per_lap) or stop.degradation_s_per_lap < 0
            ):
                raise SimulationInputError("pit stop tyre degradation cannot be negative")
            if stop.compound and stop.compound.casefold() != str(current_compound or "").casefold():
                if stop.pace_delta_s is None or stop.degradation_s_per_lap is None:
                    raise SimulationInputError(
                        "a new compound needs explicit pace and degradation adjustments"
                    )
                if not np.isfinite(stop.pace_delta_s):
                    raise SimulationInputError("compound pace adjustment must be finite")
                current_compound = stop.compound
                current_degradation = stop.degradation_s_per_lap
            last_stop_lap = stop.lap
        normalized.append({
            "driver_id": driver_id,
            "completed_lap": completed_lap,
            "position": int(driver.get("position") or 10_000),
            "pace": pace,
            "sigma": sigma,
            "degradation": degradation,
            "tyre_age": tyre_age,
            "gap": gap,
            "laps_behind": laps_behind,
            "pit_stops": stops,
            "compound": driver.get("compound"),
            "fresh_pace": pace - degradation * tyre_age,
        })
    unknown_drivers = set(pit_plan) - seen
    if unknown_drivers:
        raise SimulationInputError("pit plan contains a driver absent from the cutoff snapshot")
    return normalized


def simulate_s1(
    drivers: list[dict[str, Any]],
    *,
    cutoff_lap: int,
    max_lap: int,
    seed: int,
    samples: int = 1_000,
    pit_plan: dict[str, list[PitStop]] | None = None,
) -> dict[str, Any]:
    """Simulate an S1 continuation using only caller-supplied cutoff state.

    The RNG draws one fixed sample-by-driver-by-lap noise tensor. Reusing the
    same seed and driver order across scenario calls gives common random numbers.
    Drivers retain any lap deficit already present at the cutoff; S1 does not
    model overtaking mechanics or retirement hazards.
    """
    pit_plan = pit_plan or {}
    normalized = _validate_inputs(
        drivers,
        cutoff_lap=cutoff_lap,
        max_lap=max_lap,
        seed=seed,
        samples=samples,
        pit_plan=pit_plan,
    )
    first_future_lap = min(int(driver["completed_lap"]) for driver in normalized) + 1
    future_laps = max_lap - first_future_lap + 1
    rng = np.random.default_rng(seed)
    noise = rng.normal(
        0.0,
        np.asarray([driver["sigma"] for driver in normalized])[None, :, None],
        size=(samples, len(normalized), future_laps),
    )
    total_times = np.zeros((samples, len(normalized)), dtype=np.float64)
    completed_laps = np.asarray(
        [driver["completed_lap"] for driver in normalized], dtype=np.int64
    )

    for driver_index, driver in enumerate(normalized):
        total_times[:, driver_index] = driver["gap"]
        tyre_age = driver["tyre_age"]
        current_compound = driver["compound"]
        current_fresh_pace = driver["fresh_pace"]
        current_degradation = driver["degradation"]
        stops_by_lap = {stop.lap: stop for stop in driver["pit_stops"]}
        first_lap = driver["completed_lap"] + 1
        for offset, lap in enumerate(range(first_lap, max_lap + 1), start=first_lap - first_future_lap):
            stop = stops_by_lap.get(lap)
            if stop is not None:
                total_times[:, driver_index] += stop.loss_s
                tyre_age = 0.0
                if stop.compound and stop.compound.casefold() != str(current_compound or "").casefold():
                    current_fresh_pace = driver["fresh_pace"] + float(stop.pace_delta_s)
                    current_degradation = float(stop.degradation_s_per_lap)
                    current_compound = stop.compound
            tyre_age += 1.0
            lap_time = (
                current_fresh_pace
                + current_degradation * tyre_age
                + noise[:, driver_index, offset]
            )
            total_times[:, driver_index] += np.maximum(lap_time, 1.0)

    finish_laps = max_lap - np.asarray(
        [driver["laps_behind"] for driver in normalized], dtype=np.int64
    )
    # Stable source position breaks exact ties and makes output ordering
    # deterministic without inventing a random tie-breaker.
    source_positions = np.asarray(
        [int(driver.get("position") or 10_000) for driver in normalized], dtype=np.int64
    )
    finish_laps_by_sample = np.broadcast_to(finish_laps, total_times.shape)
    source_positions_by_sample = np.broadcast_to(source_positions, total_times.shape)
    order = np.lexsort(
        (source_positions_by_sample, total_times, -finish_laps_by_sample), axis=1
    )
    positions = np.empty_like(order)
    positions[np.arange(samples)[:, None], order] = np.arange(1, len(normalized) + 1)

    results = []
    for index, driver in enumerate(normalized):
        place = positions[:, index]
        results.append({
            "driver_id": driver["driver_id"],
            "win_probability": float(np.mean(place == 1)),
            "podium_probability": float(np.mean(place <= min(3, len(normalized)))),
            "expected_finish_position": float(np.mean(place)),
            "remaining_time_distribution_s": {
                "p10": float(np.quantile(total_times[:, index], 0.10)),
                "p50": float(np.quantile(total_times[:, index], 0.50)),
                "p90": float(np.quantile(total_times[:, index], 0.90)),
            },
            "finish_position_distribution": {
                "p10": float(np.quantile(place, 0.10)),
                "p50": float(np.quantile(place, 0.50)),
                "p90": float(np.quantile(place, 0.90)),
            },
        })
    return {
        "seed": int(seed),
        "samples": samples,
        "cutoff_lap": cutoff_lap,
        "max_lap": max_lap,
        "results": results,
        "assumptions": [
            "Pace variation is independent normal noise estimated from cutoff-era clean laps.",
            "Tyre degradation is a linear non-negative slope estimated from the current stint.",
            "Each driver keeps their cutoff lap deficit; S1 has no traffic or overtake model.",
            "Retirement risk is not modeled; all drivers present at cutoff continue to race.",
            "Planned stops use explicit pit loss; compound changes require explicit pace and degradation adjustments.",
        ],
    }


def _clean_laps(rows: list[dict[str, Any]], cutoff_lap: int) -> list[dict[str, Any]]:
    clean = []
    for row in rows:
        if int(row["lap_number"]) > cutoff_lap:
            continue
        lap_time = _number_or_none(row.get("lap_time"))
        pit_count = _number_or_none(row.get("pit_stop_count_on_lap"))
        status = row.get("track_status_code")
        status_text = "" if status is None else str(status).strip().lower()
        if (
            lap_time is not None
            and (pit_count is None or pit_count == 0)
            and status_text in {"", "none", "nan", "<na>", "1", "1.0"}
        ):
            clean.append(row | {"lap_time": lap_time})
    return sorted(clean, key=lambda row: int(row["lap_number"]))


def _stint_groups(rows: list[dict[str, Any]]) -> dict[tuple[Any, str | None], list[dict[str, Any]]]:
    groups: dict[tuple[Any, str | None], list[dict[str, Any]]] = {}
    for row in rows:
        stint = _number_or_none(row.get("stint_number"))
        compound = row.get("compound")
        groups.setdefault((stint, compound), []).append(row)
    return groups


def _robust_stint_fit(rows: list[dict[str, Any]]) -> tuple[float, np.ndarray] | None:
    if len(rows) < 3:
        return None
    ages = np.asarray([
        _number_or_none(row.get("tyre_age"))
        if _number_or_none(row.get("tyre_age")) is not None
        else float(row["lap_number"] - rows[0]["lap_number"] + 1)
        for row in rows
    ], dtype=np.float64)
    times = np.asarray([float(row["lap_time"]) for row in rows], dtype=np.float64)
    deltas = ages[None, :] - ages[:, None]
    time_deltas = times[None, :] - times[:, None]
    mask = deltas > 0
    pairwise = time_deltas[mask] / deltas[mask]
    if not len(pairwise):
        return None
    slope = float(np.median(pairwise))
    intercept = float(np.median(times - slope * ages))
    residuals = times - (intercept + slope * ages)
    center = float(np.median(residuals))
    return slope, residuals


def _driver_profile(
    history: list[dict[str, Any]],
    driver: dict[str, Any],
    race_histories: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Estimate parameters from same-stint laps; use only cutoff-era priors."""
    current_stint = _number_or_none(driver.get("stint_number"))
    current_compound = driver.get("compound")
    driver_laps = _clean_laps(history, int(driver["completed_lap"]))
    current_rows = [
        row for row in driver_laps
        if current_stint is None or _number_or_none(row.get("stint_number")) == current_stint
    ]
    if not current_rows and current_stint is not None:
        # A missing stint number is common in older source rows; use the newest
        # compound segment only when it matches the observed current compound.
        same_compound = [row for row in driver_laps if row.get("compound") == current_compound]
        if same_compound:
            newest_lap = max(int(row["lap_number"]) for row in same_compound)
            current_rows = [row for row in same_compound if int(row["lap_number"]) == newest_lap]
    if not current_rows:
        raise SimulationInputError(
            f"{driver['driver_id']} has no clean current-stint lap for S1 pace"
        )

    same_stint_fit = _robust_stint_fit(current_rows)
    if same_stint_fit is not None:
        raw_slope, _ = same_stint_fit
        degradation = float(np.clip(raw_slope, 0.0, 0.15))
        degradation_source = "current_stint"
    else:
        race_rows = _clean_laps(race_histories or [], int(driver["completed_lap"]))
        compound_stints: dict[tuple[str, str, Any], list[dict[str, Any]]] = {}
        for row in race_rows:
            compound = row.get("compound")
            if not compound or compound == current_compound:
                key = (
                    str(row.get("driver_id")),
                    str(compound),
                    _number_or_none(row.get("stint_number")),
                )
                compound_stints.setdefault(key, []).append(row)
        prior_slopes = []
        for rows in compound_stints.values():
            fit = _robust_stint_fit(rows)
            if fit is not None:
                prior_slopes.append(float(np.clip(fit[0], 0.0, 0.15)))
        if len(prior_slopes) < 3:
            raise SimulationInputError(
                f"{driver['driver_id']} has insufficient cutoff-era tyre degradation evidence"
            )
        degradation = float(np.median(prior_slopes))
        degradation_source = "same_race_compound_stints"

    ages = np.asarray([
        _number_or_none(row.get("tyre_age"))
        if _number_or_none(row.get("tyre_age")) is not None
        else float(row["lap_number"] - current_rows[0]["lap_number"] + 1)
        for row in current_rows
    ], dtype=np.float64)
    lap_times = np.asarray([float(row["lap_time"]) for row in current_rows], dtype=np.float64)
    current_age = _number_or_none(driver.get("tyre_age"))
    if current_age is None:
        current_age = float(ages[-1])
    recent = np.arange(max(0, len(current_rows) - 4), len(current_rows))
    pace = float(np.median(
        lap_times[recent] + degradation * (current_age - ages[recent])
    ))

    if same_stint_fit is not None and len(current_rows) >= 3:
        residuals = same_stint_fit[1]
        sigma_source = "current_stint_residuals"
    else:
        by_stint = _stint_groups(driver_laps)
        prior_residuals = []
        for (stint, compound), rows in by_stint.items():
            if stint == current_stint and compound == current_compound:
                continue
            fit = _robust_stint_fit(rows)
            if fit is not None:
                prior_residuals.extend(fit[1].tolist())
        if len(prior_residuals) < 2:
            raise SimulationInputError(
                f"{driver['driver_id']} has insufficient cutoff-era pace variation evidence"
            )
        residuals = np.asarray(prior_residuals, dtype=np.float64)
        sigma_source = "same_driver_prior_stints"
    center = float(np.median(residuals))
    sigma = float(1.4826 * np.median(np.abs(residuals - center)))
    if sigma == 0.0:
        sigma = float(np.std(residuals, ddof=1)) if len(residuals) > 1 else 0.0
    sigma_floor_applied = sigma < MIN_PACE_SIGMA_S
    sigma = max(sigma, MIN_PACE_SIGMA_S)
    return {
        "pace_lap_time_s": pace,
        "pace_sigma_s": sigma,
        "pace_sigma_floor_applied": sigma_floor_applied,
        "degradation_s_per_lap": degradation,
        "observations": len(current_rows),
        "compound": current_compound,
        "degradation_source": degradation_source,
        "pace_variation_source": sigma_source,
    }


def simulate_replay_s1(
    *,
    year: int,
    event: str,
    lap: int,
    seed: int,
    samples: int,
    round_number: int | None = None,
    pit_plan: dict[str, list[PitStop]] | None = None,
    stale_state_policy: str = "reject",
) -> dict[str, Any]:
    """Build pre-cutoff profiles; stale-state inference is opt-in research only."""
    if stale_state_policy not in {"reject", "infer_nonfinisher"}:
        raise SimulationInputError("stale_state_policy must be reject or infer_nonfinisher")
    snapshot = get_replay_state(year, event, lap, round_number)
    directory, version = _lap_dataset()
    query = """
        SELECT driver_id, lap_number, lap_time, tyre_age, stint_number, compound,
               pit_stop_count_on_lap, track_status_code
        FROM read_parquet(?)
        WHERE event_id = ? AND lap_number <= ?
        ORDER BY driver_id, lap_number
    """
    try:
        with duckdb.connect(database=":memory:") as connection:
            rows = connection.execute(
                query, [str(directory / "lap_state.parquet"), snapshot["event_id"], lap]
            ).fetchdf().to_dict(orient="records")
    except (duckdb.Error, OSError) as error:
        raise SimulationInputError("cutoff lap history is unavailable for S1") from error
    history_by_driver: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        history_by_driver.setdefault(str(row["driver_id"]), []).append(row)

    driver_number_counts: dict[int, int] = {}
    for driver in snapshot["drivers"]:
        number = _number_or_none(driver.get("driver_number"))
        if number is not None and float(number).is_integer():
            normalized_number = int(number)
            driver_number_counts[normalized_number] = driver_number_counts.get(normalized_number, 0) + 1

    profiles = []
    excluded_drivers = []
    stale_exclusions = []
    for driver in snapshot["drivers"]:
        completed_lap = int(driver["completed_lap"])
        driver_number = _number_or_none(driver.get("driver_number"))
        retirement_evidence = None
        if (
            driver_number is not None
            and float(driver_number).is_integer()
            and driver_number_counts.get(int(driver_number)) == 1
        ):
            retirement_evidence = _explicit_retirement_evidence(
                driver, snapshot.get("events", []), lap
            )
        if retirement_evidence is not None:
            excluded_drivers.append({
                "driver_id": driver["driver_id"],
                "driver_number": int(driver["driver_number"]),
                "status": "retired_before_cutoff",
                "evidence": retirement_evidence,
            })
            continue
        laps_behind = _number_or_none(driver.get("laps_behind_leader"))
        if laps_behind is None or lap - completed_lap > int(laps_behind):
            if stale_state_policy == "infer_nonfinisher":
                evidence = {
                    "cutoff_lap": lap,
                    "completed_lap": completed_lap,
                    "reported_laps_behind": int(laps_behind) if laps_behind is not None else None,
                    "rule": "reported_laps_behind_missing_or_cutoff_gap_exceeds_reported_lap_deficit",
                }
                stale_exclusions.append({
                    "driver_id": driver["driver_id"],
                    "driver_number": driver.get("driver_number"),
                    "status": "inferred_nonfinisher_for_sensitivity_only",
                    "evidence": evidence,
                })
                continue
            raise SimulationInputError(
                f"{driver['driver_id']} state is behind the cutoff beyond its reported lap deficit; "
                "retirement or timing gap cannot be resolved"
            )
        profile = _driver_profile(
            history_by_driver.get(driver["driver_id"], []), driver, rows
        )
        profiles.append({
            **driver,
            **profile,
        })
    result = simulate_s1(
        profiles,
        cutoff_lap=lap,
        max_lap=snapshot["max_lap"],
        seed=seed,
        samples=samples,
        pit_plan=pit_plan,
    )
    result.update({
        "year": year,
        "round": snapshot["round"],
        "event": event,
        "event_id": snapshot["event_id"],
        "dataset_version": version,
        "model_version": (
            "s1-linear-pace-tyre-v4-sigma-floor-stale-sensitivity"
            if stale_state_policy == "infer_nonfinisher"
            else "s1-linear-pace-tyre-v4-sigma-floor"
        ),
        "stale_state_policy": stale_state_policy,
        "excluded_drivers": excluded_drivers + stale_exclusions,
        "pace_profile_observations": {
            driver["driver_id"]: driver["observations"] for driver in profiles
        },
        "profile_sources": {
            driver["driver_id"]: {
                "degradation": driver["degradation_source"],
                "pace_variation": driver["pace_variation_source"],
                "pace_sigma_floor_applied": driver["pace_sigma_floor_applied"],
            }
            for driver in profiles
        },
    })
    if any(row["degradation_source"] != "current_stint" for row in profiles):
        result["assumptions"].append(
            "Thin current-stint degradation profiles use robust slopes from other same-compound stints already observed in this race."
        )
    if any(row["pace_variation_source"] != "current_stint_residuals" for row in profiles):
        result["assumptions"].append(
            "Thin current-stint pace variation uses this driver's residuals from earlier same-race stints."
        )
    if any(row["pace_sigma_floor_applied"] for row in profiles):
        result["assumptions"].append(
            f"Estimated pace variation below {MIN_PACE_SIGMA_S:.2f} s per lap is floored at that value; the floor was selected on 2019–2022 research diagnostics."
        )
    result["assumptions"].append(
        "Only exact observed-session WITHDRAWN or RETIRED messages with matching driver numbers and reported laps at or before cutoff are excluded; future retirement risk is not modeled."
    )
    if stale_state_policy == "infer_nonfinisher":
        result["assumptions"].append(
            "Research sensitivity only: stale states inconsistent with their reported lap deficit are omitted as inferred non-finishers; this is not a production status rule."
        )
    return result

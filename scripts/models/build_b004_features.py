"""Build cutoff-safe per-driver features for Stage B model comparison."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_CUTOFFS = (5, 10, 15, 20, 25)
FEATURES = [
    "position_at_cutoff", "position_gain_since_start", "gap_to_leader_s",
    "interval_to_ahead_s", "gap_trend_s_per_lap", "mean_lap_time_s",
    "best_lap_time_s", "last_lap_time_s", "rolling3_lap_time_s",
    "lap_time_std_s", "pace_trend_s_per_lap", "pace_delta_last3_vs_prior3_s",
    "sector1_mean_s", "sector2_mean_s", "sector3_mean_s", "sector1_std_s",
    "sector2_std_s", "sector3_std_s", "tyre_age_at_cutoff", "stint_at_cutoff",
    "pit_stops_so_far", "compound_soft", "compound_medium", "compound_hard",
    "compound_intermediate", "compound_wet",
]


def build_features(laps: pd.DataFrame, results: pd.DataFrame,
                   cutoffs: tuple[int, ...] = DEFAULT_CUTOFFS) -> pd.DataFrame:
    required = {"season", "round", "event_name", "driver_id", "lap_number", "lap_time", "position"}
    if not required <= set(laps) or not {"season", "round", "driver_id", "position"} <= set(results):
        raise ValueError("lap or result source is missing required columns")
    if not cutoffs or min(cutoffs) < 1:
        raise ValueError("cutoffs must be positive lap numbers")
    l = laps.copy()
    l["event_id"] = l.season.astype(int).astype(str) + "-" + l["round"].astype(int).map(lambda x: f"{x:02d}")
    r = results.copy()
    r["event_id"] = r.season.astype(int).astype(str) + "-" + r["round"].astype(int).map(lambda x: f"{x:02d}")
    if l.duplicated(["event_id", "driver_id", "lap_number"]).any():
        raise ValueError("duplicate event/driver/lap rows")
    rows = []
    key = ["event_id", "season", "round", "event_name", "driver_id"]
    r = r.set_index(["event_id", "driver_id"])
    for (event_id, season, rnd, event_name, driver), all_laps in l.groupby(key, sort=True, dropna=False):
        for cutoff in cutoffs:
            x = all_laps.loc[all_laps.lap_number <= cutoff].sort_values("lap_number")
            if x.empty or (event_id, driver) not in r.index:
                continue
            times = pd.to_numeric(x.lap_time, errors="coerce").dropna()
            def number(col, index=-1):
                return pd.to_numeric(x[col], errors="coerce").iloc[index] if col in x else np.nan
            compounds = x.get("compound", pd.Series(index=x.index, dtype=object)).dropna()
            status = x.get("track_status", pd.Series(index=x.index, dtype=object)).dropna()
            gaps = pd.to_numeric(x.get("lap_line_gap_to_leader_s", pd.Series(index=x.index, dtype=float)), errors="coerce").dropna()
            intervals = pd.to_numeric(x.get("lap_line_interval_to_ahead_s", pd.Series(index=x.index, dtype=float)), errors="coerce").dropna()
            positions = pd.to_numeric(x.position, errors="coerce").dropna()
            timed = x.assign(_lap_time=pd.to_numeric(x.lap_time, errors="coerce")).dropna(subset=["_lap_time"])
            pace_slope = float(np.polyfit(timed.lap_number.to_numpy(dtype=float), timed._lap_time.to_numpy(dtype=float), 1)[0]) if len(timed) >= 3 else np.nan
            gap_rows = x.assign(_gap=pd.to_numeric(x.get("lap_line_gap_to_leader_s", pd.Series(index=x.index, dtype=float)), errors="coerce")).dropna(subset=["_gap"])
            gap_slope = float(np.polyfit(gap_rows.lap_number.to_numpy(dtype=float), gap_rows._gap.to_numpy(dtype=float), 1)[0]) if len(gap_rows) >= 3 else np.nan
            recent3 = times.tail(3)
            prior3 = times.iloc[-6:-3]
            sector_cols = ["sector1_time_s" if "sector1_time_s" in x else "sector1_time", "sector2_time_s" if "sector2_time_s" in x else "sector2_time", "sector3_time_s" if "sector3_time_s" in x else "sector3_time"]
            sector_values = [pd.to_numeric(x[col], errors="coerce") if col in x else pd.Series(np.nan, index=x.index) for col in sector_cols]
            final_position = pd.to_numeric(pd.Series([r.loc[(event_id, driver), "position"]]), errors="coerce").iloc[0]
            compound = str(compounds.iloc[-1]).upper() if len(compounds) else ""
            rows.append({
                "event_id": event_id, "season": int(season), "round": int(rnd), "event_name": event_name,
                "driver_id": driver, "cutoff_lap": int(cutoff), "observed_laps": len(x),
                "target_winner": bool(pd.notna(final_position) and final_position == 1),
                "target_finish_position": final_position,
                "position_at_cutoff": positions.iloc[-1] if len(positions) else np.nan,
                "position_gain_since_start": positions.iloc[0] - positions.iloc[-1] if len(positions) >= 2 else np.nan,
                "gap_to_leader_s": gaps.iloc[-1] if len(gaps) else np.nan,
                "interval_to_ahead_s": intervals.iloc[-1] if len(intervals) else np.nan,
                "gap_trend_s_per_lap": gap_slope,
                "mean_lap_time_s": times.mean() if len(times) else np.nan,
                "best_lap_time_s": times.min() if len(times) else np.nan,
                "last_lap_time_s": times.iloc[-1] if len(times) else np.nan,
                "rolling3_lap_time_s": times.tail(3).mean() if len(times) else np.nan,
                "lap_time_std_s": times.std(ddof=0) if len(times) else np.nan,
                "pace_trend_s_per_lap": pace_slope,
                "pace_delta_last3_vs_prior3_s": recent3.mean() - prior3.mean() if len(recent3) == 3 and len(prior3) == 3 else np.nan,
                "sector1_mean_s": pd.to_numeric(x.get("sector1_time_s", x.get("sector1_time")), errors="coerce").mean(),
                "sector2_mean_s": pd.to_numeric(x.get("sector2_time_s", x.get("sector2_time")), errors="coerce").mean(),
                "sector3_mean_s": pd.to_numeric(x.get("sector3_time_s", x.get("sector3_time")), errors="coerce").mean(),
                "sector1_std_s": sector_values[0].std(ddof=0), "sector2_std_s": sector_values[1].std(ddof=0), "sector3_std_s": sector_values[2].std(ddof=0),
                "compound_at_cutoff": compound if compound else None,
                "compound_soft": float(compound == "SOFT"), "compound_medium": float(compound == "MEDIUM"),
                "compound_hard": float(compound == "HARD"), "compound_intermediate": float(compound == "INTERMEDIATE"),
                "compound_wet": float(compound == "WET"),
                "tyre_age_at_cutoff": number("tyre_age") if "tyre_age" in x else number("tyre_life"),
                "stint_at_cutoff": number("stint_number") if "stint_number" in x else number("stint"),
                "pit_stops_so_far": int(pd.to_numeric(x.get("pit_stops_to_lap", pd.Series(index=x.index, dtype=float)), errors="coerce").max()) if x.get("pit_stops_to_lap") is not None and pd.to_numeric(x["pit_stops_to_lap"], errors="coerce").notna().any() else int(pd.to_numeric(x.get("pit_in_time", pd.Series(index=x.index, dtype=float)), errors="coerce").notna().sum()),
                "track_status_at_cutoff": status.iloc[-1] if len(status) else None,
            })
    out = pd.DataFrame(rows)
    if out.duplicated(["event_id", "driver_id", "cutoff_lap"]).any():
        raise ValueError("snapshot key is not unique")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lap-state", type=Path, default=Path("data/versions/race-lap-state-v6-35a8f63cef1f8b03/lap_state.parquet"))
    parser.add_argument("--results", type=Path, default=Path("data/versions/race-parquet-v1-17deb502df59f2af/results.parquet"))
    parser.add_argument("--output", type=Path, default=Path("data/experiments/b004/features.parquet"))
    args = parser.parse_args()
    laps, results = pd.read_parquet(args.lap_state), pd.read_parquet(args.results)
    frame = build_features(laps, results)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(args.output, index=False)
    manifest = {"experiment": "B-004", "feature_schema": "b004-cutoff-features-v2", "source_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (args.lap_state, args.results)}, "cutoffs": list(DEFAULT_CUTOFFS), "features": FEATURES, "rows": len(frame), "feature_engineering": {"position": ["position_gain_since_start"], "gaps": ["gap_trend_s_per_lap"], "pace": ["pace_trend_s_per_lap", "pace_delta_last3_vs_prior3_s", "sector_time_means_and_variability"], "strategy": ["tyre_age_at_cutoff", "compound_one_hot", "stint_at_cutoff", "pit_stops_so_far"]}, "weather_and_race_control": "excluded until source UTC and session-relative clocks can be aligned without assuming scheduled session start equals the live timing clock; no future temporal joins", "split": {"model_fit": [2019, 2020, 2021, 2022], "calibration": [2023], "validation": [2024], "test": [2025, 2026]}}
    args.output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"rows={len(frame)} events={frame.event_id.nunique()} output={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

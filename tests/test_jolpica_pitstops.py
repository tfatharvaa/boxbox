from __future__ import annotations

import pandas as pd

from scripts.data.import_jolpica_pitstops import build_pitstop_frame


def test_pitstop_import_maps_driver_lap_and_duration():
    result = build_pitstop_frame(
        2023, 1, "Bahrain Grand Prix", 5,
        pd.DataFrame([{"id": 10, "session_id": 5, "round_entry_id": 20}]),
        pd.DataFrame([{"id": 20, "car_number": 1, "team_driver_id": 30}]),
        pd.DataFrame([{"id": 30, "driver_id": 40}]),
        pd.DataFrame([{"id": 40, "reference": "VER", "abbreviation": "VER", "permanent_car_number": 1}]),
        pd.DataFrame([{"id": 100, "number": 17}]),
        pd.DataFrame([{"session_entry_id": 10, "lap_id": 100, "number": 2, "duration": "00:00:24.036", "local_timestamp": "17:59:17"}]),
    )
    assert len(result) == 1
    assert result.loc[0, "driver_id"] == "VER"
    assert result.loc[0, "lap_number"] == 17
    assert result.loc[0, "stop_number"] == 2
    assert result.loc[0, "stop_duration_s"] == 24.036

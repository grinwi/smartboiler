"""Import of hot-water use from InfluxDB: local time and time-weighted flow."""
import time
from datetime import datetime

import pandas as pd
import pytest

from smartboiler._influx_helpers import fmt_ts
from smartboiler.influx_consumption_importer import fetch_consumption_chunk


@pytest.fixture(autouse=True)
def prague(monkeypatch):
    monkeypatch.setenv("TZ", "Europe/Prague")
    time.tzset()
    yield
    monkeypatch.undo()
    time.tzset()


class _Client:
    """Answers like DataFrameClient: UTC index, 1-minute groups or raw points."""

    def __init__(self, flow_points):
        self.flow_points = flow_points

    def query(self, q):
        minutes = pd.date_range("2026-12-01T05:00Z", "2026-12-01T06:59Z", freq="1min")
        if '"L/min"' in q:
            assert "GROUP BY" not in q
            idx = pd.to_datetime(list(self.flow_points), utc=True)
            return {"L/min": pd.DataFrame({"v": list(self.flow_points.values())}, index=idx)}
        if '"°C"' in q:
            return {"°C": pd.DataFrame({"v": 50.0}, index=minutes)}
        return {"state": pd.DataFrame({"v": "on"}, index=minutes)}


def _import(flow_points, relay="boiler"):
    return fetch_consumption_chunk(
        client=_Client(flow_points), relay_entity=relay, flow_entity="flow",
        water_tmp_entity="water", power_entity="", cold_water_tmp=10.0, boiler_watt=2000,
        meas_state="state", meas_flow="L/min", meas_temp="°C", meas_power="W",
        start=datetime(2026, 12, 1, 6), end=datetime(2026, 12, 1, 8),
    )["consumed_kwh"]


def test_time_limits_are_sent_in_utc():
    assert fmt_ts(datetime(2026, 12, 1, 6)) == "'2026-12-01T05:00:00Z'"


def test_short_draw_is_weighted_by_time_and_stored_in_local_time():
    # 10 s at 6 L/min = 1 L from 10 to 50 °C at 05:30 UTC = 6:30 in Prague
    use = _import({"2026-12-01T05:30:20Z": 6.0, "2026-12-01T05:30:30Z": 0.0})
    assert use[pd.Timestamp("2026-12-01 06:00")] == pytest.approx(4.186 * 40 / 3600)
    assert use[pd.Timestamp("2026-12-01 07:00")] == 0.0


def test_steady_flow_without_new_values_continues():
    # HA stores no repeated values: 3 minutes at 6 L/min are only two points
    use = _import({"2026-12-01T05:30:00Z": 6.0, "2026-12-01T05:33:00Z": 0.0})
    assert use.sum() == pytest.approx(18 * 4.186 * 40 / 3600)


def test_flow_of_a_dead_sensor_ends():
    use = _import({"2026-12-01T05:30:00Z": 6.0, "2026-12-01T06:50:00Z": 0.0})
    assert use.sum() == pytest.approx(30 * 4.186 * 40 / 3600)   # 5 minutes at most


def test_import_works_without_a_relay():
    points = {"2026-12-01T05:30:20Z": 6.0, "2026-12-01T05:30:30Z": 0.0}
    assert _import(points, relay="").sum() == pytest.approx(_import(points).sum())

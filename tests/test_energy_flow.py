"""Tests for the dashboard's energy flow (calculation, history, API route)."""
from unittest.mock import MagicMock, patch

import pytest

from smartboiler import web_server
from smartboiler.energy_flow import HISTORY_SAMPLES, EnergyFlow, calculate_flow
from smartboiler.solax_cloud import SolaxError

# A winter morning: little sun, empty battery, the house runs from the grid.
MORNING = {"MPPTTotalInputPower": 274, "totalActivePower": 305, "batterySOC": 8,
           "dailyYield": 0.4, "dailyACOutput": 0.5, "inverterSN": "SECRET", "online": True}


def _flow(data=MORNING, export_w=-2630.0, capacity=10.0):
    solax = MagicMock()
    solax.realtime.return_value = data
    return EnergyFlow(solax, lambda: export_w, capacity)


def test_import_with_idle_battery():
    f = calculate_flow(MORNING, -2630.0)
    assert f["pv_w"] == 274 and f["grid_w"] == -2630 and f["battery_soc"] == 8
    assert f["battery_w"] == 0 and f["battery_estimated"]   # 31 W is only conversion loss
    assert f["home_w"] == 2935 and not f["grid_sign_suspicious"]


def test_battery_estimated_from_balance():
    assert calculate_flow({"MPPTTotalInputPower": 5000, "totalActivePower": 2000}, 0)["battery_w"] == 3000
    assert calculate_flow({"MPPTTotalInputPower": 0, "totalActivePower": 800}, 0)["battery_w"] == -800


def test_reported_battery_power_is_preferred():
    f = calculate_flow({"MPPTTotalInputPower": 5000, "chargeDischargePower": 3000}, 1500.0)
    assert f["battery_w"] == 3000 and not f["battery_estimated"]
    assert f["home_w"] == 500      # 5000 solar - 3000 battery - 1500 export


@pytest.mark.parametrize("data, export_w", [
    ({}, None), ({"MPPTTotalInputPower": 100}, 0.0), ({"totalActivePower": 100}, None),
    ({"totalActivePower": "n/a"}, 0.0),
])
def test_missing_values_stay_unknown(data, export_w):
    f = calculate_flow(data, export_w)
    assert f["home_w"] is None and f["battery_w"] is None


def test_reversed_grid_sign_is_reported():
    f = calculate_flow(MORNING, 2630.0)
    assert f["grid_sign_suspicious"] and f["home_w"] is None


def test_history_is_limited_to_24h():
    e = _flow()
    for _ in range(HISTORY_SAMPLES + 5):
        e.sample()
    assert len(e.history()) == HISTORY_SAMPLES
    assert e.history()[-1]["battery_soc"] == 8


def test_failed_reading_keeps_history_and_reports_error():
    e = _flow()
    e.sample()
    e.solax.realtime.side_effect = SolaxError("down")
    e.sample()
    d = e.dashboard_data()
    assert d["error"] == "down" and len(d["history"]) == 1 and "flow" not in d


def test_dashboard_data():
    d = _flow().dashboard_data()
    assert d["configured"] and d["flow"]["battery_kwh"] == 0.8
    assert d["today"] == {"pv_kwh": 0.4, "inverter_kwh": 0.5}
    assert d["details"]["totalActivePower"] == 305
    assert "inverterSN" not in d["details"] and "online" not in d["details"]
    assert _flow(capacity=0).dashboard_data()["flow"]["battery_kwh"] is None


@pytest.mark.parametrize("configured", [True, False])
def test_api_route_through_controller(configured):
    from smartboiler.controller import SmartBoilerController
    c = SmartBoilerController.__new__(SmartBoilerController)
    c.energy_flow = _flow() if configured else None
    with patch.object(web_server, "_extra_provider", c._get_extra_data):
        r = web_server.app.test_client().get("/api/energy")
    assert r.status_code == 200 and r.get_json()["configured"] is configured

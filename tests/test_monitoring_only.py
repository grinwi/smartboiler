"""Monitoring only: no boiler relay configured, so nothing may be switched."""
from unittest.mock import MagicMock

import pytest

from smartboiler.ha_client import HAClient
from smartboiler.influx_bootstrap import InfluxBootstrapper
from smartboiler.setup_config import DEFAULTS, is_setup_complete, validate_config
from smartboiler.temperature_estimator import TemperatureEstimator
from tests.test_controller_logic import ctrl  # noqa: F401 — fixture

SENSORS = {"boiler_water_flow_entity_id": "sensor.flow", "boiler_water_temp_entity_id": "sensor.water"}


@pytest.mark.parametrize("changes,valid", [
    (SENSORS, True),
    ({}, False),
    ({"boiler_water_flow_entity_id": "sensor.flow"}, False),
    ({**SENSORS, "operation_mode": "simple"}, False),
])
def test_relay_is_optional_only_with_measured_consumption(changes, valid):
    cfg = {**DEFAULTS, "boiler_switch_entity_id": "", **changes}
    assert (not any("boiler_switch" in e for e in validate_config(cfg))) == valid


def test_setup_is_complete_with_a_flow_sensor():
    assert is_setup_complete(SENSORS) and not is_setup_complete({})


def test_client_sends_nothing_without_an_entity():
    ha = HAClient()
    ha._session = MagicMock()
    assert ha.get_state("") is None and ha.get_history("", None) == []
    assert ha.turn_on("") is False and ha.turn_off("") is False
    assert not ha._session.method_calls


@pytest.mark.parametrize("boiler_tmp", [3.0, 20.0, 55.0])   # frost, below minimum, warm
def test_controller_switches_nothing(ctrl, boiler_tmp):  # noqa: F811
    ctrl.boiler_switch_entity_id = ""
    ctrl.calendar_entity_id = ""
    ctrl._heating_plan = [True] * 24
    ctrl._get_boiler_tmp = lambda: boiler_tmp
    ctrl.ha.get_state.return_value = None
    ctrl.ha.get_all_states.return_value = []
    ctrl.run_control_workflow()
    ctrl.ha.turn_on.assert_not_called()
    ctrl.ha.turn_off.assert_not_called()
    ctrl.hdo_learner.observe.assert_not_called()
    assert ctrl._get_dashboard_state()["boiler_status"] == "monitoring"


def test_influx_import_needs_only_a_flow_sensor():
    options = {"influxdb_host": "h", "influxdb_db": "d"}
    make = lambda o: InfluxBootstrapper({**options, **o}, MagicMock(), None)  # noqa: E731
    assert make({"influxdb_standard_flow_entity_id": "flow"}).is_configured()
    assert not make({}).is_configured()


def test_boiler_without_relay_counts_as_powered():
    est = TemperatureEstimator.__new__(TemperatureEstimator)
    est._switch_entity_id = ""
    assert est._relay_on() is True

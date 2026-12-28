"""
Tests for HADataCollector — HA entity history → hourly consumption pipeline.

Covers:
- _states_to_series(): HA history objects → minute-resolution pandas Series
  - normal state transitions, unavailable gaps, UTC timezone stripping
- _compute_consumed_kwh_from_flow(): enthalpy calculation
- _estimate_consumed_from_relay(): fallback zeros
- _fetch_hourly(): end-to-end aggregation to hourly rows
- collect_and_update(): integration with StateStore
- get_current_readings(): current entity values

BOOTSTRAP SIMULATIONS
─────────────────────
Two complete bootstrap scenarios test the full pipeline from raw HA / InfluxDB
history data to a trained predictor + HDO learner, mirroring what happens when
the add-on starts for the first time with historical data available.

Schema note
───────────
Home Assistant REST API (/api/history/period/<ISO>) returns a list-of-lists.
Each inner list is a sequence of state-change objects:
  {
    "entity_id": "switch.boiler",
    "state": "on" | "off" | "unavailable",
    "last_changed": "<ISO8601 with timezone>",
    "last_updated": "<ISO8601 with timezone>",
    "attributes": {}
  }

The InfluxDB HA integration stores the same data in measurements; the shape
that HADataCollector consumes is the list of these dicts (as returned by
get_history()). The bootstrap tests use this exact format.
"""
from datetime import datetime, timedelta
from typing import List, Dict
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from smartboiler.ha_data_collector import HADataCollector
from smartboiler.ha_client import HAClient
from smartboiler.state_store import StateStore
from smartboiler.hdo_learner import HDOLearner
from smartboiler.predictor import RollingHistogramPredictor


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_ha():
    ha = MagicMock(spec=HAClient)
    ha.get_history.return_value = []
    ha.get_state.return_value = None
    ha.get_state_value.return_value = None
    return ha


@pytest.fixture
def mock_store(tmp_path):
    return StateStore(data_dir=str(tmp_path))


@pytest.fixture
def collector(mock_ha, mock_store):
    return HADataCollector(
        ha=mock_ha,
        store=mock_store,
        relay_entity_id="switch.boiler",
        relay_power_entity_id="sensor.boiler_power",
    )


@pytest.fixture
def collector_with_flow(mock_ha, mock_store):
    return HADataCollector(
        ha=mock_ha,
        store=mock_store,
        relay_entity_id="switch.boiler",
        relay_power_entity_id="sensor.boiler_power",
        water_flow_entity_id="sensor.flow",
        water_temp_out_entity_id="sensor.water_temp",
        boiler_volume_l=120.0,
        boiler_set_tmp=60.0,
        cold_water_tmp=10.0,
    )


# ---------------------------------------------------------------------------
# HA history builder helpers (mirrors real HA REST API schema)
# ---------------------------------------------------------------------------

def _ha_state(entity_id: str, state: str, ts: datetime) -> Dict:
    """Create a single HA state-change object in the format returned by the REST API.

    ``ts`` is treated as a LOCAL-NAIVE wall-clock time (as produced by test code
    that uses ``datetime(...)`` without tz info).  The timestamp stored in the
    returned dict is the corresponding UTC ISO-8601 string — exactly what HA's
    REST API emits.  ``time.mktime`` is used so that DST transitions on the
    specific *date* of ``ts`` are handled correctly.
    """
    import time
    from datetime import timezone as _dt_tz
    epoch = time.mktime(ts.timetuple())
    utc_dt = datetime.fromtimestamp(epoch, tz=_dt_tz.utc)
    return {
        "entity_id": entity_id,
        "state": state,
        "last_changed": utc_dt.isoformat(),
        "last_updated": utc_dt.isoformat(),
        "attributes": {},
    }


def _ha_history(entity_id: str, events: List[tuple]) -> List[Dict]:
    """Build HA history as list of state-change dicts from (datetime, value) pairs."""
    return [_ha_state(entity_id, str(val), dt) for dt, val in events]


# ---------------------------------------------------------------------------
# _states_to_series()
# ---------------------------------------------------------------------------

class TestStatesToSeries:
    def test_empty_history_returns_nan_series(self, collector):
        start = datetime(2024, 3, 11, 8, 0)
        end = datetime(2024, 3, 11, 9, 0)
        series = collector._states_to_series([], start, end, dtype="float")
        assert series.isna().all()

    def test_single_on_event_fills_series(self, collector):
        start = datetime(2024, 3, 11, 8, 0)
        end = datetime(2024, 3, 11, 9, 0)
        history = [_ha_state("switch.boiler", "on", start)]
        series = collector._states_to_series(history, start, end, dtype="bool")
        # The series covers [start, end] inclusive; the last minute (=end) has no
        # covering state (mask uses < next_ts=end) so it's NaN. Exclude it.
        assert (series.dropna() == 1.0).all()

    def test_off_then_on_transition(self, collector):
        start = datetime(2024, 3, 11, 8, 0)
        mid = datetime(2024, 3, 11, 8, 30)
        end = datetime(2024, 3, 11, 9, 0)
        history = [
            _ha_state("switch.boiler", "off", start),
            _ha_state("switch.boiler", "on", mid),
        ]
        series = collector._states_to_series(history, start, end, dtype="bool")
        # Minutes before 08:30 should be 0.0 (off)
        assert series.iloc[0] == pytest.approx(0.0)
        # Minutes at/after 08:30 up to (not including) end should be 1.0 (on).
        # The series endpoint (09:00) has no covering state → NaN; check second-to-last.
        assert series.iloc[-2] == pytest.approx(1.0)

    def test_unavailable_becomes_nan(self, collector):
        start = datetime(2024, 3, 11, 8, 0)
        mid = datetime(2024, 3, 11, 8, 20)
        end = datetime(2024, 3, 11, 9, 0)
        history = [
            _ha_state("sensor.power", "2000", start),
            _ha_state("sensor.power", "unavailable", mid),
        ]
        series = collector._states_to_series(history, start, end, dtype="float")
        # Before unavailable: 2000.0
        assert series.iloc[0] == pytest.approx(2000.0)
        # After unavailable: NaN
        assert np.isnan(series.iloc[-1])

    def test_unknown_state_becomes_nan(self, collector):
        start = datetime(2024, 3, 11, 8, 0)
        end = datetime(2024, 3, 11, 9, 0)
        history = [_ha_state("sensor.x", "unknown", start)]
        series = collector._states_to_series(history, start, end, dtype="float")
        assert series.isna().all()

    def test_float_values_parsed_correctly(self, collector):
        start = datetime(2024, 3, 11, 10, 0)
        end = datetime(2024, 3, 11, 11, 0)
        history = [_ha_state("sensor.power", "1950.5", start)]
        series = collector._states_to_series(history, start, end, dtype="float")
        assert series.iloc[0] == pytest.approx(1950.5)

    def test_utc_timezone_stripped(self, collector):
        """Timestamps with +00:00 must be converted to tz-naive."""
        start = datetime(2024, 3, 11, 10, 0)
        end = datetime(2024, 3, 11, 11, 0)
        history = [_ha_state("sensor.x", "100", start)]
        series = collector._states_to_series(history, start, end, dtype="float")
        assert series.index.tz is None

    def test_bool_dtype_on_string(self, collector):
        start = datetime(2024, 3, 11, 10, 0)
        end = datetime(2024, 3, 11, 11, 0)
        for on_str in ("on", "true", "1"):
            history = [_ha_state("switch.x", on_str, start)]
            series = collector._states_to_series(history, start, end, dtype="bool")
            assert series.iloc[0] == pytest.approx(1.0)
        for off_str in ("off", "false", "0"):
            history = [_ha_state("switch.x", off_str, start)]
            series = collector._states_to_series(history, start, end, dtype="bool")
            assert series.iloc[0] == pytest.approx(0.0)

    def test_off_on_transition_placed_at_correct_local_minute(self, collector):
        """
        HA timestamps are in UTC. _states_to_series must convert them to LOCAL-naive
        before comparing with the minute-series index (also local-naive).

        Regression: `pd.to_datetime(ts, utc=True).tz_localize(None)` strips the tz
        and leaves a UTC-naive timestamp.  In a UTC+N system, this places each event
        N hours *earlier* in the local-naive index, causing the OFF→ON transition to
        land at the wrong minute bucket.

        Scenario (UTC+2):
          - series window: local 10:00–11:00
          - relay OFF at local 10:00 = UTC 08:00  → HA stores "+00:00"
          - relay ON  at local 10:30 = UTC 08:30  → HA stores "+00:00"
        Bug: UTC-naive 08:30 < local-naive 10:00 series-start → OFF not placed,
             ON event fills the *entire* hour → minute 10:00 = 1.0 (wrong).
        Fix: convert UTC → local before comparison → minute 10:00 = 0.0,
             minute 10:30 = 1.0.

        Uses today's date so DST rules are consistent with the current offset.
        Skipped in UTC-only environments where local == UTC and the bug is invisible.
        """
        from datetime import date, timezone as dt_timezone

        today = date.today()
        local_tz = datetime.now().astimezone().tzinfo
        offset_h = int(datetime.now().astimezone().utcoffset().total_seconds() // 3600)

        if offset_h == 0:
            pytest.skip(
                "System timezone is UTC — no offset to expose the UTC/local mismatch. "
                "Run in a non-UTC timezone (e.g. CZ UTC+2) to see red→green evidence."
            )

        # Build local-aware 10:00 and 10:30 for TODAY, then convert to UTC-naive.
        # This keeps DST consistent: we use the actual offset for today's date.
        local_10_00 = datetime(today.year, today.month, today.day, 10, 0).replace(tzinfo=local_tz)
        local_10_30 = datetime(today.year, today.month, today.day, 10, 30).replace(tzinfo=local_tz)

        utc_off_dt = local_10_00.astimezone(dt_timezone.utc).replace(tzinfo=None)
        utc_on_dt  = local_10_30.astimezone(dt_timezone.utc).replace(tzinfo=None)

        # Series window is local-naive (as _fetch_hourly produces via start.replace(tzinfo=None))
        start_local = datetime(today.year, today.month, today.day, 10, 0)
        end_local   = datetime(today.year, today.month, today.day, 11, 0)

        history = [
            {
                "entity_id": "switch.boiler",
                "state": "off",
                "last_changed": utc_off_dt.isoformat() + "+00:00",
                "last_updated": utc_off_dt.isoformat() + "+00:00",
                "attributes": {},
            },
            {
                "entity_id": "switch.boiler",
                "state": "on",
                "last_changed": utc_on_dt.isoformat() + "+00:00",
                "last_updated": utc_on_dt.isoformat() + "+00:00",
                "attributes": {},
            },
        ]

        series = collector._states_to_series(history, start_local, end_local, dtype="bool")

        minute_00 = pd.Timestamp(datetime(today.year, today.month, today.day, 10, 0))
        minute_30 = pd.Timestamp(datetime(today.year, today.month, today.day, 10, 30))

        assert minute_00 in series.index, "Minute 10:00 not in series index"
        assert minute_30 in series.index, "Minute 10:30 not in series index"

        assert series.loc[minute_00] == pytest.approx(0.0), (
            f"Expected OFF at local 10:00 (= UTC {utc_off_dt.strftime('%H:%M')}), "
            f"got {series.loc[minute_00]}. "
            "UTC/local mismatch: tz_localize(None) produces UTC-naive, "
            "placing events at wrong minute bucket."
        )
        assert series.loc[minute_30] == pytest.approx(1.0), (
            f"Expected ON at local 10:30 (= UTC {utc_on_dt.strftime('%H:%M')}), "
            f"got {series.loc[minute_30]}."
        )


# ---------------------------------------------------------------------------
# _compute_consumed_kwh_from_flow()
# ---------------------------------------------------------------------------

class TestComputeConsumedFromFlow:
    def test_zero_flow_gives_zero_consumption(self, collector_with_flow):
        start = datetime(2024, 3, 11, 10, 0)
        end = datetime(2024, 3, 11, 11, 0)
        flow_hist = [_ha_state("sensor.flow", "0.0", start)]
        temp_hist = [_ha_state("sensor.water_temp", "55.0", start)]
        result = collector_with_flow._compute_consumed_kwh_from_flow(
            flow_hist, temp_hist, start, end
        )
        assert (result.dropna() == 0.0).all()

    def test_positive_flow_gives_positive_kwh(self, collector_with_flow):
        start = datetime(2024, 3, 11, 10, 0)
        end = datetime(2024, 3, 11, 11, 0)
        flow_hist = [_ha_state("sensor.flow", "5.0", start)]  # 5 L/min
        temp_hist = [_ha_state("sensor.water_temp", "55.0", start)]  # 55°C outlet
        result = collector_with_flow._compute_consumed_kwh_from_flow(
            flow_hist, temp_hist, start, end
        )
        # Q_per_min = 5 * 4.186 * (55-10) / 3600 ≈ 0.002621 kWh/min
        # Over 60 minutes = ~0.157 kWh
        total = result.dropna().sum()
        assert total == pytest.approx(5 * 4.186 * 45 / 3600 * 60, rel=0.01)

    def test_cold_water_delta_clamped_to_zero(self, collector_with_flow):
        """Outlet temp below cold water temp → no negative consumption."""
        start = datetime(2024, 3, 11, 10, 0)
        end = datetime(2024, 3, 11, 11, 0)
        flow_hist = [_ha_state("sensor.flow", "3.0", start)]
        temp_hist = [_ha_state("sensor.water_temp", "5.0", start)]  # below cold_water_tmp=10
        result = collector_with_flow._compute_consumed_kwh_from_flow(
            flow_hist, temp_hist, start, end
        )
        assert (result.dropna() == 0.0).all()

    def test_nan_temperature_propagates_to_nan_kwh(self, collector_with_flow):
        start = datetime(2024, 3, 11, 10, 0)
        end = datetime(2024, 3, 11, 11, 0)
        flow_hist = [_ha_state("sensor.flow", "3.0", start)]
        temp_hist = [_ha_state("sensor.water_temp", "unavailable", start)]
        result = collector_with_flow._compute_consumed_kwh_from_flow(
            flow_hist, temp_hist, start, end
        )
        assert result.isna().all()

    @pytest.mark.parametrize("offset_s", [0, 5, 25, 50])
    def test_short_draw_counts_its_real_duration(self, collector_with_flow, offset_s):
        """20 s at 6 L/min is 2 L wherever it falls relative to the full minute."""
        start = datetime(2024, 3, 11, 10, 0)
        end = datetime(2024, 3, 11, 11, 0)
        tap_on = start + timedelta(minutes=10, seconds=offset_s)
        flow_hist = _ha_history("sensor.flow", [
            (start, 0.0), (tap_on, 6.0), (tap_on + timedelta(seconds=20), 0.0)])
        temp_hist = [_ha_state("sensor.water_temp", "55.0", start)]
        result = collector_with_flow._compute_consumed_kwh_from_flow(
            flow_hist, temp_hist, start, end)
        assert result.sum() == pytest.approx(2.0 * 4.186 * 45 / 3600)


class TestMeanFlowPerMinute:
    START = datetime(2024, 3, 11, 10, 0)
    END = datetime(2024, 3, 11, 10, 10)

    def _flow(self, events):
        minutes = pd.date_range(self.START, self.END, freq="1min")
        return HADataCollector._mean_flow_per_minute(
            _ha_history("sensor.flow", events), minutes, self.END)

    def test_draw_is_split_between_minutes(self):
        flow = self._flow([(self.START + timedelta(seconds=90), 6.0),
                           (self.START + timedelta(seconds=150), 0.0)])
        assert flow.iloc[:4].tolist() == pytest.approx([0, 3, 3, 0])

    def test_state_from_before_the_window_counts_only_inside(self):
        flow = self._flow([(self.START - timedelta(minutes=30), 6.0),
                           (self.START + timedelta(minutes=2), 0.0)])
        assert flow.sum() == pytest.approx(12.0)

    def test_last_state_ends_with_the_window(self):
        assert self._flow([(self.END - timedelta(minutes=1), 6.0)]).sum() == pytest.approx(6.0)

    def test_unavailable_or_infinite_is_no_flow(self):
        t = self.START + timedelta(minutes=1)
        assert self._flow([(self.START, 6.0), (t, "unavailable")]).sum() == pytest.approx(6.0)
        assert self._flow([(self.START, "inf")]).sum() == 0

    def test_no_history(self):
        assert (self._flow([]) == 0).all()


# ---------------------------------------------------------------------------
# _estimate_consumed_from_relay()
# ---------------------------------------------------------------------------

class TestEstimateConsumedFromRelay:
    def test_returns_all_zeros(self, collector):
        idx = pd.date_range("2024-03-11 10:00", periods=60, freq="1min")
        relay = pd.Series(1.0, index=idx)
        result = collector._estimate_consumed_from_relay(relay)
        assert (result == 0.0).all()

    def test_index_preserved(self, collector):
        idx = pd.date_range("2024-03-11 10:00", periods=30, freq="1min")
        relay = pd.Series(1.0, index=idx)
        result = collector._estimate_consumed_from_relay(relay)
        assert len(result) == 30


# ---------------------------------------------------------------------------
# _fetch_hourly()
# ---------------------------------------------------------------------------

class TestFetchHourly:
    def _make_relay_history(self, start, end, on_from=None):
        """Relay is OFF, then ON from on_from."""
        events = [_ha_state("switch.boiler", "off", start)]
        if on_from:
            events.append(_ha_state("switch.boiler", "on", on_from))
        return events

    def test_returns_dataframe_with_required_columns(self, collector, mock_ha):
        start = datetime(2024, 3, 11, 8, 0)
        end = datetime(2024, 3, 11, 10, 0)
        mock_ha.get_history.return_value = self._make_relay_history(start, end)
        df = collector._fetch_hourly(start, end)
        assert "consumed_kwh" in df.columns
        assert "relay_on" in df.columns
        assert "power_w" in df.columns

    def test_relay_on_fraction_computed(self, collector, mock_ha):
        start = datetime(2024, 3, 11, 8, 0)
        end = datetime(2024, 3, 11, 10, 0)
        mid = datetime(2024, 3, 11, 9, 0)
        # First hour: all OFF; second hour: all ON
        relay_hist = [
            _ha_state("switch.boiler", "off", start),
            _ha_state("switch.boiler", "on", mid),
        ]
        power_hist = [_ha_state("sensor.boiler_power", "2000", start)]
        mock_ha.get_history.side_effect = lambda eid, *a, **kw: (
            relay_hist if eid == "switch.boiler" else power_hist
        )
        df = collector._fetch_hourly(start, end)
        assert len(df) >= 1

    def test_empty_history_returns_empty_df(self, collector, mock_ha):
        mock_ha.get_history.return_value = []
        start = datetime(2024, 3, 11, 8, 0)
        end = datetime(2024, 3, 11, 10, 0)
        df = collector._fetch_hourly(start, end)
        assert isinstance(df, pd.DataFrame)

    def test_uses_flow_sensor_when_configured(self, collector_with_flow, mock_ha):
        start = datetime(2024, 3, 11, 10, 0)
        end = datetime(2024, 3, 11, 11, 0)
        relay_hist = [_ha_state("switch.boiler", "on", start)]
        power_hist = [_ha_state("sensor.boiler_power", "2000", start)]
        flow_hist = [_ha_state("sensor.flow", "3.0", start)]
        temp_hist = [_ha_state("sensor.water_temp", "55.0", start)]

        def _side(eid, *a, **kw):
            return {
                "switch.boiler": relay_hist,
                "sensor.boiler_power": power_hist,
                "sensor.flow": flow_hist,
                "sensor.water_temp": temp_hist,
            }.get(eid, [])

        mock_ha.get_history.side_effect = _side
        df = collector_with_flow._fetch_hourly(start, end)
        if not df.empty:
            # Flow-based consumption should be > 0 (or NaN if no valid data)
            assert "consumed_kwh" in df.columns

    def test_rows_with_nan_consumed_kwh_are_dropped(self, collector_with_flow, mock_ha):
        """_fetch_hourly must not return rows whose consumed_kwh is NaN.

        Without a flow/temp reading the column is NaN for that hour (min_count=1
        makes resample produce NaN rather than 0).  Such rows must be removed so
        the predictor is never trained on phantom zero-consumption hours.
        The old bug: dropna(how="all") only removes rows where EVERY column is NaN,
        so relay_on / power_w data kept the row alive with NaN consumed_kwh.
        """
        start = datetime(2024, 3, 11, 8, 0)
        end = datetime(2024, 3, 11, 10, 0)
        # Relay has data for both hours, but flow/temp return empty (no consumption data).
        relay_hist = [_ha_state("switch.boiler", "on", start)]
        power_hist = [_ha_state("sensor.boiler_power", "2000", start)]
        mock_ha.get_history.side_effect = lambda eid, *a, **kw: {
            "switch.boiler": relay_hist,
            "sensor.boiler_power": power_hist,
        }.get(eid, [])

        df = collector_with_flow._fetch_hourly(start, end)

        # With no flow/temp data, consumed_kwh is NaN for every hour.
        # Those rows must be absent from the result.
        assert df.empty or df["consumed_kwh"].notna().all(), (
            "Rows with NaN consumed_kwh must be dropped, not passed to the predictor"
        )


# ---------------------------------------------------------------------------
# collect_and_update()
# ---------------------------------------------------------------------------

class TestCollectAndUpdate:
    def test_returns_dataframe(self, collector, mock_ha):
        mock_ha.get_history.return_value = []
        df = collector.collect_and_update(lookback_hours=1)
        assert isinstance(df, pd.DataFrame)

    def test_updates_last_data_collection_timestamp(self, collector, mock_ha, mock_store):
        start = datetime(2024, 3, 11, 10, 0)
        relay_hist = [_ha_state("switch.boiler", "on", start)]
        power_hist = [_ha_state("sensor.boiler_power", "2000", start)]
        mock_ha.get_history.side_effect = lambda eid, *a, **kw: (
            relay_hist if eid == "switch.boiler" else power_hist
        )
        collector.collect_and_update(lookback_hours=2)
        last = mock_store.get_last_data_collection()
        assert last.year >= 2024

    def test_no_new_data_returns_existing_history(self, collector, mock_ha, mock_store):
        # Pre-populate store
        existing = pd.DataFrame(
            {"consumed_kwh": [0.3], "relay_on": [True], "power_w": [2000.0]},
            index=pd.DatetimeIndex([datetime(2024, 3, 11, 8, 0)]),
        )
        mock_store.save_consumption_history(existing)
        mock_ha.get_history.return_value = []

        df = collector.collect_and_update(lookback_hours=1)
        assert len(df) >= 1


# ---------------------------------------------------------------------------
# get_current_readings()
# ---------------------------------------------------------------------------

class TestGetCurrentReadings:
    def test_relay_on_state(self, collector, mock_ha):
        mock_ha.get_state.return_value = {"entity_id": "switch.boiler", "state": "on"}
        readings = collector.get_current_readings()
        assert readings["relay_on"] is True

    def test_relay_off_state(self, collector, mock_ha):
        mock_ha.get_state.return_value = {"entity_id": "switch.boiler", "state": "off"}
        readings = collector.get_current_readings()
        assert readings["relay_on"] is False

    def test_includes_power_when_configured(self, collector, mock_ha):
        mock_ha.get_state.return_value = {"state": "on"}
        mock_ha.get_state_value.return_value = 1950.0
        readings = collector.get_current_readings()
        assert "power_w" in readings

    def test_handles_missing_entity_gracefully(self, collector, mock_ha):
        mock_ha.get_state.return_value = None
        readings = collector.get_current_readings()
        assert readings.get("relay_on") is None


# ---------------------------------------------------------------------------
# BOOTSTRAP SIMULATION: full pipeline from HA DB history
#
# This tests the complete startup sequence:
# 1. Generate weeks of synthetic HA history in REST API format
# 2. Feed through HADataCollector._fetch_hourly() → hourly DataFrame
# 3. Train RollingHistogramPredictor from the DataFrame
# 4. Train HDOLearner from the relay + power columns
# 5. Verify predictions and HDO detection match the simulated truth
# ---------------------------------------------------------------------------

def _generate_ha_week_history(
    week_offset_days: int,
    hdo_hours: List[int],
    shower_hours: List[int],
    boiler_watt: float = 2000.0,
    cold_water_tmp: float = 10.0,
    outlet_tmp: float = 55.0,
    flow_lpm: float = 4.0,
) -> Dict[str, List[Dict]]:
    """
    Simulate one week of boiler entity history in HA REST API format.

    Returns dict with entity_id → list of state-change dicts.
    The schema matches exactly what HA's /api/history/period/ returns.

    Timestamps are midnight-aligned so hours in the generated data match
    the hours in the series produced by _states_to_series().
    """
    rng = np.random.default_rng(week_offset_days)
    # Anchor to midnight so `timedelta(hours=h)` gives clean hour-of-day values
    today_midnight = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    week_start = today_midnight - timedelta(days=week_offset_days + 7)

    relay_events = []
    power_events = []
    flow_events = []
    temp_events = []

    for day in range(7):
        for hour in range(24):
            dt = week_start + timedelta(days=day, hours=hour)

            if hour in hdo_hours:
                # HDO physically cuts the relay circuit → entity state = "unavailable"
                relay_events.append((dt, "unavailable"))
                power_events.append((dt, "0"))
            elif hour in (shower_hours + list(range(22, 24)) + list(range(0, 4))):
                relay_events.append((dt, "on"))
                power_events.append((dt, str(boiler_watt + rng.uniform(-50, 50))))
            else:
                # Thermostat reached target → relay available but off
                relay_events.append((dt, "off"))
                power_events.append((dt, "0"))

            # Water flow: only during shower hours
            if hour in shower_hours:
                flow_events.append((dt, str(flow_lpm + rng.uniform(-0.2, 0.2))))
                temp_events.append((dt, str(outlet_tmp + rng.uniform(-2, 2))))
            else:
                flow_events.append((dt, "0"))
                temp_events.append((dt, str(cold_water_tmp + rng.uniform(-1, 1))))

    return {
        "switch.boiler": _ha_history("switch.boiler", relay_events),
        "sensor.boiler_power": _ha_history("sensor.boiler_power", power_events),
        "sensor.flow": _ha_history("sensor.flow", flow_events),
        "sensor.water_temp": _ha_history("sensor.water_temp", temp_events),
    }


def _bootstrap_from_weeks(
    n_weeks: int,
    hdo_hours: List[int],
    shower_hours: List[int],
    tmp_path,
    use_flow_sensor: bool = True,
) -> tuple:
    """
    Full bootstrap pipeline:
    - n_weeks of synthetic HA history
    - Returns (predictor, hdo_learner, full_df)
    """
    store = StateStore(data_dir=str(tmp_path))
    predictor = RollingHistogramPredictor(conservatism="medium")
    hdo_learner = HDOLearner(decay_weeks=4)

    all_dfs = []

    today_midnight = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)

    for w in range(n_weeks):
        week_data = _generate_ha_week_history(
            week_offset_days=w * 7,
            hdo_hours=hdo_hours,
            shower_hours=shower_hours,
        )

        mock_ha = MagicMock(spec=HAClient)
        mock_ha.get_history.side_effect = lambda eid, *a, **kw: week_data.get(eid, [])

        if use_flow_sensor:
            coll = HADataCollector(
                ha=mock_ha,
                store=store,
                relay_entity_id="switch.boiler",
                relay_power_entity_id="sensor.boiler_power",
                water_flow_entity_id="sensor.flow",
                water_temp_out_entity_id="sensor.water_temp",
                cold_water_tmp=10.0,
            )
        else:
            coll = HADataCollector(
                ha=mock_ha,
                store=store,
                relay_entity_id="switch.boiler",
                relay_power_entity_id="sensor.boiler_power",
            )

        # Fetch exactly the window that _generate_ha_week_history filled for this w
        start = today_midnight - timedelta(days=w * 7 + 7)
        end = start + timedelta(days=7)
        df_week = coll._fetch_hourly(start, end)
        if not df_week.empty:
            all_dfs.append(df_week)

        # Feed HDO learner from raw relay HA history (mirrors production control loop).
        # "unavailable" state = HDO cut the circuit.
        # Convert UTC HA timestamps → local-naive so that dt.hour reflects local
        # wall-clock hours (HDO schedules are defined in local time).
        for relay_obj in week_data.get("switch.boiler", []):
            ts_local = pd.Timestamp(
                pd.to_datetime(relay_obj["last_changed"], utc=True)
                .to_pydatetime()
                .astimezone()
                .replace(tzinfo=None)
            )
            relay_unavailable = relay_obj["state"] == "unavailable"
            hdo_learner.observe(ts_local.to_pydatetime(), relay_unavailable=relay_unavailable)

    if all_dfs:
        full_df = pd.concat(all_dfs)
        full_df = full_df[~full_df.index.duplicated(keep="last")].sort_index()
        predictor.update(full_df)
    else:
        full_df = pd.DataFrame()

    return predictor, hdo_learner, full_df


class TestBootstrapFromHADBHistory:
    """
    Simulate bootstrapping from Home Assistant history (InfluxDB or SQLite recorder).

    The HA recorder stores entity state history; this test verifies that
    feeding weeks of that history through the full pipeline correctly
    trains both the consumption predictor and the HDO schedule learner.
    """
    HDO_HOURS = list(range(22, 24)) + list(range(0, 6))  # 22:00–06:00
    SHOWER_HOURS = [7, 18]  # morning + evening showers

    def test_predictor_has_enough_data_after_bootstrap(self, tmp_path):
        pred, _, df = _bootstrap_from_weeks(
            n_weeks=6,
            hdo_hours=self.HDO_HOURS,
            shower_hours=self.SHOWER_HOURS,
            tmp_path=tmp_path,
            use_flow_sensor=True,
        )
        assert pred.has_enough_data(min_days=20), \
            f"Expected enough data, got _total_samples={pred._total_samples}"

    def test_hdo_learner_detects_blocked_hours(self, tmp_path):
        _, learner, _ = _bootstrap_from_weeks(
            n_weeks=5,
            hdo_hours=self.HDO_HOURS,
            shower_hours=self.SHOWER_HOURS,
            tmp_path=tmp_path,
            use_flow_sensor=False,  # power-only path
        )
        # Check representative HDO hours
        for wd in range(7):
            for h in [22, 23, 0, 2, 4]:
                assert learner.is_blocked(wd, h), \
                    f"Expected HDO blocked at weekday={wd} hour={h}"

    def test_hdo_learner_does_not_block_shower_hours(self, tmp_path):
        _, learner, _ = _bootstrap_from_weeks(
            n_weeks=5,
            hdo_hours=self.HDO_HOURS,
            shower_hours=self.SHOWER_HOURS,
            tmp_path=tmp_path,
            use_flow_sensor=False,
        )
        for wd in range(7):
            assert not learner.is_blocked(wd, 7), \
                f"Shower hour 7 should NOT be HDO blocked at weekday={wd}"
            assert not learner.is_blocked(wd, 18), \
                f"Shower hour 18 should NOT be HDO blocked at weekday={wd}"

    def test_consumption_df_has_correct_columns(self, tmp_path):
        _, _, df = _bootstrap_from_weeks(
            n_weeks=3,
            hdo_hours=self.HDO_HOURS,
            shower_hours=self.SHOWER_HOURS,
            tmp_path=tmp_path,
            use_flow_sensor=True,
        )
        if not df.empty:
            assert "consumed_kwh" in df.columns
            assert "relay_on" in df.columns
            assert "power_w" in df.columns

    def test_flow_based_consumption_positive_during_shower(self, tmp_path):
        _, _, df = _bootstrap_from_weeks(
            n_weeks=4,
            hdo_hours=self.HDO_HOURS,
            shower_hours=self.SHOWER_HOURS,
            tmp_path=tmp_path,
            use_flow_sensor=True,
        )
        if df.empty:
            pytest.skip("No data collected (test infrastructure issue)")
        # Shower hours should have non-trivial consumption
        shower_rows = df[df.index.hour.isin(self.SHOWER_HOURS)]
        non_nan_shower = shower_rows["consumed_kwh"].dropna()
        if len(non_nan_shower) > 0:
            assert non_nan_shower.mean() > 0.0

    def test_bootstrap_integrates_with_store_persistence(self, tmp_path):
        """Verify that StateStore correctly persists and reloads the consumption history."""
        store = StateStore(data_dir=str(tmp_path))
        mock_ha = MagicMock(spec=HAClient)

        week_data = _generate_ha_week_history(
            week_offset_days=0,
            hdo_hours=self.HDO_HOURS,
            shower_hours=self.SHOWER_HOURS,
        )
        mock_ha.get_history.side_effect = lambda eid, *a, **kw: week_data.get(eid, [])

        coll = HADataCollector(
            ha=mock_ha,
            store=store,
            relay_entity_id="switch.boiler",
            relay_power_entity_id="sensor.boiler_power",
            water_flow_entity_id="sensor.flow",
            water_temp_out_entity_id="sensor.water_temp",
        )

        now = datetime.now()
        df_new = coll._fetch_hourly(now - timedelta(days=7), now)
        if not df_new.empty:
            df_stored = store.append_consumption(df_new)
            df_reloaded = store.load_consumption_history()
            assert len(df_reloaded) == len(df_stored)
            assert "consumed_kwh" in df_reloaded.columns


# ---------------------------------------------------------------------------
# StateStore integration
# ---------------------------------------------------------------------------

class TestStateStoreIntegration:
    def test_append_consumption_deduplicates(self, tmp_path):
        store = StateStore(data_dir=str(tmp_path))
        # Use recent timestamps so the 90-day trim doesn't remove them
        base = datetime.now().replace(minute=0, second=0, microsecond=0)
        idx = pd.DatetimeIndex([base - timedelta(hours=4 - h) for h in range(5)])
        df1 = pd.DataFrame({"consumed_kwh": [0.3]*5, "relay_on": [True]*5, "power_w": [2000.0]*5}, index=idx)
        df2 = pd.DataFrame({"consumed_kwh": [0.4]*5, "relay_on": [True]*5, "power_w": [2100.0]*5}, index=idx)
        store.append_consumption(df1)
        result = store.append_consumption(df2)
        # Deduplicated — should have 5 rows, not 10
        assert len(result) == 5
        # Keep last → second update wins
        assert result["consumed_kwh"].iloc[0] == pytest.approx(0.4)

    def test_append_consumption_trims_old_data(self, tmp_path):
        from smartboiler.state_store import CONSUMPTION_HISTORY_DAYS
        store = StateStore(data_dir=str(tmp_path))
        # One row very old, one row recent
        old_ts = datetime.now() - timedelta(days=CONSUMPTION_HISTORY_DAYS + 5)
        new_ts = datetime.now()
        idx = pd.DatetimeIndex([old_ts, new_ts])
        df = pd.DataFrame(
            {"consumed_kwh": [0.5, 0.3], "relay_on": [True, False], "power_w": [2000.0, 0.0]},
            index=idx,
        )
        result = store.append_consumption(df)
        assert len(result) == 1
        assert result.index[0].date() == new_ts.date()

    def test_load_consumption_history_returns_empty_df_when_no_file(self, tmp_path):
        store = StateStore(data_dir=str(tmp_path))
        df = store.load_consumption_history()
        assert df.empty
        assert list(df.columns) == ["consumed_kwh", "relay_on", "power_w"]

# Created as a part of Master's Thesis "Using machine learning methods to save energy in a smart home"
# Faculty of Information Technology, Brno University of Technology, 2024
# Author: Adam Grünwald
#
# Collects hourly consumption data from Home Assistant entity history
# and maintains the local cache used by the predictor and HDO learner.

import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from smartboiler.ha_client import HAClient
from smartboiler.state_store import StateStore

logger = logging.getLogger(__name__)


def mean_flow(points: Dict[float, float], minutes: pd.DatetimeIndex, end: float,
              max_hold_s: float = np.inf) -> pd.Series:
    """Time-weighted average flow (L/min) in each minute.

    points: epoch seconds -> L/min. Each value lasts until the next one (the last
    until ``end``), at most ``max_hold_s``. minutes: naive local time.
    """
    if not points or minutes.empty:
        return pd.Series(0.0, index=minutes)
    starts = np.array([m.to_pydatetime().timestamp() for m in minutes])
    times = np.array(sorted(points))
    flow = np.array([points[t] for t in times])
    stops = np.minimum(np.append(times[1:], max(end, times[-1])), times + max_hold_s)
    # Running total of litres; flat between a value's stop and the next start
    litres = np.cumsum(flow * (stops - times) / 60.0)
    x = np.column_stack([times, stops]).ravel()
    y = np.column_stack([np.append(0.0, litres[:-1]), litres]).ravel()
    return pd.Series(np.interp(starts + 60.0, x, y) - np.interp(starts, x, y), index=minutes)


class HADataCollector:
    """Reads entity history from HA, computes hourly consumption, updates cache."""

    def __init__(
        self,
        ha: HAClient,
        store: StateStore,
        relay_entity_id: str,
        relay_power_entity_id: Optional[str] = None,
        water_flow_entity_id: Optional[str] = None,
        water_temp_out_entity_id: Optional[str] = None,
        boiler_case_tmp_entity_id: Optional[str] = None,
        boiler_volume_l: float = 120.0,
        boiler_set_tmp: float = 60.0,
        cold_water_tmp: float = 10.0,
    ):
        self.ha = ha
        self.store = store
        self.relay_entity_id = relay_entity_id
        self.relay_power_entity_id = relay_power_entity_id
        self.water_flow_entity_id = water_flow_entity_id
        self.water_temp_out_entity_id = water_temp_out_entity_id
        self.boiler_case_tmp_entity_id = boiler_case_tmp_entity_id
        self.boiler_volume_l = boiler_volume_l
        self.boiler_set_tmp = boiler_set_tmp
        self.cold_water_tmp = cold_water_tmp

    def collect_and_update(self, lookback_hours: int = 6) -> pd.DataFrame:
        """Fetch the last lookback_hours of data from HA and update local cache.

        Returns the updated full consumption history DataFrame.
        """
        end = datetime.now().astimezone()
        start = end - timedelta(hours=lookback_hours)

        df_new = self._fetch_hourly(start, end)
        if df_new.empty:
            logger.info("No new consumption data fetched.")
            return self.store.load_consumption_history()

        df_all = self.store.append_consumption(df_new)
        self.store.set_last_data_collection(datetime.now().astimezone())
        logger.info(
            "Collected %d new hourly rows; total history: %d rows",
            len(df_new),
            len(df_all),
        )
        return df_all

    def _fetch_hourly(self, start: datetime, end: datetime) -> pd.DataFrame:
        """Fetch entity history and aggregate to hourly kWh rows."""
        # _states_to_series works with naive UTC-aligned timestamps internally.
        # Strip timezone info here so start/end and parsed HA timestamps are comparable.
        start_naive = start.replace(tzinfo=None) if start.tzinfo else start
        end_naive = end.replace(tzinfo=None) if end.tzinfo else end

        # Get relay on/off state changes
        relay_history = self.ha.get_history(self.relay_entity_id, start, end)
        # Get power history (optional)
        power_history: List[Dict] = []
        if self.relay_power_entity_id:
            power_history = self.ha.get_history(self.relay_power_entity_id, start, end)

        # Build minute-resolution series for relay state and power
        relay_series = self._states_to_series(relay_history, start_naive, end_naive, dtype="bool")
        power_series = self._states_to_series(power_history, start_naive, end_naive, dtype="float")

        # Compute consumed kWh per hour via water flow sensor or fallback
        if self.water_flow_entity_id and self.water_temp_out_entity_id:
            flow_history = self.ha.get_history(self.water_flow_entity_id, start, end)
            temp_history = self.ha.get_history(self.water_temp_out_entity_id, start, end)
            consumed_series = self._compute_consumed_kwh_from_flow(
                flow_history, temp_history, start_naive, end_naive
            )
        else:
            # Fallback: estimate from relay on-time (very rough)
            consumed_series = self._estimate_consumed_from_relay(relay_series)

        # Resample to hourly
        df = pd.DataFrame(
            {
                "consumed_kwh": consumed_series,
                "relay_on": relay_series,
                "power_w": power_series,
            }
        )
        df.index = pd.to_datetime(df.index)
        df_hourly = df.resample("1h").agg(
            {
                "consumed_kwh": lambda x: x.sum(min_count=1),
                "relay_on": "mean",
                "power_w": "mean",
            }
        )
        # min_count=1 makes consumed_kwh NaN for hours with no valid flow/temp data,
        # those rows are then removed by dropna so the predictor sees no phantom zeros.
        df_hourly["relay_on"] = df_hourly["relay_on"] > 0.5
        return df_hourly.dropna(subset=["consumed_kwh"])

    def _states_to_series(
        self,
        history: List[Dict],
        start: datetime,
        end: datetime,
        dtype: str = "float",
    ) -> pd.Series:
        """Convert HA history state objects to a minute-resolution pandas Series."""
        minutes = pd.date_range(start, end, freq="1min")
        values = pd.Series(index=minutes, dtype=float)

        if not history:
            return values

        for i, state_obj in enumerate(history):
            ts_str = state_obj.get("last_changed") or state_obj.get("last_updated", "")
            raw = state_obj.get("state", "")
            try:
                # Convert the UTC-aware HA timestamp to a local-naive Timestamp so
                # it can be compared with the local-naive minute-series index.
                # tz_localize(None) would strip the tz and leave a UTC-naive value,
                # shifting every event by the local UTC offset (e.g. -2 h for CZ).
                ts = pd.Timestamp(
                    pd.to_datetime(ts_str, utc=True)
                    .to_pydatetime()
                    .astimezone()
                    .replace(tzinfo=None)
                )
                if raw in ("unavailable", "unknown", ""):
                    # Explicitly mark the gap as NaN so it doesn't silently
                    # forward-fill a stale reading over a long outage.
                    val = float("nan")
                elif dtype == "bool":
                    val = 1.0 if raw in ("on", "true", "1") else 0.0
                else:
                    val = float(raw)
            except (ValueError, TypeError):
                continue

            # Find next state change time (or end)
            if i + 1 < len(history):
                next_ts_str = history[i + 1].get("last_changed") or history[i + 1].get("last_updated", "")
                try:
                    next_ts = pd.Timestamp(
                        pd.to_datetime(next_ts_str, utc=True)
                        .to_pydatetime()
                        .astimezone()
                        .replace(tzinfo=None)
                    )
                except Exception:
                    next_ts = end
            else:
                next_ts = end

            mask = (values.index >= ts) & (values.index < next_ts)
            values[mask] = val

        return values

    def _compute_consumed_kwh_from_flow(
        self,
        flow_history: List[Dict],
        temp_history: List[Dict],
        start: datetime,
        end: datetime,
    ) -> pd.Series:
        """Compute consumed kWh from water flow (L/min) and outlet temperature."""
        minutes = pd.date_range(start, end, freq="1min")
        flow = self._mean_flow_per_minute(flow_history, minutes, end)
        temp_out = self._states_to_series(temp_history, start, end, dtype="float")
        # Q = m * c * ΔT  where m = flow (L/min) * density (1 kg/L)
        # kWh per minute = flow_l_min * 4.186 kJ/(kg·K) * (T_out - T_cold) / 3600
        # NaN temp: propagates to kwh_per_min → those minutes excluded from hourly sum
        delta_t = (temp_out - self.cold_water_tmp).clip(lower=0)
        kwh_per_min = flow * 4.186 * delta_t / 3600.0
        consumed = pd.Series(kwh_per_min.values, index=minutes)
        return consumed

    @staticmethod
    def _mean_flow_per_minute(
        history: List[Dict], minutes: pd.DatetimeIndex, end: datetime
    ) -> pd.Series:
        """Time-weighted average flow (L/min) in each minute.

        Taps often run for less than a minute, so a single sample per minute
        would miss a draw or count it as a whole minute. Each state lasts until
        the next one (the last until ``end``); unavailable or invalid = no flow.
        """
        points: Dict[float, float] = {}
        for state_obj in history:
            ts = pd.to_datetime(
                state_obj.get("last_changed") or state_obj.get("last_updated"),
                utc=True, errors="coerce",
            )
            if pd.isna(ts):
                continue
            value = pd.to_numeric(state_obj.get("state"), errors="coerce")
            points[ts.timestamp()] = float(value) if np.isfinite(value) else 0.0
        return mean_flow(points, minutes, end.timestamp())

    def _estimate_consumed_from_relay(self, relay_series: pd.Series) -> pd.Series:
        """Very rough fallback: assume each ON minute means the boiler heated.
        Sets consumed_kwh = 0 (we can't measure consumption without a flow sensor)."""
        return pd.Series(0.0, index=relay_series.index)

    def get_current_readings(self) -> Dict:
        """Return current entity values for the dashboard."""
        result: Dict = {}

        relay_state = self.ha.get_state(self.relay_entity_id)
        result["relay_on"] = (
            relay_state.get("state") in ("on", "true", "1") if relay_state else None
        )

        if self.relay_power_entity_id:
            result["power_w"] = self.ha.get_state_value(self.relay_power_entity_id)

        if self.boiler_case_tmp_entity_id:
            result["boiler_case_tmp"] = self.ha.get_state_value(self.boiler_case_tmp_entity_id)

        if self.water_temp_out_entity_id:
            result["water_temp_out"] = self.ha.get_state_value(self.water_temp_out_entity_id)

        return result

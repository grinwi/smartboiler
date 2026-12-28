# Energy flow of the house for the dashboard's Energy tab: what the panels
# produce, what the battery does, what goes to or from the grid and what the
# house uses. All values come from one SolaX Cloud reading (read-only).
#
# Sign conventions used here and in /api/energy:
#   battery_w  > 0 charging,   < 0 discharging
#   grid_w     > 0 exporting,  < 0 importing
#
# SolaX does not return every field for every inverter model. Battery and home
# power are therefore calculated from the energy balance when they are missing,
# and stay None (shown as "—") when there is not enough data.

import logging
import time
from collections import deque
from typing import Callable, Dict, List, Optional

from smartboiler.solax_cloud import SolaxCloud, SolaxError

logger = logging.getLogger(__name__)

SAMPLE_INTERVAL_S = 300           # the inverter updates the cloud every ~5 min
HISTORY_SAMPLES = 24 * 3600 // SAMPLE_INTERVAL_S
IDLE_W = 50                       # conversion losses look like a battery flow this small
NEGATIVE_HOME_W = -100            # a house cannot produce: the grid sign is wrong


def _num(value) -> Optional[float]:
    if isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def calculate_flow(data: Dict, export_w: Optional[float]) -> Dict:
    """Power flows in W from SolaX realtime fields and the current grid export."""
    pv = _num(data.get("MPPTTotalInputPower"))
    ac = _num(data.get("totalActivePower"))
    battery = _num(data.get("chargeDischargePower"))
    estimated = False
    if battery is None and pv is not None and ac is not None:
        battery = pv - ac          # what the panels give but the inverter does not output
        if abs(battery) < IDLE_W:
            battery = 0.0
        estimated = True

    home = None
    if export_w is not None:
        if ac is not None:
            home = ac - export_w
        elif pv is not None and battery is not None:
            home = pv - battery - export_w
    wrong_sign = home is not None and home < NEGATIVE_HOME_W

    return {
        "pv_w": pv,
        "battery_w": battery,
        "battery_estimated": estimated,
        "battery_soc": _num(data.get("batterySOC")),
        "grid_w": export_w,
        "home_w": None if wrong_sign or home is None else max(0.0, home),
        "grid_sign_suspicious": wrong_sign,
    }


class EnergyFlow:
    """Current energy flow plus the last 24 hours (kept in memory only)."""

    def __init__(self, solax: SolaxCloud, read_export_w: Callable[[], Optional[float]],
                 battery_capacity_kwh: float = 0.0):
        self.solax = solax
        self._read_export_w = read_export_w
        self.battery_capacity_kwh = battery_capacity_kwh
        self._history: deque = deque(maxlen=HISTORY_SAMPLES)

    def _read(self) -> tuple:
        data = self.solax.realtime()
        return data, calculate_flow(data, self._read_export_w())

    def sample(self) -> None:
        """Store one history point. A failed reading leaves a gap."""
        try:
            _, flow = self._read()
        except SolaxError as e:
            logger.warning("Energy sample skipped: %s", e)
            return
        self._history.append({"ts": int(time.time()), **{
            k: flow[k] for k in ("pv_w", "battery_w", "battery_soc", "grid_w", "home_w")}})

    def run_forever(self) -> None:
        """Sampling loop for a daemon thread; must never die."""
        while True:
            try:
                self.sample()
            except Exception as e:
                logger.error("Energy sampling error: %s", e)
            time.sleep(SAMPLE_INTERVAL_S)

    def history(self) -> List[Dict]:
        return list(self._history)

    def dashboard_data(self) -> Dict:
        """Payload of /api/energy."""
        result: Dict = {"configured": True, "history": self.history()}
        try:
            data, flow = self._read()
        except SolaxError as e:
            return {**result, "error": str(e)}
        soc = flow["battery_soc"]
        flow["battery_kwh"] = (
            round(self.battery_capacity_kwh * soc / 100.0, 1)
            if soc is not None and self.battery_capacity_kwh > 0 else None
        )
        return {
            **result,
            "flow": flow,
            "today": {"pv_kwh": _num(data.get("dailyYield")),
                      "inverter_kwh": _num(data.get("dailyACOutput"))},
            # Every numeric value SolaX returned, so nothing is hidden from the user.
            "details": {k: v for k, v in sorted(data.items())
                        if isinstance(v, (int, float)) and not isinstance(v, bool)},
        }

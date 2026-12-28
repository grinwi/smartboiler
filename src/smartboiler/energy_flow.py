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
IDLE_W = 100                      # conversion losses look like a battery flow this small
NEGATIVE_HOME_W = -100            # a house cannot produce: the readings do not fit together
SIGN_CHECK_W = 200                # compare grid directions only above this power


def _num(value) -> Optional[float]:
    if isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _inverter_ac_w(data: Dict) -> Optional[float]:
    """Inverter output. The phases come first: some inverters (X3-Hybrid-G4)
    report totalActivePower as 0 or null while the phases carry power."""
    phases = [p for p in (_num(data.get(f"acPower{i}")) for i in (1, 2, 3)) if p is not None]
    return sum(phases) if phases else _num(data.get("totalActivePower"))


def calculate_flow(data: Dict, export_w: Optional[float], battery_data: Optional[Dict] = None) -> Dict:
    """Power flows in W from SolaX realtime fields.

    The grid value comes from the same SolaX reading as the rest, so the numbers
    fit together and match the SolaX app. export_w is what surplus heating uses
    (possibly another sensor): it is the fallback, and the two are compared to
    reveal a wrong "shows import as positive" setting.
    """
    # Some models report the battery with the inverter, others as its own device.
    bat = {**(battery_data or {}), **{
        k: data[k] for k in ("batterySOC", "chargeDischargePower") if data.get(k) is not None}}
    pv = _num(data.get("MPPTTotalInputPower"))
    ac = _inverter_ac_w(data)
    battery = _num(bat.get("chargeDischargePower"))
    estimated = False
    if battery is None and pv is not None and ac is not None:
        battery = pv - ac          # what the panels give but the inverter does not output
        if abs(battery) < IDLE_W:
            battery = 0.0
        estimated = True

    grid = _num(data.get("gridPower"))
    opposite = (grid is not None and export_w is not None and grid * export_w < 0
                and min(abs(grid), abs(export_w)) >= SIGN_CHECK_W)
    if grid is None:
        grid = export_w

    home = None
    if grid is not None:
        if ac is not None:
            home = ac - grid
        elif pv is not None and battery is not None:
            home = pv - battery - grid
    if home is not None:
        home = None if home < NEGATIVE_HOME_W else max(0.0, home)

    return {
        "pv_w": pv,
        "battery_w": battery,
        "battery_estimated": estimated,
        "battery_soc": _num(bat.get("batterySOC")),
        "battery_kwh": _num(bat.get("batteryRemainings")),
        "grid_w": grid,
        "home_w": home,
        "surplus_sign_suspicious": opposite,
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
        battery = self.solax.battery()
        return data, battery, calculate_flow(data, self._read_export_w(), battery)

    def sample(self) -> None:
        """Store one history point. A failed reading leaves a gap."""
        try:
            _, _, flow = self._read()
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
            data, battery, flow = self._read()
        except SolaxError as e:
            return {**result, "error": str(e)}
        soc = flow["battery_soc"]
        if flow["battery_kwh"] is None and soc is not None and self.battery_capacity_kwh > 0:
            flow["battery_kwh"] = round(self.battery_capacity_kwh * soc / 100.0, 1)
        return {
            **result,
            "flow": flow,
            "data_time": data.get("plantLocalTime"),   # when the inverter sent the values
            "battery_error": self.solax.battery_error if soc is None else None,
            "today": {"pv_kwh": _num(data.get("dailyYield")),
                      "inverter_kwh": _num(data.get("dailyACOutput")),
                      "import_kwh": _num(data.get("todayImportEnergy")),
                      "export_kwh": _num(data.get("todayExportEnergy"))},
            # Every numeric value SolaX returned, so nothing is hidden from the user.
            "details": {k: v for k, v in [*sorted(data.items()),
                                          *((f"battery: {k}", v) for k, v in sorted(battery.items()))]
                        if isinstance(v, (int, float)) and not isinstance(v, bool)},
        }

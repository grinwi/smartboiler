# Created as a part of Master's Thesis "Using machine learning methods to save energy in a smart home"
# Faculty of Information Technology, Brno University of Technology, 2024
# Author: Adam Grünwald
#
# Rolling histogram predictor — mean use per (weekday × hour) over the last 12 weeks.
#
# Why the mean, with hours without any use counted as zero?
#   Hot water is used in short, irregular draws. The mean is the only simple
#   statistic whose 24 hourly values add up to the real daily consumption, which
#   is what the scheduler needs. (A quantile of only the hours with some use
#   predicted several times too much, even at night.) A safety margin on top
#   protects against running out of hot water.
#
# Little data:
#   A (weekday, hour) slot gets one sample per week, so it is blended with the
#   mean of the same hour on all days. The more samples, the more the slot counts.
#
# Why not LSTM?
#   With < 6 months of data (typical for a new installation) an LSTM offers no
#   measurable accuracy improvement over a well-tuned histogram.  The histogram
#   requires no training, no GPU, and < 1 ms per prediction cycle.

import logging
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

HISTORY_WEEKS = 12
# The mean of the same hour on all days weighs as much as this many samples.
PRIOR_SAMPLES = 4
# conservatism setting -> multiplier of the mean
SAFETY_MARGINS = {"low": 1.0, "medium": 1.25, "high": 1.5}


class RollingHistogramPredictor:
    """Predicts hourly hot water consumption from the mean of similar past hours."""

    def __init__(self, conservatism: str = "medium"):
        """
        Args:
            conservatism: "low" (mean), "medium" (mean + 25 %), "high" (mean + 50 %)
        """
        self.margin = SAFETY_MARGINS.get(conservatism, SAFETY_MARGINS["medium"])
        self._hist: Dict[Tuple[int, int], List[float]] = {}   # (weekday, hour) → kWh, zeros included
        self._hour_mean: Dict[int, float] = {}                # hour → mean kWh over all days
        self._overall_mean: float = 0.0                       # for hours never seen
        self._total_samples: int = 0

    def update(self, df: pd.DataFrame, now: Optional[pd.Timestamp] = None) -> None:
        """Rebuild histogram from DataFrame with DatetimeIndex and 'consumed_kwh' column.

        Keeps only the last HISTORY_WEEKS weeks of data before ``now``
        (default: the current time; pass a past time to replay history).
        """
        if df is None or df.empty or "consumed_kwh" not in df.columns:
            return

        now = pd.Timestamp.now() if now is None else pd.Timestamp(now)
        cutoff = now - pd.Timedelta(weeks=HISTORY_WEEKS)
        used = df.loc[df.index >= cutoff, "consumed_kwh"].astype(float).dropna().clip(lower=0.0)

        self._hist = {}
        for ts, kwh in used.items():
            self._hist.setdefault((ts.weekday(), ts.hour), []).append(float(kwh))
        self._hour_mean = {int(h): float(m) for h, m in used.groupby(used.index.hour).mean().items()}
        self._overall_mean = float(used.mean()) if len(used) else 0.0
        self._total_samples = len(used)

        logger.info(
            "Predictor updated: %d hours, mean %.2f kWh/day, safety margin %+.0f %%",
            self._total_samples, sum(self._hour_mean.values()), (self.margin - 1) * 100,
        )

    def predict_hour(self, weekday: int, hour: int) -> float:
        """Return predicted consumption (kWh) for a specific weekday+hour."""
        values = self._hist.get((weekday, hour), [])
        hour_mean = self._hour_mean.get(hour, self._overall_mean)
        mean = (sum(values) + PRIOR_SAMPLES * hour_mean) / (len(values) + PRIOR_SAMPLES)
        return self.margin * mean

    def predict_next_24h(self, from_dt: Optional[datetime] = None) -> List[float]:
        """Return predicted consumption for the next 24 hours (starting from_dt)."""
        if from_dt is None:
            from_dt = datetime.now().astimezone()
        base = from_dt.replace(minute=0, second=0, microsecond=0)
        predictions = []
        for i in range(24):
            dt = base + pd.Timedelta(hours=i)
            predictions.append(self.predict_hour(dt.weekday(), dt.hour))
        return predictions

    def has_enough_data(self, min_days: int = 30) -> bool:
        """True if we have enough history to make meaningful predictions.

        The threshold of 20 usable hours/day is a rough heuristic: a household
        typically has consumption in ~4-8 distinct hours per day, but the
        DataFrame contains all 24 hourly rows.  Multiplying min_days × 20 gives
        a conservative total-sample threshold that corresponds roughly to
        min_days of collection with a non-trivial usage pattern.
        """
        return self._total_samples >= min_days * 20  # ~20 usable hours/day

    def get_histogram_summary(self) -> Dict:
        """Return per-day summary for dashboard display."""
        day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        summary: Dict = {}
        for (weekday, hour), values in self._hist.items():
            day = day_names[weekday]
            summary.setdefault(day, {})[hour] = {
                "p50": round(float(np.quantile(values, 0.5)), 4) if values else 0.0,
                "p75": round(float(np.quantile(values, 0.75)), 4) if values else 0.0,
                "count": len(values),
            }
        return summary

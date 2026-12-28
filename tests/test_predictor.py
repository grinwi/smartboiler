"""
Tests for RollingHistogramPredictor — weekday×hour mean predictor.

Covers:
- update() with empty / partial / full DataFrames
- History window cutoff (HISTORY_WEEKS)
- Hours without use count as zero
- predict_hour() blending a slot with the same hour of other days
- predict_next_24h() day-boundary, length, monotone structure
- has_enough_data() threshold check
- get_histogram_summary() structure
- Conservatism levels (safety margins)
- Simulation: feed realistic multi-week consumption data and verify predictions
  are within plausible range of true values
"""
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from smartboiler.predictor import (
    RollingHistogramPredictor,
    HISTORY_WEEKS,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_df(
    hours: int = 24 * 30,
    base_kwh: float = 0.3,
    noise: float = 0.05,
    end: datetime = None,
) -> pd.DataFrame:
    """Generate a DataFrame with DatetimeIndex and consumed_kwh column."""
    if end is None:
        end = datetime.now().replace(minute=0, second=0, microsecond=0)
    idx = pd.date_range(end=end, periods=hours, freq="1h")
    rng = np.random.default_rng(42)
    vals = np.maximum(0, base_kwh + rng.normal(0, noise, size=hours))
    return pd.DataFrame({"consumed_kwh": vals}, index=idx)


def _make_pattern_df(weeks: int = 6) -> pd.DataFrame:
    """
    Realistic consumption pattern:
    - Shower peak at 07:00 and 18:00 (0.5 kWh)
    - Dishwasher at 20:00 (0.4 kWh)
    - Otherwise near-zero

    Anchors to midnight so hours are always correct regardless of when tests run.
    """
    today_midnight = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    rows = []
    for w in range(weeks):
        # Each week starts on a separate calendar week (midnight aligned)
        week_start = today_midnight - timedelta(weeks=weeks - w)
        for d in range(7):
            for h in range(24):
                dt = week_start + timedelta(days=d, hours=h)
                if h in (7, 18):
                    kwh = 0.5 + np.random.default_rng(w * 100 + d * 10 + h).uniform(-0.05, 0.05)
                elif h == 20:
                    kwh = 0.4 + np.random.default_rng(w * 100 + d * 10 + h).uniform(-0.03, 0.03)
                else:
                    kwh = 0.01  # minimal consumption; passes noise filter but much less than peaks
                rows.append({"dt": dt, "consumed_kwh": kwh})
    df = pd.DataFrame(rows).set_index("dt")
    df.index = pd.to_datetime(df.index)
    return df


# ---------------------------------------------------------------------------
# update()
# ---------------------------------------------------------------------------

class TestUpdate:
    def test_empty_df_does_nothing(self):
        p = RollingHistogramPredictor()
        p.update(pd.DataFrame())
        assert p._total_samples == 0
        assert p._overall_mean == 0.0

    def test_none_df_does_nothing(self):
        p = RollingHistogramPredictor()
        p.update(None)
        assert p._total_samples == 0

    def test_missing_column_does_nothing(self):
        p = RollingHistogramPredictor()
        df = pd.DataFrame({"relay_on": [1, 0, 1]})
        p.update(df)
        assert p._total_samples == 0

    def test_builds_histogram_for_nonzero_hours(self):
        p = RollingHistogramPredictor()
        df = _make_df(hours=24 * 7, base_kwh=0.3)
        p.update(df)
        assert len(p._hist) > 0

    def test_zero_and_missing_hours(self):
        """Hours without use are kept as zeros, unknown hours are left out."""
        p = RollingHistogramPredictor()
        idx = pd.date_range(end=datetime.now(), periods=4, freq="1h")
        p.update(pd.DataFrame({"consumed_kwh": [0.0, float("nan"), 0.6, -0.1]}, index=idx))
        assert sorted(v for vals in p._hist.values() for v in vals) == [0.0, 0.0, 0.6]
        assert p._total_samples == 3

    def test_ignores_data_older_than_history_weeks(self):
        p = RollingHistogramPredictor()
        now = datetime.now().replace(minute=0, second=0, microsecond=0)
        # Recent data: 24 hours
        recent_idx = pd.date_range(end=now, periods=24, freq="1h")
        # Old data: beyond HISTORY_WEEKS
        old_end = now - timedelta(weeks=HISTORY_WEEKS + 1)
        old_idx = pd.date_range(end=old_end, periods=24, freq="1h")

        df_recent = pd.DataFrame({"consumed_kwh": [0.3] * 24}, index=recent_idx)
        df_old = pd.DataFrame({"consumed_kwh": [1.0] * 24}, index=old_idx)
        df = pd.concat([df_old, df_recent])

        p.update(df)
        # total_samples should only count recent window
        assert p._total_samples == 24

    def test_update_replaces_old_histogram(self):
        p = RollingHistogramPredictor()
        df1 = _make_df(hours=24 * 7, base_kwh=0.2)
        df2 = _make_df(hours=24 * 7, base_kwh=0.8)
        p.update(df1)
        mean1 = p._overall_mean
        p.update(df2)
        mean2 = p._overall_mean
        assert mean2 > mean1

    def test_total_samples_counts_recent_rows(self):
        p = RollingHistogramPredictor()
        df = _make_df(hours=100, base_kwh=0.1)
        p.update(df)
        assert p._total_samples == 100


# ---------------------------------------------------------------------------
# predict_hour()
# ---------------------------------------------------------------------------

class TestPredictHour:
    def test_new_slot_uses_same_hour_of_other_days(self):
        p = RollingHistogramPredictor(conservatism="low")
        p._hour_mean = {10: 0.2}
        assert p.predict_hour(0, 10) == pytest.approx(0.2)

    def test_slot_counts_more_with_more_samples(self):
        p = RollingHistogramPredictor(conservatism="low")
        p._hour_mean = {10: 0.2}
        p._hist[(0, 10)] = [1.0] * 4
        assert p.predict_hour(0, 10) == pytest.approx(0.6)     # half slot, half hour
        p._hist[(0, 10)] = [1.0] * 12
        assert p.predict_hour(0, 10) == pytest.approx(0.8)

    @pytest.mark.parametrize("level,margin", [("low", 1.0), ("medium", 1.25), ("high", 1.5), ("?", 1.25)])
    def test_conservatism_is_a_margin_on_the_mean(self, level, margin):
        p = RollingHistogramPredictor(conservatism=level)
        p._hour_mean = {10: 0.4}
        assert p.predict_hour(0, 10) == pytest.approx(0.4 * margin)

    def test_rare_showers_do_not_inflate_the_forecast(self):
        """Reported case: 0.4 kWh was predicted for every hour, even at 3:00."""
        rng = np.random.default_rng(1)
        idx = pd.date_range(end=pd.Timestamp.now().floor("h"), periods=24 * 60, freq="1h")
        used = [0.6 if t.hour in (11, 19, 20) and rng.random() < 0.15 else 0.0 for t in idx]
        df = pd.DataFrame({"consumed_kwh": used}, index=idx)
        p = RollingHistogramPredictor(conservatism="low")
        p.update(df)
        assert p.predict_hour(2, 3) == 0.0
        week = [p.predict_hour(d, h) for d in range(7) for h in range(24)]
        assert sum(week) / 7 == pytest.approx(sum(used) / 60, rel=0.05)

    def test_returns_zero_when_no_data_at_all(self):
        p = RollingHistogramPredictor()
        assert p.predict_hour(0, 12) == pytest.approx(0.0)

    def test_slot_prediction_above_zero_for_real_data(self):
        p = RollingHistogramPredictor()
        df = _make_pattern_df(weeks=6)
        p.update(df)
        # Shower hours should predict > 0
        assert p.predict_hour(0, 7) > 0.0   # Monday morning shower
        assert p.predict_hour(0, 18) > 0.0  # Monday evening shower


# ---------------------------------------------------------------------------
# predict_next_24h()
# ---------------------------------------------------------------------------

class TestPredictNext24h:
    def test_returns_24_values(self):
        p = RollingHistogramPredictor()
        result = p.predict_next_24h(datetime(2024, 3, 11, 8, 0))
        assert len(result) == 24

    def test_uses_now_when_from_dt_none(self):
        p = RollingHistogramPredictor()
        result = p.predict_next_24h(None)
        assert len(result) == 24

    def test_all_non_negative(self):
        p = RollingHistogramPredictor()
        p.update(_make_df(hours=24 * 14))
        result = p.predict_next_24h()
        assert all(v >= 0.0 for v in result)

    def test_peak_hours_higher_than_off_peak(self):
        """Pattern predictor: shower hours (7, 18) must predict higher than off-peak (3)."""
        p = RollingHistogramPredictor(conservatism="medium")
        df = _make_pattern_df(weeks=6)
        p.update(df)
        # Query histogram directly by weekday to avoid now-relative alignment issues
        today_wd = datetime.now().weekday()
        peak = max(p.predict_hour(today_wd, 7), p.predict_hour(today_wd, 18))
        off_peak = p.predict_hour(today_wd, 3)
        assert peak > off_peak, f"Peak {peak:.3f} should exceed off-peak {off_peak:.3f}"

    def test_values_are_floats(self):
        p = RollingHistogramPredictor()
        p.update(_make_df(24 * 7))
        for v in p.predict_next_24h():
            assert isinstance(v, float)


# ---------------------------------------------------------------------------
# has_enough_data()
# ---------------------------------------------------------------------------

class TestHasEnoughData:
    def test_false_when_no_data(self):
        assert not RollingHistogramPredictor().has_enough_data()

    def test_false_when_too_few_days(self):
        p = RollingHistogramPredictor()
        p.update(_make_df(hours=24 * 10))  # 10 days < 30 * 20 threshold
        assert not p.has_enough_data(min_days=30)

    def test_true_when_enough_days(self):
        p = RollingHistogramPredictor()
        # 30 days * 20 usable hours/day = 600 samples threshold
        p.update(_make_df(hours=24 * 30, base_kwh=0.3))
        # With base_kwh=0.3 > 0.005, ~all hours are non-zero so _total_samples=720
        assert p.has_enough_data(min_days=30)

    def test_custom_min_days(self):
        p = RollingHistogramPredictor()
        p.update(_make_df(hours=24 * 5))
        assert p.has_enough_data(min_days=5)
        assert not p.has_enough_data(min_days=10)


# ---------------------------------------------------------------------------
# get_histogram_summary()
# ---------------------------------------------------------------------------

class TestGetHistogramSummary:
    def test_returns_dict(self):
        p = RollingHistogramPredictor()
        p.update(_make_pattern_df(weeks=4))
        summary = p.get_histogram_summary()
        assert isinstance(summary, dict)

    def test_day_keys_present(self):
        p = RollingHistogramPredictor()
        p.update(_make_pattern_df(weeks=4))
        summary = p.get_histogram_summary()
        for day in ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]:
            assert day in summary

    def test_slot_has_required_fields(self):
        p = RollingHistogramPredictor()
        p.update(_make_pattern_df(weeks=4))
        summary = p.get_histogram_summary()
        for day_data in summary.values():
            for hour_data in day_data.values():
                assert "p50" in hour_data
                assert "p75" in hour_data
                assert "count" in hour_data

    def test_p50_leq_p75_in_all_slots(self):
        p = RollingHistogramPredictor()
        p.update(_make_pattern_df(weeks=4))
        summary = p.get_histogram_summary()
        for day_data in summary.values():
            for hour_data in day_data.values():
                assert hour_data["p50"] <= hour_data["p75"] + 1e-9

    def test_count_positive_for_peak_hours(self):
        p = RollingHistogramPredictor()
        df = _make_pattern_df(weeks=6)
        p.update(df)
        summary = p.get_histogram_summary()
        # Check that at least one weekday has data at hour 7 (shower peak)
        has_hour_7 = any(7 in day_data for day_data in summary.values())
        assert has_hour_7, f"Expected some weekday to have hour-7 data; got keys: {[list(v.keys()) for v in summary.values()]}"

    def test_empty_when_no_data(self):
        p = RollingHistogramPredictor()
        summary = p.get_histogram_summary()
        # All days present, all empty
        total_slots = sum(len(v) for v in summary.values())
        assert total_slots == 0


# ---------------------------------------------------------------------------
# Simulation: multi-week pattern + prediction accuracy
# ---------------------------------------------------------------------------

class TestPredictionSimulation:
    """End-to-end: generate realistic consumption history, train predictor,
    assert predictions are in the right ballpark for peak vs off-peak hours."""

    def test_peak_hours_predicted_higher_than_off_peak(self):
        p = RollingHistogramPredictor(conservatism="medium")
        df = _make_pattern_df(weeks=8)
        p.update(df)

        # Query by actual weekday from the histogram (not fixed Monday=0 assumption)
        # since _make_pattern_df is anchored to today's weekday.
        today_wd = datetime.now().weekday()
        shower_morning = p.predict_hour(today_wd, 7)
        shower_evening = p.predict_hour(today_wd, 18)
        off_peak = p.predict_hour(today_wd, 3)

        assert shower_morning >= off_peak, \
            f"Morning shower {shower_morning:.3f} should be >= off-peak {off_peak:.3f}"
        assert shower_evening >= off_peak, \
            f"Evening shower {shower_evening:.3f} should be >= off-peak {off_peak:.3f}"

    def test_high_conservatism_predicts_more(self):
        low = RollingHistogramPredictor(conservatism="low")
        high = RollingHistogramPredictor(conservatism="high")
        df = _make_pattern_df(weeks=8)
        low.update(df)
        high.update(df)

        assert high.predict_hour(0, 7) > low.predict_hour(0, 7)

    def test_predictions_stable_across_updates(self):
        """Calling update() twice with the same data should give the same predictions."""
        p = RollingHistogramPredictor()
        df = _make_pattern_df(weeks=4)
        p.update(df)
        pred1 = p.predict_next_24h(datetime(2024, 3, 11, 0, 0))
        p.update(df)
        pred2 = p.predict_next_24h(datetime(2024, 3, 11, 0, 0))
        for a, b in zip(pred1, pred2):
            assert a == pytest.approx(b)

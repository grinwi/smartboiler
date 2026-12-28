# Created as a part of Master's Thesis "Using machine learning methods to save energy in a smart home"
# Faculty of Information Technology, Brno University of Technology, 2024
# Author: Adam Grünwald
#
# Shared InfluxDB query helpers used by influx_consumption_importer and influx_thermal_seeder.
# Not part of the public API — prefix _ signals internal use only.

import logging
from datetime import datetime, timezone

import pandas as pd
from dateutil.tz import tzlocal

logger = logging.getLogger(__name__)


def fmt_ts(dt: datetime) -> str:
    """Format a datetime (naive = local time) as an InfluxDB UTC timestamp literal."""
    return f"'{dt.astimezone(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}'"


def to_local_naive(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """UTC index → naive local time, the format of the whole consumption history."""
    return index.tz_convert(tzlocal()).tz_localize(None)


def query_points(client, meas: str, entity: str, field: str, t0: str, t1: str) -> pd.Series:
    """Every stored value of one entity (UTC index). Empty when there is none."""
    if not entity:
        return pd.Series(dtype=float)
    safe_entity = entity.replace("'", "\\'")
    q = (
        f'SELECT "{field}" AS "v" FROM "{meas}" '
        f'WHERE time > {t0} AND time <= {t1} AND "entity_id"=\'{safe_entity}\''
    )
    try:
        result = client.query(q)
    except Exception as e:
        logger.debug("InfluxDB query failed (%s / %s): %s", meas, entity, e)
        return pd.Series(dtype=float)
    if not result or meas not in result or "v" not in result[meas].columns:
        return pd.Series(dtype=float)
    points = pd.to_numeric(result[meas]["v"], errors="coerce").dropna()
    points.index = pd.to_datetime(points.index, utc=True)
    return points[~points.index.duplicated(keep="last")].sort_index()


def query_series(
    client,
    meas: str,
    entity: str,
    field: str,
    agg: str,
    t0: str,
    t1: str,
    fill: str = "null",
    dtype: str = "float",
) -> pd.Series:
    """
    Execute a 1-minute grouped InfluxDB query for a single entity and return
    a pandas Series with a naive local-time DatetimeIndex.

    Args:
        client:  influxdb.DataFrameClient (already connected)
        meas:    InfluxDB measurement name (e.g. "°C", "state")
        entity:  entity_id tag value
        field:   field name (typically "value")
        agg:     aggregation function ("last", "mean", …)
        t0, t1:  RFC3339 timestamp literals as returned by fmt_ts()
        fill:    FILL() strategy ("null", "0", "previous", …)
        dtype:   output type — "float", "bool", or "unavailable"
    """
    if not entity:
        return pd.Series(dtype=float)

    safe_entity = entity.replace("'", "\\'")
    q = (
        f'SELECT {agg}("{field}") AS "v" '
        f'FROM "{meas}" '
        f'WHERE time > {t0} AND time <= {t1} '
        f'AND "entity_id"=\'{safe_entity}\' '
        f'GROUP BY time(1m) FILL({fill})'
    )
    try:
        result = client.query(q)
    except Exception as e:
        logger.debug("InfluxDB query failed (%s / %s): %s", meas, entity, e)
        return pd.Series(dtype=float)

    if not result or meas not in result:
        return pd.Series(dtype=float)

    df = result[meas]
    if df.empty or "v" not in df.columns:
        return pd.Series(dtype=float)

    series = df["v"]
    series.index = to_local_naive(pd.to_datetime(series.index, utc=True))
    # The hour repeated in autumn would appear twice
    series = series[~series.index.duplicated(keep="first")]

    if dtype == "bool":
        series = series.map(
            lambda x: True if str(x).lower() in ("on", "true", "1", "1.0") else
                      (False if str(x).lower() in ("off", "false", "0", "0.0") else None)
        )
    elif dtype == "unavailable":
        series = series.map(lambda x: str(x).lower() in ("unavailable", "unknown"))
    else:
        series = pd.to_numeric(series, errors="coerce")

    return series

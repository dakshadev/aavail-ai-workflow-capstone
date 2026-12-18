"""Feature engineering for the 30-day-ahead monthly revenue forecast.

For a forecast start date ``d`` every feature uses data strictly *before*
``d``; the target is the revenue earned over the 30-day window
``[d, d + 30 days)``.  A forecast issued for the first day of a month is
therefore a forecast of that month's revenue.

Features
--------
prev_7, prev_14, prev_30, prev_60, prev_90
    revenue summed over the trailing window ending the day before ``d``
prev_year_30
    revenue over the same 30-day window one year earlier (0 when unavailable)
recent_invoices_30, recent_views_30
    mean daily unique invoices / stream views over the previous 30 days
month_sin, month_cos
    cyclical month-of-year encoding of the forecast window
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from aavail import config
from aavail.errors import FeatureRangeError

VALUE_COLUMNS = ("revenue", "unique_invoices", "unique_streams", "total_views", "purchases")


def feature_names(windows: tuple[int, ...] = config.LOOKBACK_WINDOWS, horizon: int = config.HORIZON_DAYS) -> list[str]:
    """Ordered feature column names produced by :func:`engineer_features`."""
    return [
        *(f"prev_{w}" for w in windows),
        "prev_year_30",
        "recent_invoices_30",
        "recent_views_30",
        "month_sin",
        "month_cos",
    ]


def _daily_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Validate a daily series and put it on a gap-free DatetimeIndex."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("engineer_features expects a pandas DataFrame")
    if "date" not in df.columns or "revenue" not in df.columns:
        raise ValueError("daily series must contain 'date' and 'revenue' columns")
    if df.empty:
        raise ValueError("daily series is empty")

    d = df.copy()
    d["date"] = pd.to_datetime(d["date"]).dt.normalize()
    if d["date"].duplicated().any():
        raise ValueError("daily series contains duplicate dates")
    d = d.sort_values("date").set_index("date")
    full = pd.date_range(d.index.min(), d.index.max(), freq="D")
    d = d.reindex(full)
    d.index.name = "date"

    for col in VALUE_COLUMNS:
        if col in d.columns:
            values = pd.to_numeric(d[col], errors="coerce").fillna(0.0)
        else:
            values = pd.Series(0.0, index=d.index)
        d[col] = values.astype(float)
    return d


def engineer_features(
    df: pd.DataFrame,
    training: bool = True,
    horizon: int = config.HORIZON_DAYS,
    windows: tuple[int, ...] = config.LOOKBACK_WINDOWS,
    min_history: int = config.MIN_HISTORY_DAYS,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Build the feature matrix, target and dates for a daily series.

    Parameters
    ----------
    df : daily series with ``date``, ``revenue`` and the activity columns.
    training : when True only rows with a fully observed target window are
        returned (rows in the final ``horizon`` days are dropped).  When False
        rows up to and including the day after the last observation are kept
        so the next month can be predicted; their target is NaN.
    horizon : forecast window in days (default 30).
    windows : trailing revenue windows.
    min_history : minimum number of days of history required.

    Returns
    -------
    (X, y, dates) where X is a float DataFrame indexed 0..n-1, y is a float
    array (NaN where the target is not yet observed) and dates is a
    ``datetime64[D]`` array of forecast start dates.
    """
    if horizon < 1:
        raise ValueError("horizon must be a positive number of days")
    windows = tuple(int(w) for w in windows)
    if any(w < 1 for w in windows):
        raise ValueError("lookback windows must be positive")

    d = _daily_frame(df)
    if len(d) < min_history:
        raise ValueError(f"need at least {min_history} days of history, got {len(d)}")

    # Append one day past the last observation so a feature row exists for the
    # next month's first day (the API's default forecast start).
    next_day = d.index.max() + pd.Timedelta(days=1)
    index = d.index.append(pd.DatetimeIndex([next_day]))
    revenue = d["revenue"].reindex(index, fill_value=0.0)

    feats: dict[str, pd.Series] = {}
    for w in windows:
        # window ending the day before the forecast start date
        feats[f"prev_{w}"] = revenue.rolling(w, min_periods=w).sum().shift(1)

    # same 30-day window one year earlier: rolling window ending 336 days
    # before d covers [d - 365, d - 336], i.e. the matching window last year
    year_shift = 365 - horizon + 1
    prev_year = revenue.rolling(horizon, min_periods=horizon).sum().shift(year_shift)
    feats["prev_year_30"] = prev_year.fillna(0.0)

    invoices = d["unique_invoices"].reindex(index, fill_value=0.0)
    views = d["total_views"].reindex(index, fill_value=0.0)
    feats["recent_invoices_30"] = invoices.rolling(horizon, min_periods=horizon).mean().shift(1)
    feats["recent_views_30"] = views.rolling(horizon, min_periods=horizon).mean().shift(1)

    month = index.month.to_numpy(dtype=float)
    feats["month_sin"] = pd.Series(np.sin(2.0 * np.pi * month / 12.0), index=index)
    feats["month_cos"] = pd.Series(np.cos(2.0 * np.pi * month / 12.0), index=index)

    X_all = pd.DataFrame(feats, index=index)[feature_names(windows, horizon)]

    # target: revenue over [d, d + horizon); the un-extended series guarantees
    # NaN whenever the window extends past the last observation
    target = (
        d["revenue"]
        .rolling(horizon, min_periods=horizon)
        .sum()
        .shift(-(horizon - 1))
        .reindex(index)
    )

    valid = X_all.notna().all(axis=1)
    if training:
        valid &= target.notna()

    X = X_all.loc[valid].reset_index(drop=True)
    y = target.loc[valid].to_numpy(dtype=float)
    dates = X_all.index[valid].to_numpy(dtype="datetime64[D]")
    return X, y, dates


def features_for_date(
    df: pd.DataFrame,
    target_date: str | pd.Timestamp,
    horizon: int = config.HORIZON_DAYS,
    windows: tuple[int, ...] = config.LOOKBACK_WINDOWS,
    min_history: int = config.MIN_HISTORY_DAYS,
) -> tuple[pd.DataFrame, float | None]:
    """Return the single feature row for a forecast starting on ``target_date``.

    The returned target value is ``None`` when the 30-day window is not yet
    fully observed in ``df``.  Raises :class:`FeatureRangeError` when the date
    falls outside the usable range.
    """
    X, y, dates = engineer_features(
        df, training=False, horizon=horizon, windows=windows, min_history=min_history
    )
    if len(dates) == 0:
        raise FeatureRangeError("no usable feature rows could be built from this series")
    try:
        ts = pd.Timestamp(target_date).normalize()
    except (ValueError, TypeError) as exc:
        raise FeatureRangeError(f"invalid target date {target_date!r}") from exc
    wanted = np.datetime64(ts.date(), "D")
    matches = np.flatnonzero(dates == wanted)
    if matches.size == 0:
        first, last = str(dates[0]), str(dates[-1])
        raise FeatureRangeError(
            f"target date {ts.date()} is outside the feature range {first} .. {last}"
        )
    idx = int(matches[0])
    X_row = X.iloc[[idx]].reset_index(drop=True)
    target = float(y[idx]) if not np.isnan(y[idx]) else None
    return X_row, target


def default_target_date(df: pd.DataFrame) -> pd.Timestamp:
    """Natural forecast start: the first day after the last observed day.

    With the training data ending 2019-07-31 this is 2019-08-01, i.e. the
    first day of the next month.
    """
    dates = pd.to_datetime(df["date"]).dt.normalize()
    return (dates.max() + pd.Timedelta(days=1)).normalize()


def month_start_dates(first: str | pd.Timestamp, last: str | pd.Timestamp) -> list[pd.Timestamp]:
    """All first-of-month dates between ``first`` and ``last`` (inclusive)."""
    first_ts = pd.Timestamp(first).normalize()
    last_ts = pd.Timestamp(last).normalize()
    start = first_ts.replace(day=1)
    dates = []
    cursor = start
    while cursor <= last_ts:
        if cursor >= first_ts:
            dates.append(cursor)
        cursor = cursor + pd.offsets.MonthBegin(1)
    return dates

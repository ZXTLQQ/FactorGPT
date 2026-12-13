"""Forward-looking labels with explicit close-to-close execution timing."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _positive_integer(value: Any, name: str, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer")
    result = int(value)
    if result < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return result


def _validate_long_bars(bars: pd.DataFrame, price_col: str) -> pd.DataFrame:
    if not isinstance(bars, pd.DataFrame):
        raise TypeError("bars must be a pandas DataFrame")
    required = {"date", "symbol", price_col}
    missing = required.difference(bars.columns)
    if missing:
        raise ValueError(f"bars is missing required columns: {sorted(missing)}")
    if bars.empty:
        return bars.copy()
    if bars[["date", "symbol"]].isna().any(axis=None):
        raise ValueError("date and symbol must not be missing")
    if bars.duplicated(["date", "symbol"]).any():
        raise ValueError("bars contains duplicate (date, symbol) keys")

    result = bars.copy()
    result["date"] = pd.to_datetime(result["date"], errors="raise")
    result["symbol"] = result["symbol"].astype(str)
    if result.duplicated(["date", "symbol"]).any():
        raise ValueError("bars contains duplicate (date, symbol) keys after normalization")
    result[price_col] = pd.to_numeric(result[price_col], errors="raise").astype(float)
    prices = result[price_col].to_numpy()
    if np.isinf(prices).any() or np.any(prices[np.isfinite(prices)] <= 0.0):
        raise ValueError(f"{price_col} must contain positive finite prices or NaN")
    return result


def forward_returns(
    bars: pd.DataFrame,
    horizon: int = 1,
    execution_lag: int = 1,
    price_col: str = "close",
    trading_dates: Any = None,
) -> pd.Series:
    """Return close-to-close forward returns keyed by ``(date, symbol)``.

    A signal is formed after the close on date ``t``. The position is entered
    at the close ``execution_lag`` **global trading-calendar dates** later and
    exited ``horizon`` calendar dates after entry. The exact label is
    ``price[t + execution_lag + horizon] / price[t + execution_lag] - 1``.
    Missing entry/exit rows and internal calendar gaps produce NaN instead of
    jumping to a later observation. This keeps labels aligned with calendar-day
    purge/embargo splits. Callers must supply the complete market calendar through
    ``trading_dates``; no calendar is inferred from per-symbol observations.
    ``execution_lag >= 1`` prevents same-close execution.
    """
    horizon = _positive_integer(horizon, "horizon")
    execution_lag = _positive_integer(execution_lag, "execution_lag")
    if not isinstance(price_col, str) or not price_col:
        raise ValueError("price_col must be a non-empty string")

    frame = _validate_long_bars(bars, price_col)
    output_index = pd.MultiIndex.from_arrays(
        [frame["date"], frame["symbol"]], names=["date", "symbol"]
    )
    if frame.empty:
        return pd.Series(index=output_index, dtype=float, name="forward_return")

    observed_dates = pd.DatetimeIndex(frame["date"].unique()).sort_values()
    if trading_dates is None:
        raise ValueError("an explicit complete trading_dates calendar is required")
    calendar = pd.DatetimeIndex(pd.to_datetime(list(trading_dates), errors="raise")).normalize()
    if calendar.isna().any() or isinstance(calendar.dtype, pd.DatetimeTZDtype):
        raise ValueError("trading_dates must be non-null and timezone-naive")
    calendar = calendar.unique().sort_values()
    if not observed_dates.isin(calendar).all():
        raise ValueError("trading_dates must cover every observed bar date")
    close = frame.pivot(index="date", columns="symbol", values=price_col).reindex(calendar)
    entry = close.shift(-execution_lag)
    exit_ = close.shift(-(execution_lag + horizon))
    forward = exit_.div(entry).sub(1.0)
    keyed = pd.Series(
        forward.to_numpy(dtype=float).reshape(-1),
        index=pd.MultiIndex.from_product(
            [forward.index, forward.columns], names=["date", "symbol"]
        ),
        dtype=float,
    )
    keyed = keyed.reindex(output_index)
    keyed.name = f"forward_return_h{horizon}_lag{execution_lag}"
    return keyed


def cross_sectional_rank_label(values: pd.Series) -> pd.Series:
    """Convert a signal to a daily cross-sectional z-score of percentile ranks.

    Ranking uses average ties and ignores missing values.  Population standard
    deviation (``ddof=0``) is used. Constant cross-sections with at least two
    observations map to zero; singleton and empty cross-sections remain NaN.
    """
    if not isinstance(values, pd.Series):
        raise TypeError("values must be a pandas Series")
    if not isinstance(values.index, pd.MultiIndex) or values.index.nlevels != 2:
        raise TypeError("values must have a two-level (date, symbol) MultiIndex")
    if values.index.has_duplicates:
        raise ValueError("values contains duplicate (date, symbol) keys")

    result = values.copy()
    result.index = result.index.set_names(["date", "symbol"])
    numeric = pd.to_numeric(result, errors="raise").astype(float)
    if np.isinf(numeric.to_numpy()).any():
        raise ValueError("values must not contain infinity")
    ranks = numeric.groupby(level="date", sort=False).rank(method="average", pct=True)
    means = ranks.groupby(level="date", sort=False).transform("mean")
    stds = ranks.groupby(level="date", sort=False).transform(lambda x: x.std(ddof=0))
    denominator = stds.where(stds > 0.0)
    counts = ranks.groupby(level="date", sort=False).transform("count")
    standardized = (ranks - means).div(denominator).where(denominator > 0.0, 0.0)
    standardized = standardized.where(ranks.notna() & counts.ge(2))
    standardized.name = "cross_sectional_rank_label"
    return standardized


__all__ = ["cross_sectional_rank_label", "forward_returns"]

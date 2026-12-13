"""Strictly cross-sectional factor preprocessing without snapshot look-ahead."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .base import validate_factor_series


def winsorize_mad(factor: pd.Series, *, n_mad: float = 3.0) -> pd.Series:
    """Clip each date independently at median +/- ``n_mad`` robust MAD scales.

    The normal-consistent scale is ``1.4826 * median absolute deviation``. Dates
    with zero MAD are left unchanged rather than collapsed to their median. Missing
    and empty cross-sections produce NaN without numerical warnings.
    """

    validate_factor_series(factor)
    if not np.isfinite(n_mad) or n_mad <= 0:
        raise ValueError("n_mad must be a finite positive number")
    values = factor.astype(float)
    by_date = values.groupby(level="date", sort=False)
    median = by_date.transform("median")
    mad = (values - median).abs().groupby(level="date", sort=False).transform("median")
    scale = 1.4826 * mad * float(n_mad)
    lower = median - scale
    upper = median + scale
    result = values.copy()
    mask = values.notna() & scale.gt(0) & np.isfinite(scale)
    if mask.any():
        result.loc[mask] = np.minimum(
            np.maximum(values.loc[mask], lower.loc[mask]), upper.loc[mask]
        )
    result.name = factor.name
    return result


def zscore(factor: pd.Series) -> pd.Series:
    """Standardize every date using its own finite cross-sectional mean and std.

    Population standard deviation (ddof=0) is used. Empty, singleton, all-missing
    and constant cross-sections return NaN instead of causing division warnings.
    """

    validate_factor_series(factor)
    values = factor.astype(float)
    by_date = values.groupby(level="date", sort=False)
    mean = by_date.transform("mean")
    centered = values - mean
    variance = centered.pow(2).groupby(level="date", sort=False).transform("mean")
    std = np.sqrt(variance)
    result = centered.div(std.where(std > 0))
    result.name = factor.name
    return validate_factor_series(result)


def _daily_covariates(
    index: pd.MultiIndex,
    covariates: pd.DataFrame,
) -> pd.DataFrame:
    if not isinstance(covariates, pd.DataFrame):
        raise ValueError("industry and market_cap must be a dated DataFrame, not a snapshot")
    required = {"industry", "market_cap"}
    if isinstance(covariates.index, pd.MultiIndex):
        if list(covariates.index.names) != ["date", "symbol"]:
            raise ValueError("covariate index must be named ['date', 'symbol']")
        frame = covariates.reset_index()
    else:
        frame = covariates.copy(deep=True)
    missing = sorted(required.union({"date", "symbol"}).difference(frame.columns))
    if missing:
        raise ValueError(f"missing daily covariate columns: {missing}")
    if not pd.api.types.is_datetime64_any_dtype(frame["date"].dtype):
        raise ValueError("covariate date must be datetime64")
    if frame["date"].isna().any() or not frame["date"].eq(frame["date"].dt.normalize()).all():
        raise ValueError("covariate dates must be normalized and non-null")
    if frame.duplicated(["date", "symbol"], keep=False).any():
        raise ValueError("daily covariate keys must be unique")
    frame = frame.set_index(["date", "symbol"]).sort_index()
    return frame.reindex(index)


def neutralize(
    factor: pd.Series,
    covariates: pd.DataFrame,
    *,
    min_observations: int = 3,
) -> pd.Series:
    """Regress each date on industry dummies and log market cap, returning residuals.

    ``covariates`` must carry dated ``date/symbol/industry/market_cap`` observations;
    static symbol-level snapshots are rejected. Each regression uses only that
    date's complete rows. Non-positive market caps are unavailable, and dates with
    insufficient residual degrees of freedom return NaN without fallback imputation.
    """

    validate_factor_series(factor)
    if isinstance(min_observations, (bool, np.bool_)) or (
        not isinstance(min_observations, int) or min_observations < 2
    ):
        raise ValueError("min_observations must be an integer >= 2")
    daily = _daily_covariates(factor.index, covariates)
    values = factor.to_numpy(dtype=float, na_value=np.nan)
    market_cap = pd.to_numeric(daily["market_cap"], errors="coerce").to_numpy(
        dtype=float, na_value=np.nan
    )
    industry = daily["industry"].to_numpy(dtype=object)
    result = np.full(len(factor), np.nan, dtype=float)
    dates = factor.index.get_level_values("date")

    for date in pd.DatetimeIndex(dates.unique()).sort_values():
        positions = np.flatnonzero(dates == date)
        valid = (
            np.isfinite(values[positions])
            & pd.notna(industry[positions])
            & np.isfinite(market_cap[positions])
            & (market_cap[positions] > 0)
        )
        selected = positions[valid]
        if len(selected) < min_observations:
            continue
        y = values[selected]
        log_cap = np.log(market_cap[selected])
        dummies = pd.get_dummies(
            pd.Series(industry[selected], dtype="object"),
            drop_first=True,
            dtype=float,
        ).to_numpy(dtype=float)
        design = np.column_stack([np.ones(len(selected), dtype=float), dummies, log_cap])
        rank = int(np.linalg.matrix_rank(design))
        if len(selected) <= rank:
            continue
        coefficients = np.linalg.lstsq(design, y, rcond=None)[0]
        result[selected] = y - design @ coefficients
    output = pd.Series(result, index=factor.index, name=factor.name)
    return validate_factor_series(output)


def preprocess_factor(
    factor: pd.Series,
    covariates: pd.DataFrame,
    *,
    n_mad: float = 3.0,
) -> pd.Series:
    """Apply causal daily MAD clipping, industry/log-size neutralization and z-score."""

    clipped = winsorize_mad(factor, n_mad=n_mad)
    residuals = neutralize(clipped, covariates)
    return zscore(residuals)


mad_winsorize = winsorize_mad
cross_sectional_zscore = zscore
industry_size_neutralize = neutralize

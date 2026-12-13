"""Causal built-in price/liquidity/fundamental factors and their catalog."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from factorgpt.data.schema import REQUIRED_BAR_COLUMNS, validate_bars

from .base import (
    Factor,
    FactorSpec,
    FunctionalFactor,
    bars_index,
    registry,
    series_from_wide,
    validate_factor_series,
)


def _momentum_20_5(data: pd.DataFrame, **_: object) -> pd.Series:
    validate_bars(data)
    close = data.pivot(index="date", columns="symbol", values="close").sort_index()
    values = close.shift(5).div(close.shift(25)).sub(1.0)
    return series_from_wide(values, "momentum_20_5")


def _reversal_5(data: pd.DataFrame, **_: object) -> pd.Series:
    validate_bars(data)
    close = data.pivot(index="date", columns="symbol", values="close").sort_index()
    values = 1.0 - close.div(close.shift(5))
    return series_from_wide(values, "reversal_5")


def _returns(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    validate_bars(data)
    close = data.pivot(index="date", columns="symbol", values="close").sort_index()
    returns = close.div(close.shift(1)).sub(1.0)
    return returns, data.pivot(index="date", columns="symbol", values="amount").sort_index()


def _volatility_20(data: pd.DataFrame, **_: object) -> pd.Series:
    returns, _ = _returns(data)
    values = returns.rolling(window=20, min_periods=20).std(ddof=1)
    return series_from_wide(values, "volatility_20")


def _amihud_20(data: pd.DataFrame, **_: object) -> pd.Series:
    returns, amount = _returns(data)
    daily = returns.abs().div(amount.where(amount > 0))
    values = daily.rolling(window=20, min_periods=20).mean()
    return series_from_wide(values, "amihud_20")


def _pit_values(
    data: pd.DataFrame,
    pit: pd.DataFrame | pd.Series | None,
) -> tuple[pd.Series, pd.MultiIndex]:
    is_pit_frame = (
        pit is None and "value" in data and not set(REQUIRED_BAR_COLUMNS).issubset(data.columns)
    )
    if pit is None and not is_pit_frame:
        raise ValueError("quality_roe requires a point-in-time value projection via pit=")
    source = data if is_pit_frame else pit
    if isinstance(source, pd.Series):
        values = validate_factor_series(source)
        target_index = bars_index(data) if not is_pit_frame else values.index
        return values, target_index
    if not isinstance(source, pd.DataFrame):
        raise ValueError("pit must be a DataFrame or date/symbol Series")
    if isinstance(source.index, pd.MultiIndex):
        if list(source.index.names) != ["date", "symbol"] or "value" not in source:
            raise ValueError("PIT input must contain value on a date/symbol index")
        frame = source[["value"]].reset_index()
    else:
        if not {"date", "symbol", "value"}.issubset(source.columns):
            raise ValueError("PIT input must contain date/symbol/value columns")
        frame = source[["date", "symbol", "value"]].copy(deep=True)
    if not pd.api.types.is_datetime64_any_dtype(frame["date"].dtype):
        raise ValueError("PIT date must be datetime64")
    if frame["date"].isna().any() or not frame["date"].eq(frame["date"].dt.normalize()).all():
        raise ValueError("PIT dates must be normalized and non-null")
    if frame.duplicated(["date", "symbol"], keep=False).any():
        raise ValueError("PIT date/symbol keys must be unique")
    numeric = pd.to_numeric(frame["value"], errors="raise").to_numpy(dtype=float)
    if np.isinf(numeric).any():
        raise ValueError("PIT values cannot be infinite")
    values = pd.Series(
        numeric,
        index=pd.MultiIndex.from_arrays(
            [frame["date"].to_numpy(), frame["symbol"].to_numpy()],
            names=["date", "symbol"],
        ),
        name="quality_roe",
    ).sort_index()
    target_index = bars_index(data) if not is_pit_frame else values.index
    return values, target_index


def _quality_roe(
    data: pd.DataFrame,
    *,
    pit: pd.DataFrame | pd.Series | None = None,
    **_: object,
) -> pd.Series:
    values, target_index = _pit_values(data, pit)
    result = values.reindex(target_index)
    result.name = "quality_roe"
    return validate_factor_series(result)


def _register(spec: FactorSpec, function: Callable[..., pd.Series]) -> FunctionalFactor:
    factor = FunctionalFactor(spec=spec, function=function)
    registry.register(factor)
    return factor


momentum_20_5 = _register(
    FactorSpec("momentum_20_5", "1.0.0", 25, 1, "close", "normal"),
    _momentum_20_5,
)
"""Twenty-day momentum excluding the most recent five sessions."""


reversal_5 = _register(
    FactorSpec("reversal_5", "1.0.0", 5, 1, "close", "normal"),
    _reversal_5,
)
"""Negative five-session close-to-close return."""


volatility_20 = _register(
    FactorSpec("volatility_20", "1.0.0", 20, 1, "close", "normal"),
    _volatility_20,
)
"""Sample standard deviation of the latest twenty causal daily returns."""


amihud_20 = _register(
    FactorSpec("amihud_20", "1.0.0", 20, 1, "close_and_CNY_amount", "normal"),
    _amihud_20,
)
"""Twenty-session mean absolute return divided by CNY trading amount."""


quality_roe = _register(
    FactorSpec("quality_roe", "1.0.0", 0, 1, "point_in_time_announcements", "normal"),
    _quality_roe,
)
"""Latest effective PIT ROE, without an additional report-history lookback."""


BUILTIN_FACTORS: dict[str, Factor] = {name: registry.get(name) for name in registry.names()}


def get_factor(name: str) -> Factor:
    """Return a built-in factor by name."""

    return registry.get(name)


def factor_catalog() -> pd.DataFrame:
    """Return a fresh DataFrame containing all built-in factor metadata."""

    return registry.catalog().copy(deep=True)

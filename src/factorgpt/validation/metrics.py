"""Warning-safe cross-sectional and time-series validation metrics."""

from __future__ import annotations

from numbers import Real

import numpy as np
import pandas as pd


def _annualization(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError("periods_per_year must be an integer")
    result = int(value)
    if result < 1:
        raise ValueError("periods_per_year must be positive")
    return result


def _clean(values: object) -> np.ndarray:
    if isinstance(values, (pd.Series, pd.Index)):
        array = pd.to_numeric(values, errors="raise").to_numpy(dtype=float)
    else:
        array = np.asarray(values, dtype=float)
    array = np.ravel(array)
    return array[np.isfinite(array)]


def _clean_returns(values: object) -> np.ndarray:
    array = _clean(values)
    if (array < -1.0).any():
        raise ValueError("simple returns must be greater than or equal to -1")
    return array


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2:
        return float("nan")
    x_centered = x - x.mean()
    y_centered = y - y.mean()
    denominator = float(np.sqrt(np.dot(x_centered, x_centered) * np.dot(y_centered, y_centered)))
    if denominator <= 0.0:
        return float("nan")
    return float(np.dot(x_centered, y_centered) / denominator)


def ic_series(
    factor: pd.Series,
    forward_returns: pd.Series,
    *,
    method: str = "pearson",
) -> pd.Series:
    """Return daily cross-sectional Pearson IC or Spearman RankIC.

    Inputs are aligned on their ``(date, symbol)`` MultiIndex.  Dates with
    fewer than two finite pairs or a constant cross-section yield NaN.
    """
    if method not in {"pearson", "spearman"}:
        raise ValueError("method must be 'pearson' or 'spearman'")
    if not isinstance(factor, pd.Series) or not isinstance(forward_returns, pd.Series):
        raise TypeError("factor and forward_returns must be pandas Series")
    for values in (factor, forward_returns):
        if not isinstance(values.index, pd.MultiIndex) or values.index.nlevels != 2:
            raise TypeError("inputs must have two-level (date, symbol) MultiIndexes")
        if values.index.has_duplicates:
            raise ValueError("inputs must not contain duplicate (date, symbol) keys")
    left = factor.rename("factor").reset_index()
    right = forward_returns.rename("return").reset_index()
    left.columns = ["date", "symbol", "factor"]
    right.columns = ["date", "symbol", "return"]
    joined = left.merge(right, on=["date", "symbol"], how="inner")
    joined["factor"] = pd.to_numeric(joined["factor"], errors="raise")
    joined["return"] = pd.to_numeric(joined["return"], errors="raise")
    rows: dict[object, float] = {}
    for date, cross_section in joined.groupby("date", sort=True):
        x = cross_section["factor"].to_numpy(dtype=float)
        y = cross_section["return"].to_numpy(dtype=float)
        valid = np.isfinite(x) & np.isfinite(y)
        x = x[valid]
        y = y[valid]
        if method == "spearman" and len(x) >= 2:
            x = pd.Series(x).rank(method="average").to_numpy(dtype=float)
            y = pd.Series(y).rank(method="average").to_numpy(dtype=float)
        rows[date] = _pearson(x, y)
    result = pd.Series(rows, dtype=float, name="rank_ic" if method == "spearman" else "ic")
    result.index.name = "date"
    return result


def information_coefficient(factor: pd.Series, forward_returns: pd.Series) -> pd.Series:
    """Return daily Pearson information coefficients."""
    return ic_series(factor, forward_returns, method="pearson")


def ic(factor: pd.Series, forward_returns: pd.Series) -> pd.Series:
    """Short alias for daily Pearson IC."""
    return information_coefficient(factor, forward_returns)


def rank_ic(factor: pd.Series, forward_returns: pd.Series) -> pd.Series:
    """Return daily Spearman rank information coefficients."""
    return ic_series(factor, forward_returns, method="spearman")


def icir(ic_values: object, *, periods_per_year: int = 252) -> float:
    """Return annualized ICIR: ``mean(IC) / std(IC, ddof=1) * sqrt(252)``.

    The annualization factor is configurable for non-daily observations.
    Fewer than two finite ICs or zero IC dispersion yields NaN.
    """
    periods_per_year = _annualization(periods_per_year)
    array = _clean(ic_values)
    if len(array) < 2:
        return float("nan")
    dispersion = float(np.std(array, ddof=1))
    if dispersion <= 0.0:
        return float("nan")
    return float(np.mean(array) / dispersion * np.sqrt(periods_per_year))


def summarize_ic(ic_values: object, *, periods_per_year: int = 252) -> dict[str, float]:
    """Summarize finite IC observations without hiding degenerate dispersion."""
    array = _clean(ic_values)
    return {
        "mean": float(np.mean(array)) if len(array) else float("nan"),
        "std": float(np.std(array, ddof=1)) if len(array) >= 2 else float("nan"),
        "icir": icir(array, periods_per_year=periods_per_year),
        "positive_ratio": float(np.mean(array > 0.0)) if len(array) else float("nan"),
        "count": float(len(array)),
    }


def total_return(returns: object) -> float:
    """Compound simple returns into a total return."""
    array = _clean_returns(returns)
    if not len(array):
        return float("nan")
    return float(np.prod(1.0 + array) - 1.0)


def annual_return(returns: object, *, periods_per_year: int = 252) -> float:
    """Return geometric annualized return from simple periodic returns."""
    periods_per_year = _annualization(periods_per_year)
    array = _clean_returns(returns)
    if not len(array):
        return float("nan")
    if (array == -1.0).any():
        return -1.0
    log_growth = float(np.sum(np.log1p(array)))
    log_annual = log_growth * periods_per_year / len(array)
    if log_annual > 709.0:
        return float("inf")
    return float(np.exp(log_annual) - 1.0)


def annual_volatility(returns: object, *, periods_per_year: int = 252) -> float:
    """Return sample standard deviation annualized by square root of time."""
    periods_per_year = _annualization(periods_per_year)
    array = _clean_returns(returns)
    if len(array) < 2:
        return float("nan")
    return float(np.std(array, ddof=1) * np.sqrt(periods_per_year))


def _periodic_risk_free(risk_free: float, periods_per_year: int) -> float:
    if isinstance(risk_free, bool) or not isinstance(risk_free, Real):
        raise TypeError("risk_free must be a real number")
    annual = float(risk_free)
    if not np.isfinite(annual) or annual <= -1.0:
        raise ValueError("risk_free must be finite and greater than -1")
    return float((1.0 + annual) ** (1.0 / periods_per_year) - 1.0)


def sharpe_ratio(
    returns: object,
    *,
    risk_free: float = 0.0,
    periods_per_year: int = 252,
) -> float:
    """Return annualized Sharpe ratio using an annual risk-free rate."""
    periods_per_year = _annualization(periods_per_year)
    array = _clean_returns(returns)
    if len(array) < 2:
        return float("nan")
    excess = array - _periodic_risk_free(risk_free, periods_per_year)
    dispersion = float(np.std(excess, ddof=1))
    if dispersion <= 0.0:
        return float("nan")
    return float(np.mean(excess) / dispersion * np.sqrt(periods_per_year))


def sortino_ratio(
    returns: object,
    *,
    risk_free: float = 0.0,
    periods_per_year: int = 252,
) -> float:
    """Return annualized Sortino ratio with full-sample downside deviation."""
    periods_per_year = _annualization(periods_per_year)
    array = _clean_returns(returns)
    if not len(array):
        return float("nan")
    excess = array - _periodic_risk_free(risk_free, periods_per_year)
    downside = np.minimum(excess, 0.0)
    deviation = float(np.sqrt(np.mean(downside * downside)))
    if deviation <= 0.0:
        return float("nan")
    return float(np.mean(excess) / deviation * np.sqrt(periods_per_year))


def max_drawdown(returns: object) -> float:
    """Return maximum drawdown as a positive fraction, including initial NAV 1."""
    array = _clean_returns(returns)
    if not len(array):
        return float("nan")
    nav = np.concatenate(([1.0], np.cumprod(1.0 + array)))
    peaks = np.maximum.accumulate(nav)
    drawdowns = nav / peaks - 1.0
    return float(max(0.0, -np.min(drawdowns)))


def max_drawdown_from_nav(nav: object) -> float:
    """Return maximum drawdown from NAV values, prepending initial NAV 1."""
    array = _clean(nav)
    if not len(array):
        return float("nan")
    if (array < 0.0).any():
        raise ValueError("NAV must be non-negative")
    values = np.concatenate(([1.0], array))
    peaks = np.maximum.accumulate(values)
    return float(max(0.0, -np.min(values / peaks - 1.0)))


def calmar_ratio(returns: object, *, periods_per_year: int = 252) -> float:
    """Return geometric annual return divided by maximum drawdown."""
    drawdown = max_drawdown(returns)
    if not np.isfinite(drawdown) or drawdown <= 0.0:
        return float("nan")
    return float(annual_return(returns, periods_per_year=periods_per_year) / drawdown)


def excess_returns(returns: pd.Series, benchmark: pd.Series) -> pd.Series:
    """Align two return series and return arithmetic active returns."""
    if not isinstance(returns, pd.Series) or not isinstance(benchmark, pd.Series):
        raise TypeError("returns and benchmark must be pandas Series")
    joined = pd.concat(
        [returns.rename("return"), benchmark.rename("benchmark")], axis=1, join="inner"
    ).dropna()
    result = joined["return"] - joined["benchmark"]
    result.name = "excess_return"
    return result


def benchmark_excess(returns: pd.Series, benchmark: pd.Series) -> pd.Series:
    """Alias for aligned arithmetic benchmark excess returns."""
    return excess_returns(returns, benchmark)


def information_ratio(
    returns: pd.Series,
    benchmark: pd.Series,
    *,
    periods_per_year: int = 252,
) -> float:
    """Return annualized mean active return divided by tracking error."""
    periods_per_year = _annualization(periods_per_year)
    active = _clean_returns(excess_returns(returns, benchmark))
    if len(active) < 2:
        return float("nan")
    tracking_error = float(np.std(active, ddof=1))
    if tracking_error <= 0.0:
        return float("nan")
    return float(np.mean(active) / tracking_error * np.sqrt(periods_per_year))


def performance_summary(
    returns: object,
    *,
    benchmark: pd.Series | None = None,
    risk_free: float = 0.0,
    periods_per_year: int = 252,
) -> dict[str, float]:
    """Return a consistent geometric-return and risk metric dictionary."""
    summary = {
        "total_return": total_return(returns),
        "annual_return": annual_return(returns, periods_per_year=periods_per_year),
        "annual_volatility": annual_volatility(returns, periods_per_year=periods_per_year),
        "sharpe": sharpe_ratio(returns, risk_free=risk_free, periods_per_year=periods_per_year),
        "sortino": sortino_ratio(returns, risk_free=risk_free, periods_per_year=periods_per_year),
        "max_drawdown": max_drawdown(returns),
        "calmar": calmar_ratio(returns, periods_per_year=periods_per_year),
    }
    if benchmark is not None:
        if not isinstance(returns, pd.Series):
            raise TypeError("benchmark comparison requires returns to be a pandas Series")
        active = excess_returns(returns, benchmark)
        summary.update(
            {
                "excess_annual_return": annual_return(active, periods_per_year=periods_per_year),
                "information_ratio": information_ratio(
                    returns, benchmark, periods_per_year=periods_per_year
                ),
            }
        )
    return summary


__all__ = [
    "annual_return",
    "annual_volatility",
    "benchmark_excess",
    "calmar_ratio",
    "excess_returns",
    "ic",
    "ic_series",
    "icir",
    "information_coefficient",
    "information_ratio",
    "max_drawdown",
    "max_drawdown_from_nav",
    "performance_summary",
    "rank_ic",
    "sharpe_ratio",
    "sortino_ratio",
    "summarize_ic",
    "total_return",
]

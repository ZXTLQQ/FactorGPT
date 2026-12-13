"""Long-only target-weight construction from cross-sectional signals."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Real

import numpy as np
import pandas as pd


def _real_in_range(
    value: float, name: str, *, lower: float, upper: float, open_lower: bool = False
) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    result = float(value)
    lower_ok = result > lower if open_lower else result >= lower
    if not np.isfinite(result) or not lower_ok or result > upper:
        operator = ">" if open_lower else ">="
        raise ValueError(f"{name} must be {operator} {lower} and <= {upper}")
    return result


@dataclass(frozen=True)
class TargetWeightPolicy:
    """Configuration for delayed, equal-weight long-only portfolios."""

    top_k: int | None = 10
    top_frac: float | None = None
    max_weight: float = 1.0
    industry_cap: float | None = None
    min_amount: float = 0.0
    execution_lag: int = 1
    exclude_st: bool = True

    def __post_init__(self) -> None:
        if self.top_k is not None and self.top_frac is not None:
            raise ValueError("specify only one of top_k and top_frac")
        if self.top_k is None and self.top_frac is None:
            raise ValueError("one of top_k or top_frac must be specified")
        if self.top_k is not None:
            if isinstance(self.top_k, bool) or not isinstance(self.top_k, (int, np.integer)):
                raise TypeError("top_k must be an integer or None")
            if int(self.top_k) < 1:
                raise ValueError("top_k must be positive")
            object.__setattr__(self, "top_k", int(self.top_k))
        if self.top_frac is not None:
            object.__setattr__(
                self,
                "top_frac",
                _real_in_range(self.top_frac, "top_frac", lower=0.0, upper=1.0, open_lower=True),
            )
        object.__setattr__(
            self,
            "max_weight",
            _real_in_range(self.max_weight, "max_weight", lower=0.0, upper=1.0, open_lower=True),
        )
        if self.industry_cap is not None:
            object.__setattr__(
                self,
                "industry_cap",
                _real_in_range(
                    self.industry_cap,
                    "industry_cap",
                    lower=0.0,
                    upper=1.0,
                    open_lower=True,
                ),
            )
        object.__setattr__(
            self,
            "min_amount",
            _real_in_range(self.min_amount, "min_amount", lower=0.0, upper=np.inf),
        )
        if isinstance(self.execution_lag, bool) or not isinstance(
            self.execution_lag, (int, np.integer)
        ):
            raise TypeError("execution_lag must be an integer")
        if int(self.execution_lag) < 1:
            raise ValueError("execution_lag must be >= 1 for close-generated signals")
        object.__setattr__(self, "execution_lag", int(self.execution_lag))


def _capped_equal_weights(symbols: list[str], cap: float) -> pd.Series:
    """Equal weight with iterative redistribution into names below the cap."""
    if not symbols:
        return pd.Series(dtype=float)
    weights = pd.Series(0.0, index=symbols, dtype=float)
    remaining = list(symbols)
    capital = 1.0
    while remaining:
        share = capital / len(remaining)
        at_cap = [name for name in remaining if share >= cap - 1e-15]
        if not at_cap:
            weights.loc[remaining] = share
            break
        weights.loc[at_cap] = cap
        capital -= cap * len(at_cap)
        remaining = [name for name in remaining if name not in at_cap]
        if capital <= 1e-15:
            break
    return weights


def build_target_weights(
    signals: pd.Series,
    bars: pd.DataFrame,
    *,
    top_k: int | None = 10,
    top_frac: float | None = None,
    max_weight: float = 1.0,
    industry_cap: float | None = None,
    min_amount: float = 0.0,
    execution_lag: int = 1,
    exclude_st: bool = True,
) -> pd.DataFrame:
    """Build a wide execution-date target-weight matrix.

    Signals are observed at each signal date's close.  Eligibility and ranking
    use that same date's completed bar, while the target is applied at the
    close ``execution_lag`` market trading dates later.  ST, suspended,
    missing-price and low-turnover names can be excluded before ranking.

    Individual caps are filled by iterative equal-weight redistribution.  If
    an industry cap binds, the industry's weights are scaled down and the
    freed capital remains in cash; it is not redistributed across industries.
    """
    policy = TargetWeightPolicy(
        top_k=top_k,
        top_frac=top_frac,
        max_weight=max_weight,
        industry_cap=industry_cap,
        min_amount=min_amount,
        execution_lag=execution_lag,
        exclude_st=exclude_st,
    )
    if not isinstance(signals, pd.Series):
        raise TypeError("signals must be a pandas Series")
    if not isinstance(signals.index, pd.MultiIndex) or signals.index.nlevels != 2:
        raise TypeError("signals must have a (date, symbol) MultiIndex")
    if signals.index.has_duplicates:
        raise ValueError("signals contains duplicate (date, symbol) keys")
    if not isinstance(bars, pd.DataFrame):
        raise TypeError("bars must be a pandas DataFrame")
    required = {"date", "symbol", "close", "amount"}
    missing = required.difference(bars.columns)
    if missing:
        raise ValueError(f"bars is missing required columns: {sorted(missing)}")
    if bars.duplicated(["date", "symbol"]).any():
        raise ValueError("bars contains duplicate (date, symbol) keys")
    if policy.industry_cap is not None and "industry" not in bars.columns:
        raise ValueError("industry_cap requires an industry column in bars")

    market = bars.copy()
    market["date"] = pd.to_datetime(market["date"], errors="raise")
    market["symbol"] = market["symbol"].astype(str)
    market["close"] = pd.to_numeric(market["close"], errors="raise")
    market["amount"] = pd.to_numeric(market["amount"], errors="raise")
    for column in ("tradable", "limit_up", "limit_down", "is_st"):
        if column in market and (
            not pd.api.types.is_bool_dtype(market[column]) or market[column].isna().any()
        ):
            raise ValueError(f"{column} must be a non-null boolean series")
    market = market.set_index(["date", "symbol"]).sort_index()

    signal_frame = signals.copy()
    signal_frame.index = signal_frame.index.set_names(["date", "symbol"])
    signal_frame = signal_frame.rename("signal").reset_index()
    signal_frame["date"] = pd.to_datetime(signal_frame["date"], errors="raise")
    signal_frame["symbol"] = signal_frame["symbol"].astype(str)
    if signal_frame.duplicated(["date", "symbol"]).any():
        raise ValueError("signals contains duplicate keys after normalization")
    signal_frame["signal"] = pd.to_numeric(signal_frame["signal"], errors="raise")
    if np.isinf(signal_frame["signal"].to_numpy(dtype=float)).any():
        raise ValueError("signals must not contain infinity")
    signal_frame = signal_frame.set_index(["date", "symbol"])
    joined = signal_frame.join(market, how="left")
    joined = joined[joined["signal"].notna() & joined["close"].notna()]
    joined = joined[np.isfinite(joined["close"]) & (joined["close"] > 0.0)]
    joined = joined[joined["amount"].notna() & (joined["amount"] >= policy.min_amount)]
    if "tradable" in joined.columns:
        joined = joined[joined["tradable"].fillna(False).astype(bool)]
    if policy.exclude_st and "is_st" in joined.columns:
        joined = joined[~joined["is_st"].fillna(False).astype(bool)]

    calendar = pd.DatetimeIndex(market.index.get_level_values("date").unique().sort_values())
    all_symbols = list(dict.fromkeys(signal_frame.index.get_level_values("symbol")))
    targets: dict[pd.Timestamp, pd.Series] = {}
    for signal_date, cross_section in joined.groupby(level="date", sort=True):
        date = pd.Timestamp(signal_date)
        if date not in calendar:
            continue
        execution_position = calendar.get_loc(date) + policy.execution_lag
        if execution_position >= len(calendar):
            continue
        execution_date = calendar[execution_position]
        day = cross_section.droplevel("date").sort_values(
            ["signal"], ascending=False, kind="mergesort"
        )
        if policy.top_frac is not None:
            count = max(1, int(np.ceil(len(day) * policy.top_frac)))
        else:
            count = min(int(policy.top_k), len(day))
        selected = list(day.index[:count])
        weights = _capped_equal_weights(selected, policy.max_weight)
        if policy.industry_cap is not None and selected:
            industries = day.loc[selected, "industry"]
            if industries.isna().any():
                raise ValueError("selected symbols have missing industry values")
            for industry in industries.unique():
                members = list(industries.index[industries == industry])
                total = float(weights.loc[members].sum())
                if total > policy.industry_cap:
                    weights.loc[members] *= policy.industry_cap / total
        row = pd.Series(0.0, index=all_symbols, dtype=float)
        if selected:
            row.loc[weights.index] = weights
        targets[execution_date] = row

    if not targets:
        return pd.DataFrame(columns=all_symbols, dtype=float).rename_axis("date")
    result = pd.DataFrame.from_dict(targets, orient="index").fillna(0.0)
    result = result.reindex(columns=all_symbols).sort_index()
    result.index = pd.DatetimeIndex(result.index, name="date")
    result.columns.name = "symbol"
    return result


__all__ = ["TargetWeightPolicy", "build_target_weights"]

"""Reproducible close-to-close, long-only daily portfolio backtesting."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Real
from typing import Any

import numpy as np
import pandas as pd

from factorgpt.backtest.costs import CostModel
from factorgpt.backtest.portfolio import TargetWeightPolicy, build_target_weights
from factorgpt.validation.metrics import performance_summary


@dataclass
class BacktestResult:
    """Daily state, actual fills, performance summaries, and model assumptions."""

    daily: pd.DataFrame
    trades: pd.DataFrame
    metrics: dict[str, Any]
    assumptions: dict[str, Any]

    @property
    def net_metrics(self) -> dict[str, float]:
        return self.metrics["net"]

    @property
    def gross_metrics(self) -> dict[str, float]:
        return self.metrics["gross"]


def _positive_real(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    result = float(value)
    if not np.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return result


def _prepare_bars(bars: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(bars, pd.DataFrame):
        raise TypeError("bars must be a pandas DataFrame")
    required = {"date", "symbol", "close", "volume", "amount"}
    missing = required.difference(bars.columns)
    if missing:
        raise ValueError(f"bars is missing required columns: {sorted(missing)}")
    if bars.empty:
        raise ValueError("bars must not be empty")
    if bars.duplicated(["date", "symbol"]).any():
        raise ValueError("bars contains duplicate (date, symbol) keys")
    result = bars.copy()
    result["date"] = pd.to_datetime(result["date"], errors="raise").dt.normalize()
    if isinstance(result["date"].dtype, pd.DatetimeTZDtype):
        raise ValueError("backtest dates must be timezone-naive")
    result["symbol"] = result["symbol"].astype(str).str.strip()
    result["close"] = pd.to_numeric(result["close"], errors="raise").astype(float)
    result["volume"] = pd.to_numeric(result["volume"], errors="raise").astype(float)
    result["amount"] = pd.to_numeric(result["amount"], errors="raise").astype(float)
    if np.isinf(result[["close", "volume", "amount"]].to_numpy(dtype=float)).any():
        raise ValueError("close, volume and amount must not contain infinity")
    valid_close = result["close"].notna()
    if (result.loc[valid_close, "close"] <= 0.0).any():
        raise ValueError("close prices must be positive or NaN")
    if (result.loc[result["amount"].notna(), "amount"] < 0.0).any():
        raise ValueError("amount must be non-negative or NaN")
    if (result.loc[result["volume"].notna(), "volume"] < 0.0).any():
        raise ValueError("volume must be non-negative or NaN")
    for column in ("tradable", "limit_up", "limit_down", "is_st"):
        if column in result and (
            not pd.api.types.is_bool_dtype(result[column]) or result[column].isna().any()
        ):
            raise ValueError(f"{column} must be a non-null boolean series")
    return result.set_index(["date", "symbol"]).sort_index()


def _prepare_weights(target_weights: pd.DataFrame | pd.Series) -> pd.DataFrame:
    if isinstance(target_weights, pd.Series):
        if not isinstance(target_weights.index, pd.MultiIndex) or target_weights.index.nlevels != 2:
            raise TypeError("a weight Series must have a (date, symbol) MultiIndex")
        if target_weights.index.has_duplicates:
            raise ValueError("target_weights contains duplicate keys")
        weights = target_weights.rename("weight").reset_index()
        weights.columns = ["date", "symbol", "weight"]
        weights = weights.pivot(index="date", columns="symbol", values="weight")
    elif isinstance(target_weights, pd.DataFrame):
        if {"date", "symbol", "weight"}.issubset(target_weights.columns):
            if target_weights.duplicated(["date", "symbol"]).any():
                raise ValueError("target_weights contains duplicate keys")
            weights = target_weights.pivot(index="date", columns="symbol", values="weight")
        else:
            weights = target_weights.copy()
    else:
        raise TypeError("target_weights must be a wide DataFrame or keyed Series")
    if weights.index.has_duplicates:
        raise ValueError("target_weights contains duplicate dates")
    weights.index = pd.DatetimeIndex(pd.to_datetime(weights.index), name="date")
    weights.columns = pd.Index(weights.columns.astype(str), name="symbol")
    weights = weights.sort_index().sort_index(axis=1)
    weights = weights.apply(pd.to_numeric, errors="raise").astype(float)
    array = weights.to_numpy()
    if np.isinf(array).any():
        raise ValueError("target_weights must not contain infinity")
    if (array[np.isfinite(array)] < 0.0).any():
        raise NotImplementedError("short selling is not supported")
    weights = weights.fillna(0.0)
    if (weights > 1.0 + 1e-12).any(axis=None):
        raise ValueError("an individual target weight cannot exceed one")
    if (weights.sum(axis=1) > 1.0 + 1e-10).any():
        raise ValueError("long-only fully invested targets cannot exceed weight one")
    return weights


def _trade_record(
    date: pd.Timestamp,
    symbol: str,
    side: str,
    shares: float,
    reference_price: float,
    execution_price: float,
    requested_notional: float,
    participation_cap: float,
    costs: Any,
) -> dict[str, Any]:
    notional = shares * execution_price
    reference_notional = shares * reference_price
    status = "partial" if reference_notional < requested_notional - 1e-8 else "filled"
    return {
        "date": date,
        "symbol": symbol,
        "side": side,
        "shares": shares,
        "reference_price": reference_price,
        "price": execution_price,
        "reference_notional": reference_notional,
        "notional": notional,
        "requested_notional": requested_notional,
        "participation_cap": participation_cap,
        "commission": costs.commission,
        "stamp_tax": costs.stamp_tax,
        "transfer_fee": costs.transfer_fee,
        "slippage_cost": costs.slippage,
        "fees": costs.fees,
        "total_cost": costs.total,
        "status": status,
    }


def run_backtest(
    bars: pd.DataFrame,
    target_weights: pd.DataFrame | pd.Series,
    *,
    cost_model: CostModel | None = None,
    initial_cash: float = 1_000_000.0,
    max_participation: float = 0.1,
    annualization: int = 252,
    long_only: bool = True,
) -> BacktestResult:
    """Run a deterministic daily close backtest from execution-dated weights.

    Targets are executed at each target date's close with adverse slippage.
    Holdings drift between target dates.  Sells execute before buys, and buys
    are limited by actual cash, per-name daily share-volume participation, and cost.
    Suspended names cannot trade; buys at limit-up and sells at limit-down are
    blocked.  Zero or partial fills are never treated as complete fills.

    A symbol has at most one rebalance order per day, so same-day resale does
    not occur: this is the daily close model's explicit T+1 convention.  Shares
    may be fractional and no board-lot rule is claimed.  Missing bars/prices
    are marked at the latest available close and are untradable that day.

    Gross returns add each day's itemized economic costs back to that day's
    net return; this is a cost-attribution counterfactual, not a second order
    simulation.  Short selling is intentionally unsupported.
    """
    if not long_only:
        raise NotImplementedError("short selling is not supported")
    initial_cash = _positive_real(initial_cash, "initial_cash")
    if isinstance(max_participation, bool) or not isinstance(max_participation, Real):
        raise TypeError("max_participation must be a real number")
    participation = float(max_participation)
    if not np.isfinite(participation) or not 0.0 < participation <= 1.0:
        raise ValueError("max_participation must be in (0, 1]")
    if isinstance(annualization, bool) or not isinstance(annualization, (int, np.integer)):
        raise TypeError("annualization must be an integer")
    if int(annualization) < 1:
        raise ValueError("annualization must be positive")
    annualization = int(annualization)
    model = CostModel() if cost_model is None else cost_model
    if not isinstance(model, CostModel):
        raise TypeError("cost_model must be a CostModel")

    market = _prepare_bars(bars)
    weights = _prepare_weights(target_weights)
    calendar = pd.DatetimeIndex(market.index.get_level_values("date").unique().sort_values())
    unknown_symbols = set(weights.columns).difference(market.index.get_level_values("symbol"))
    unknown_dates = set(weights.index).difference(calendar)
    if unknown_dates:
        raise ValueError("target weights contain dates absent from the bars calendar")

    symbols = sorted(set(market.index.get_level_values("symbol")).union(weights.columns))
    holdings = dict.fromkeys(symbols, 0.0)
    last_prices: dict[str, float] = {}
    cash = float(initial_cash)
    gross_nav = 1.0
    trade_rows: list[dict[str, Any]] = []
    daily_rows: list[dict[str, Any]] = []

    market_days = {
        pd.Timestamp(date): group.droplevel("date")
        for date, group in market.groupby(level="date", sort=False)
    }
    for date in calendar:
        day = market_days.get(date, pd.DataFrame(columns=market.columns))
        for symbol in day.index:
            price = float(day.at[symbol, "close"])
            if np.isfinite(price) and price > 0.0:
                last_prices[symbol] = price

        def mark_price(symbol: str, day: pd.DataFrame = day) -> float:
            if symbol in day.index:
                price = float(day.at[symbol, "close"])
                if np.isfinite(price) and price > 0.0:
                    return price
            return last_prices.get(symbol, 0.0)

        pre_equity = cash + sum(holdings[s] * mark_price(s) for s in symbols)
        day_fees = 0.0
        day_slippage = 0.0
        day_reference_turnover = 0.0
        day_unfilled = 0.0
        day_buy_notional = 0.0
        day_sell_notional = 0.0

        if date in weights.index:
            target = weights.loc[date]
            current_values = {s: holdings[s] * mark_price(s) for s in symbols}
            desired_values = {s: float(target.get(s, 0.0)) * pre_equity for s in symbols}
            deltas = {s: desired_values[s] - current_values[s] for s in symbols}

            def eligible(symbol: str, side: str, day: pd.DataFrame = day) -> bool:
                if symbol not in day.index:
                    return False
                price = float(day.at[symbol, "close"])
                if not np.isfinite(price) or price <= 0.0:
                    return False
                if "tradable" in day.columns:
                    value = day.at[symbol, "tradable"]
                    if pd.isna(value) or not bool(value):
                        return False
                if side == "buy" and "limit_up" in day.columns:
                    value = day.at[symbol, "limit_up"]
                    if not pd.isna(value) and bool(value):
                        return False
                if side == "sell" and "limit_down" in day.columns:
                    value = day.at[symbol, "limit_down"]
                    if not pd.isna(value) and bool(value):
                        return False
                amount = float(day.at[symbol, "amount"])
                volume = float(day.at[symbol, "volume"])
                return (
                    np.isfinite(amount)
                    and amount > 0.0
                    and np.isfinite(volume)
                    and volume > 0.0
                    and participation > 0.0
                )

            for symbol in symbols:
                if deltas[symbol] >= -1e-10 or holdings[symbol] <= 0.0:
                    continue
                reference_price = mark_price(symbol)
                requested_notional = -deltas[symbol]
                if not eligible(symbol, "sell"):
                    day_unfilled += requested_notional
                    continue
                execution_price = model.execution_price(reference_price, "sell")
                volume = float(day.at[symbol, "volume"])
                cap_shares = volume * participation
                cap = cap_shares * reference_price
                desired_shares = min(holdings[symbol], requested_notional / reference_price)
                shares = max(0.0, min(desired_shares, cap_shares))
                reference_executed = shares * reference_price
                day_unfilled += max(0.0, requested_notional - reference_executed)
                if shares <= 1e-15:
                    continue
                notional = shares * execution_price
                itemized = model.breakdown(notional, "sell")
                costs = type(itemized)(
                    itemized.commission,
                    itemized.stamp_tax,
                    itemized.transfer_fee,
                    abs(reference_executed - notional),
                )
                holdings[symbol] = max(0.0, holdings[symbol] - shares)
                cash += notional - itemized.fees
                day_fees += itemized.fees
                day_slippage += costs.slippage
                day_reference_turnover += reference_executed
                day_sell_notional += reference_executed
                trade_rows.append(
                    _trade_record(
                        date,
                        symbol,
                        "sell",
                        shares,
                        reference_price,
                        execution_price,
                        requested_notional,
                        cap,
                        costs,
                    )
                )

            for symbol in symbols:
                if deltas[symbol] <= 1e-10:
                    continue
                reference_price = mark_price(symbol)
                requested_notional = deltas[symbol]
                if not eligible(symbol, "buy"):
                    day_unfilled += requested_notional
                    continue
                execution_price = model.execution_price(reference_price, "buy")
                volume = float(day.at[symbol, "volume"])
                cap_shares = volume * participation
                cap = cap_shares * reference_price
                desired_shares = requested_notional / reference_price
                upper = max(0.0, min(desired_shares, cap_shares))

                def cash_needed(quantity: float, execution_price: float = execution_price) -> float:
                    notional = quantity * execution_price
                    return notional + model.fees(notional, "buy")

                if cash_needed(upper) > cash:
                    low = 0.0
                    high = upper
                    for _ in range(60):
                        middle = (low + high) / 2.0
                        if cash_needed(middle) <= cash:
                            low = middle
                        else:
                            high = middle
                    upper = low
                shares = upper
                reference_executed = shares * reference_price
                day_unfilled += max(0.0, requested_notional - reference_executed)
                if shares <= 1e-15:
                    continue
                notional = shares * execution_price
                itemized = model.breakdown(notional, "buy")
                costs = type(itemized)(
                    itemized.commission,
                    itemized.stamp_tax,
                    itemized.transfer_fee,
                    abs(notional - reference_executed),
                )
                cash -= notional + itemized.fees
                if cash < 0.0 and cash > -1e-7:
                    cash = 0.0
                holdings[symbol] += shares
                day_fees += itemized.fees
                day_slippage += costs.slippage
                day_reference_turnover += reference_executed
                day_buy_notional += reference_executed
                trade_rows.append(
                    _trade_record(
                        date,
                        symbol,
                        "buy",
                        shares,
                        reference_price,
                        execution_price,
                        requested_notional,
                        cap,
                        costs,
                    )
                )

        equity = cash + sum(holdings[s] * mark_price(s) for s in symbols)
        net_value = equity / initial_cash
        net_return = (
            net_value - 1.0 if not daily_rows else net_value / daily_rows[-1]["net_value"] - 1.0
        )
        denominator = initial_cash if not daily_rows else daily_rows[-1]["equity"]
        gross_return = net_return + (day_fees + day_slippage) / denominator
        gross_nav *= 1.0 + gross_return
        gross_exposure = (
            sum(holdings[s] * mark_price(s) for s in symbols) / equity if equity > 0.0 else 0.0
        )
        daily_rows.append(
            {
                "date": date,
                "cash": cash,
                "equity": equity,
                "net_value": net_value,
                "nav": net_value,
                "gross_nav": gross_nav,
                "net_return": net_return,
                "gross_return": gross_return,
                "gross_exposure": gross_exposure,
                "net_exposure": gross_exposure,
                "turnover": day_reference_turnover / pre_equity if pre_equity > 0.0 else 0.0,
                "fees": day_fees,
                "slippage_cost": day_slippage,
                "total_cost": day_fees + day_slippage,
                "unfilled_notional": day_unfilled,
                "buy_notional": day_buy_notional,
                "sell_notional": day_sell_notional,
                "holdings": sum(1 for quantity in holdings.values() if quantity > 1e-12),
            }
        )

    daily = pd.DataFrame(daily_rows).set_index("date")
    running_peak = np.maximum.accumulate(
        np.concatenate(([1.0], daily["net_value"].to_numpy(dtype=float)))
    )[1:]
    daily["drawdown"] = daily["net_value"].to_numpy(dtype=float) / running_peak - 1.0
    trades = pd.DataFrame(trade_rows)
    if not trades.empty:
        trades = trades.set_index(["date", "symbol"]).sort_index()
    else:
        trades = pd.DataFrame(
            columns=[
                "symbol",
                "side",
                "shares",
                "reference_price",
                "price",
                "reference_notional",
                "notional",
                "requested_notional",
                "participation_cap",
                "commission",
                "stamp_tax",
                "transfer_fee",
                "slippage_cost",
                "fees",
                "total_cost",
                "status",
            ],
            index=pd.DatetimeIndex([], name="date"),
        )

    net_summary = performance_summary(daily["net_return"], periods_per_year=annualization)
    gross_summary = performance_summary(daily["gross_return"], periods_per_year=annualization)
    net_summary["total_return"] = float(daily["net_value"].iloc[-1] - 1.0)
    gross_summary["total_return"] = float(gross_nav - 1.0)
    metrics = {
        "net": net_summary,
        "gross": gross_summary,
        "total_fees": float(daily["fees"].sum()),
        "total_slippage": float(daily["slippage_cost"].sum()),
        "total_cost": float(daily["total_cost"].sum()),
        "total_turnover": float(daily["turnover"].sum()),
        "total_unfilled_notional": float(daily["unfilled_notional"].sum()),
    }
    assumptions = {
        "execution": "close on each execution-dated target row",
        "signal_timing": "target weights must already incorporate signal execution lag",
        "t_plus_one": "one order per symbol per day; no same-day resale",
        "short_selling": "not supported",
        "share_rounding": "fractional shares allowed; no board-lot model",
        "participation": "per-symbol executed shares capped by volume * max_participation; amount is a positive-liquidity check",
        "price_adjustment": bars.attrs.get("price_adjustment", "undeclared"),
        "max_participation": participation,
        "price_limits": "no buys at limit_up; no sells at limit_down",
        "suspension": "tradable=False and missing bars/prices are untradable",
        "symbols_without_bars": sorted(unknown_symbols),
        "gross_return": "net return plus same-day itemized economic costs / prior equity",
        "initial_cash": initial_cash,
        "annualization": annualization,
        "cost_model": {
            "commission_bps": model.commission_bps,
            "min_commission": model.min_commission,
            "stamp_tax_bps": model.stamp_tax_bps,
            "transfer_fee_bps": model.transfer_fee_bps,
            "slippage_bps": model.slippage_bps,
        },
    }
    return BacktestResult(daily, trades, metrics, assumptions)


class BacktestEngine:
    """Reusable configuration wrapper around :func:`run_backtest`."""

    def __init__(
        self,
        *,
        cost_model: CostModel | None = None,
        initial_cash: float = 1_000_000.0,
        max_participation: float = 0.1,
        annualization: int = 252,
    ) -> None:
        self.cost_model = CostModel() if cost_model is None else cost_model
        self.initial_cash = initial_cash
        self.max_participation = max_participation
        self.annualization = annualization

    def run(self, bars: pd.DataFrame, target_weights: pd.DataFrame | pd.Series) -> BacktestResult:
        """Backtest execution-dated target weights."""
        return run_backtest(
            bars,
            target_weights,
            cost_model=self.cost_model,
            initial_cash=self.initial_cash,
            max_participation=self.max_participation,
            annualization=self.annualization,
        )

    def run_signals(
        self,
        bars: pd.DataFrame,
        signals: pd.Series,
        policy: TargetWeightPolicy | None = None,
    ) -> BacktestResult:
        """Construct delayed targets with ``policy`` and backtest them."""
        selected_policy = TargetWeightPolicy() if policy is None else policy
        targets = build_target_weights(
            signals,
            bars,
            top_k=selected_policy.top_k,
            top_frac=selected_policy.top_frac,
            max_weight=selected_policy.max_weight,
            industry_cap=selected_policy.industry_cap,
            min_amount=selected_policy.min_amount,
            execution_lag=selected_policy.execution_lag,
            exclude_st=selected_policy.exclude_st,
        )
        return self.run(bars, targets)


__all__ = ["BacktestEngine", "BacktestResult", "run_backtest"]

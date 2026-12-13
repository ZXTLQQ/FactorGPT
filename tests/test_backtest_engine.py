from __future__ import annotations

import pandas as pd
import pytest

from factorgpt.backtest import (
    CostModel,
    TargetWeightPolicy,
    build_target_weights,
    run_backtest,
)


def _bars() -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", periods=4, freq="D")
    rows = []
    for date in dates:
        for symbol in ["A", "B"]:
            rows.append(
                {
                    "date": date,
                    "symbol": symbol,
                    "open": 10.0,
                    "high": 10.0,
                    "low": 10.0,
                    "close": 10.0,
                    "volume": 1_000_000,
                    "amount": 10_000_000.0,
                    "tradable": True,
                    "limit_up": False,
                    "limit_down": False,
                    "is_st": False,
                }
            )
    return pd.DataFrame(rows)


def _weights(date: str, a: float = 1.0) -> pd.DataFrame:
    return pd.DataFrame({"A": [a], "B": [0.0]}, index=pd.to_datetime([date]))


def test_costs_reduce_nav_and_stamp_tax_is_sell_only() -> None:
    bars = _bars()
    weights = pd.DataFrame(
        {"A": [1.0, 0.0], "B": [0.0, 0.0]},
        index=pd.to_datetime(["2024-01-01", "2024-01-02"]),
    )
    free = run_backtest(bars, weights, cost_model=CostModel(0, 0, 0, 0, 0))
    taxed = run_backtest(
        bars,
        weights,
        cost_model=CostModel(
            commission_bps=0,
            min_commission=0,
            stamp_tax_bps=10,
            transfer_fee_bps=0,
            slippage_bps=0,
        ),
    )
    assert taxed.daily.net_value.iloc[-1] < free.daily.net_value.iloc[-1]
    sells = taxed.trades.loc[taxed.trades.side == "sell"]
    buys = taxed.trades.loc[taxed.trades.side == "buy"]
    assert buys.stamp_tax.sum() == 0.0
    assert sells.stamp_tax.iloc[0] == pytest.approx(sells.notional.iloc[0] * 0.001)
    assert taxed.metrics["total_cost"] > 0.0


def test_initial_nav_one_is_included_in_drawdown() -> None:
    model = CostModel(commission_bps=0, min_commission=100, stamp_tax_bps=0)
    result = run_backtest(_bars(), _weights("2024-01-01"), cost_model=model)
    first_nav = result.daily.net_value.iloc[0]
    assert first_nav < 1.0
    assert result.daily.drawdown.iloc[0] == pytest.approx(first_nav - 1.0)
    assert result.net_metrics["max_drawdown"] >= 1.0 - first_nav


def test_suspended_and_limit_up_buys_do_not_fill() -> None:
    bars = _bars()
    bars.loc[bars.symbol == "A", "tradable"] = False
    suspended = run_backtest(bars, _weights("2024-01-01"))
    assert suspended.trades.empty
    assert suspended.daily.cash.iloc[0] == 1_000_000.0
    assert suspended.daily.unfilled_notional.iloc[0] == pytest.approx(1_000_000.0)

    bars = _bars()
    bars.loc[bars.symbol == "A", "limit_up"] = True
    limited = run_backtest(bars, _weights("2024-01-01"))
    assert limited.trades.empty
    assert limited.daily.equity.iloc[0] == pytest.approx(1_000_000.0)


def test_limit_down_blocks_sale_and_participation_causes_partial_fill() -> None:
    bars = _bars()
    bars.loc[bars.symbol == "A", "amount"] = 1_000.0
    bars.loc[bars.symbol == "A", "volume"] = 100.0
    bought = run_backtest(
        bars,
        _weights("2024-01-01"),
        cost_model=CostModel(0, 0, 0, 0, 0),
        max_participation=0.1,
    )
    trade = bought.trades.iloc[0]
    assert trade.reference_notional == pytest.approx(100.0)
    assert trade.status == "partial"
    assert bought.daily.unfilled_notional.iloc[0] > 0.0

    bars.loc[bars.symbol == "A", "limit_down"] = True
    weights = pd.DataFrame(
        {"A": [1.0, 0.0], "B": [0.0, 0.0]},
        index=pd.to_datetime(["2024-01-01", "2024-01-02"]),
    )
    blocked = run_backtest(
        bars,
        weights,
        cost_model=CostModel(0, 0, 0, 0, 0),
        max_participation=1.0,
    )
    assert "sell" not in set(blocked.trades.side)
    assert blocked.daily.unfilled_notional.iloc[1] > 0.0


def test_holdings_drift_and_cash_are_marked_daily() -> None:
    bars = _bars()
    bars.loc[(bars.symbol == "A") & (bars.date == pd.Timestamp("2024-01-02")), "close"] = 20.0
    result = run_backtest(
        bars,
        _weights("2024-01-01", 0.5),
        cost_model=CostModel(0, 0, 0, 0, 0),
        max_participation=1.0,
    )
    assert result.daily.gross_exposure.iloc[0] == pytest.approx(0.5)
    assert result.daily.gross_exposure.iloc[1] > 0.5
    assert result.daily.cash.iloc[1] == pytest.approx(500_000.0)
    assert result.daily.net_value.iloc[1] == pytest.approx(1.5)


def test_portfolio_is_delayed_and_filters_st() -> None:
    bars = _bars()
    bars.loc[bars.symbol == "A", "is_st"] = True
    dates = pd.to_datetime(["2024-01-01"])
    signals = pd.Series(
        [2.0, 1.0],
        index=pd.MultiIndex.from_arrays([list(dates) * 2, ["A", "B"]], names=["date", "symbol"]),
    )
    targets = build_target_weights(signals, bars, top_k=1, execution_lag=1)
    assert targets.index.equals(pd.DatetimeIndex(["2024-01-02"]))
    assert targets.B.iloc[0] == 1.0
    assert targets.A.iloc[0] == 0.0
    with pytest.raises(ValueError, match="execution_lag"):
        TargetWeightPolicy(execution_lag=0)


def test_negative_targets_are_explicitly_unsupported() -> None:
    with pytest.raises(NotImplementedError, match="short selling"):
        run_backtest(_bars(), _weights("2024-01-01", -0.5))


def test_participation_uses_shares_not_adjusted_price_scaled_amount() -> None:
    bars = _bars()
    bars["close"] = 40.0
    bars["volume"] = 100.0
    bars["amount"] = 1_000.0
    result = run_backtest(
        bars,
        _weights("2024-01-01"),
        cost_model=CostModel(0, 0, 0, 0, 0),
        max_participation=0.1,
    )
    trade = result.trades.iloc[0]
    assert trade.shares == pytest.approx(10.0)
    assert trade.reference_notional == pytest.approx(400.0)


def test_missing_symbol_bars_are_unfilled_not_silently_filled() -> None:
    weights = pd.DataFrame({"A": [0.0], "MISSING": [1.0]}, index=pd.to_datetime(["2024-01-01"]))
    result = run_backtest(_bars(), weights)
    assert result.trades.empty
    assert result.daily.unfilled_notional.iloc[0] == pytest.approx(1_000_000.0)
    assert result.assumptions["symbols_without_bars"] == ["MISSING"]


def test_string_false_is_not_accepted_as_a_boolean_flag() -> None:
    bars = _bars()
    bars["tradable"] = "False"
    with pytest.raises(ValueError, match="boolean"):
        run_backtest(bars, _weights("2024-01-01"))

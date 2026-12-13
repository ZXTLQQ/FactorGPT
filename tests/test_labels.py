from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from factorgpt.labels import cross_sectional_rank_label, forward_returns


def _bars(prices: list[float]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=len(prices), freq="D"),
            "symbol": "A",
            "close": prices,
        }
    )


def test_five_day_forward_return_has_exact_entry_and_exit() -> None:
    bars = _bars([10, 11, 12, 13, 14, 15, 16, 17])
    result = forward_returns(bars, horizon=5, execution_lag=1, trading_dates=bars["date"])

    assert result.iloc[0] == pytest.approx(16.0 / 11.0 - 1.0)
    assert result.iloc[1] == pytest.approx(17.0 / 12.0 - 1.0)
    assert result.iloc[2:].isna().all()


def test_execution_lag_and_horizon_are_both_applied() -> None:
    bars = _bars([10, 11, 12, 13, 14])
    result = forward_returns(bars, horizon=1, execution_lag=2, trading_dates=bars["date"])
    assert result.iloc[0] == pytest.approx(13.0 / 12.0 - 1.0)
    assert result.iloc[1] == pytest.approx(14.0 / 13.0 - 1.0)
    assert result.iloc[2:].isna().all()


def test_labels_are_independent_per_symbol_and_keep_tail_nan() -> None:
    first = _bars([10, 11, 12, 13])
    second = _bars([100, 90, 81, 72])
    second["symbol"] = "B"
    bars = pd.concat([first, second], ignore_index=True).iloc[::-1]
    result = forward_returns(bars, trading_dates=first["date"])
    date = pd.Timestamp("2024-01-01")
    assert result.loc[(date, "A")] == pytest.approx(12 / 11 - 1)
    assert result.loc[(date, "B")] == pytest.approx(81 / 90 - 1)
    assert (
        result.sort_index().groupby(level="symbol").apply(lambda x: x.iloc[-2:].isna().all()).all()
    )


def test_forward_returns_reject_duplicates_and_invalid_arguments() -> None:
    bars = _bars([10, 11, 12])
    with pytest.raises(ValueError, match="duplicate"):
        forward_returns(pd.concat([bars.iloc[[0]], bars.iloc[[0]]]))
    with pytest.raises(ValueError, match="horizon"):
        forward_returns(bars, horizon=0)
    with pytest.raises(ValueError, match="execution_lag"):
        forward_returns(bars, execution_lag=0)
    with pytest.raises(TypeError, match="horizon"):
        forward_returns(bars, horizon=1.5)
    with pytest.raises(ValueError, match="positive"):
        forward_returns(_bars([10, 0, 12]))


def test_cross_sectional_rank_label_is_daily_and_constant_safe() -> None:
    index = pd.MultiIndex.from_product(
        [pd.to_datetime(["2024-01-01", "2024-01-02"]), list("ABC")],
        names=["date", "symbol"],
    )
    signal = pd.Series([1, 2, 3, 7, 7, 7], index=index, dtype=float)
    result = cross_sectional_rank_label(signal)
    first = result.xs("2024-01-01")
    expected = pd.Series([1 / 3, 2 / 3, 1.0], index=list("ABC"))
    expected = (expected - expected.mean()) / expected.std(ddof=0)
    np.testing.assert_allclose(first.to_numpy(), expected.to_numpy())
    np.testing.assert_array_equal(result.xs("2024-01-02").to_numpy(), np.zeros(3))


def test_sparse_calendar_gaps_produce_nan_instead_of_crossing_regimes() -> None:
    bars = pd.DataFrame(
        {
            "date": pd.to_datetime(
                ["2024-01-01", "2024-01-02", "2024-01-10", "2024-01-11", "2024-01-12"]
            ),
            "symbol": "A",
            "close": [10.0, 11.0, 20.0, 21.0, 22.0],
        }
    )
    with pytest.raises(ValueError, match="trading_dates"):
        forward_returns(bars, horizon=1, execution_lag=1)
    result = forward_returns(
        bars,
        horizon=1,
        execution_lag=1,
        trading_dates=pd.date_range("2024-01-01", "2024-01-12", freq="D"),
    )
    assert pd.isna(result.loc[(pd.Timestamp("2024-01-02"), "A")])
    assert result.loc[(pd.Timestamp("2024-01-10"), "A")] == pytest.approx(22 / 21 - 1)


def test_singleton_cross_section_has_no_supervision_label() -> None:
    index = pd.MultiIndex.from_tuples([(pd.Timestamp("2024-01-01"), "A")], names=["date", "symbol"])
    result = cross_sectional_rank_label(pd.Series([0.01], index=index))
    assert pd.isna(result.iloc[0])

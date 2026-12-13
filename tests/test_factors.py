from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from factorgpt.data import generate_synthetic_data, point_in_time
from factorgpt.factors import (
    BUILTIN_FACTORS,
    amihud_20,
    factor_catalog,
    momentum_20_5,
    neutralize,
    quality_roe,
    reversal_5,
    volatility_20,
    winsorize_mad,
    zscore,
)
from factorgpt.factors.base import bars_index


def _dataset(days: int = 36, symbols: int = 8):
    return generate_synthetic_data(n_days=days, n_symbols=symbols, seed=19)


def _perturb_future(bars: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    changed = bars.copy(deep=True)
    future = changed["date"] > cutoff
    price_columns = ["open", "high", "low", "close", "vwap"]
    changed.loc[future, price_columns] *= 1.8
    changed.loc[future, "amount"] *= 1.8
    changed.loc[future, "market_cap"] *= 1.8
    return changed


def test_builtin_catalog_has_complete_metadata() -> None:
    expected = {"momentum_20_5", "reversal_5", "volatility_20", "amihud_20", "quality_roe"}
    catalog = factor_catalog()

    assert set(BUILTIN_FACTORS) == expected
    assert set(catalog["name"]) == expected
    assert catalog.notna().all().all()
    assert (catalog["lookback"] >= 0).all()
    assert (catalog["execution_lag"] >= 0).all()


def test_strict_warmup_and_output_index() -> None:
    dataset = _dataset()
    expectations = [(momentum_20_5, 25), (reversal_5, 5), (volatility_20, 20)]

    for factor, first_valid_position in expectations:
        result = factor(dataset.bars)
        assert result.index.names == ["date", "symbol"]
        per_symbol = result.xs(dataset.bars["symbol"].iloc[0], level="symbol")
        assert per_symbol.iloc[:first_valid_position].isna().all()
        assert per_symbol.iloc[first_valid_position:].notna().all()

    amihud = amihud_20(dataset.bars).xs(dataset.bars["symbol"].iloc[0], level="symbol")
    assert amihud.iloc[:20].isna().all()


@pytest.mark.parametrize("factor", [momentum_20_5, reversal_5, volatility_20, amihud_20])
def test_future_bar_perturbation_cannot_change_past_factors(factor) -> None:
    dataset = _dataset()
    cutoff = dataset.trading_dates[25]
    before = factor(dataset.bars)
    after = factor(_perturb_future(dataset.bars, cutoff))

    pd.testing.assert_series_equal(
        before.loc[before.index.get_level_values("date") <= cutoff],
        after.loc[after.index.get_level_values("date") <= cutoff],
    )


def test_quality_factor_consumes_only_pit_projection() -> None:
    dataset = _dataset()
    pit = point_in_time(dataset.announcements, dataset.trading_dates, lag=1)

    result = quality_roe(dataset.bars, pit=pit)
    expected = pit.set_index(["date", "symbol"])["value"].reindex(result.index)

    pd.testing.assert_series_equal(result, expected.rename("quality_roe"))
    with pytest.raises(ValueError, match="date/symbol/value"):
        quality_roe(dataset.bars, pit=dataset.announcements)


def test_daily_preprocessing_is_causal_under_future_perturbation() -> None:
    dataset = _dataset()
    index = bars_index(dataset.bars)
    rng = np.random.default_rng(42)
    factor = pd.Series(rng.normal(size=len(index)), index=index, name="raw")
    covariates = dataset.bars[["date", "symbol", "industry", "market_cap"]].copy()
    symbols = sorted(covariates["symbol"].unique())
    covariates["industry"] = covariates["symbol"].map(
        lambda symbol: "A" if symbols.index(symbol) < len(symbols) // 2 else "B"
    )
    cutoff = dataset.trading_dates[25]
    future = factor.index.get_level_values("date") > cutoff
    changed_factor = factor.copy()
    changed_factor.loc[future] += 1_000
    changed_covariates = covariates.copy(deep=True)
    row_future = changed_covariates["date"] > cutoff
    changed_covariates.loc[row_future, "market_cap"] *= 100
    changed_covariates.loc[row_future, "industry"] = "future_only"

    for transform in (winsorize_mad, zscore):
        before = transform(factor)
        after = transform(changed_factor)
        pd.testing.assert_series_equal(before.loc[~future], after.loc[~future])

    before_neutral = neutralize(factor, covariates)
    after_neutral = neutralize(changed_factor, changed_covariates)
    pd.testing.assert_series_equal(before_neutral.loc[~future], after_neutral.loc[~future])


def test_preprocessing_handles_constant_and_empty_cross_sections_without_warning() -> None:
    dataset = _dataset()
    index = bars_index(dataset.bars)
    constant = pd.Series(1.0, index=index, name="constant")

    assert zscore(constant).isna().all()
    empty = constant.iloc[:0]
    covariates = dataset.bars[["date", "symbol", "industry", "market_cap"]]
    assert winsorize_mad(empty).empty
    assert zscore(empty).empty
    assert neutralize(empty, covariates).empty


def test_mad_clipping_and_static_snapshot_rejection() -> None:
    index = pd.MultiIndex.from_product(
        [[pd.Timestamp("2024-01-02")], list("abcde")], names=["date", "symbol"]
    )
    factor = pd.Series([0.0, 1.0, 2.0, 3.0, 100.0], index=index)

    clipped = winsorize_mad(factor)

    assert clipped.iloc[-1] < 100.0
    assert clipped.iloc[2] == 2.0
    static = pd.DataFrame(
        {"symbol": list("abcde"), "industry": list("aaabb"), "market_cap": np.arange(5) + 1}
    )
    with pytest.raises(ValueError, match="date"):
        neutralize(factor, static)

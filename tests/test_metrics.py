from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from factorgpt.validation.metrics import (
    annual_return,
    annual_volatility,
    benchmark_excess,
    ic,
    icir,
    information_ratio,
    max_drawdown,
    performance_summary,
    rank_ic,
    sharpe_ratio,
    sortino_ratio,
)


def _keyed(values: list[float]) -> pd.Series:
    index = pd.MultiIndex.from_arrays(
        [pd.to_datetime(["2024-01-01"] * 3 + ["2024-01-02"] * 3), list("ABCABC")],
        names=["date", "symbol"],
    )
    return pd.Series(values, index=index, dtype=float)


def test_ic_and_rank_ic_have_known_values() -> None:
    factor = _keyed([1, 2, 3, 1, 2, 3])
    returns = _keyed([2, 4, 6, 3, 2, 1])
    assert ic(factor, returns).iloc[0] == pytest.approx(1.0)
    assert rank_ic(factor, returns).iloc[0] == pytest.approx(1.0)
    assert rank_ic(factor, returns).iloc[1] == pytest.approx(-1.0)


def test_empty_and_constant_metrics_are_nan_without_warnings() -> None:
    assert np.isnan(annual_return([]))
    assert annual_volatility([0.01, 0.01]) == 0.0
    assert np.isnan(sharpe_ratio([0.01, 0.01]))
    assert np.isnan(sortino_ratio([0.01, 0.02]))
    assert np.isnan(icir([0.2, 0.2]))
    constant = _keyed([1, 1, 1, 1, 1, 1])
    assert ic(constant, constant).isna().all()


def test_geometric_annualization_and_initial_drawdown() -> None:
    returns = pd.Series([0.1, -0.1])
    assert annual_return(returns, periods_per_year=2) == pytest.approx(-0.01)
    assert max_drawdown(pd.Series([-0.1, 0.2])) == pytest.approx(0.1)
    summary = performance_summary(returns, periods_per_year=2)
    assert summary["total_return"] == pytest.approx(-0.01)
    assert summary["annual_return"] == pytest.approx(-0.01)


def test_icir_annualization_and_benchmark_information_ratio() -> None:
    values = pd.Series([0.1, 0.2, 0.3])
    expected = values.mean() / values.std(ddof=1) * np.sqrt(252)
    assert icir(values) == pytest.approx(expected)
    returns = pd.Series([0.02, 0.03, 0.01], index=list("abc"))
    benchmark = pd.Series([0.01, 0.01, 0.01], index=list("abc"))
    active = benchmark_excess(returns, benchmark)
    np.testing.assert_allclose(active, [0.01, 0.02, 0.0])
    expected_ir = active.mean() / active.std(ddof=1) * np.sqrt(252)
    assert information_ratio(returns, benchmark) == pytest.approx(expected_ir)

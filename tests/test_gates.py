from __future__ import annotations

import numpy as np
import pytest

from factorgpt.validation.gates import (
    bh_fdr,
    cscv_pbo,
    deflated_sharpe_ratio,
    newey_west_gate,
    newey_west_tstat,
)


def test_newey_west_lag_zero_exact_value_and_insufficient_state() -> None:
    values = np.array([1.0, 2.0, 3.0])
    # gamma0 = 2/3, se = sqrt(gamma0/n), mean = 2.
    expected = 2.0 / np.sqrt((2.0 / 3.0) / 3.0)
    assert newey_west_tstat(values, lags=0) == pytest.approx(expected)
    gate = newey_west_gate([1.0, 1.0], lags=0)
    assert gate.status == "insufficient"
    assert gate.passed is None


def test_bh_fdr_returns_monotone_adjusted_q_values() -> None:
    rejected, q_values = bh_fdr([0.001, 0.02, 0.03, 0.2], alpha=0.05, return_q=True)
    np.testing.assert_array_equal(rejected, [True, True, True, False])
    np.testing.assert_allclose(q_values, [0.004, 0.04, 0.04, 0.2])


def test_dsr_becomes_stricter_as_trials_increase() -> None:
    rng = np.random.default_rng(42)
    returns = rng.normal(0.04, 1.0, 200)
    one = deflated_sharpe_ratio(returns, n_trials=1)
    many = deflated_sharpe_ratio(returns, n_trials=100)
    assert many.details["n_trials"] == 100
    assert (
        many.details["expected_max_sharpe_per_period"]
        > one.details["expected_max_sharpe_per_period"]
    )
    assert many.statistic < one.statistic
    assert deflated_sharpe_ratio([0.01, 0.02], n_trials=2).status == "insufficient"
    with pytest.raises(ValueError, match="n_trials"):
        deflated_sharpe_ratio(returns, n_trials=0)


def _overfit_matrix() -> np.ndarray:
    deviations = np.array([0.005, -0.005, 0.005, -0.005])[:, None]
    first = np.array([0.04, 0.02, 0.0, -0.02])[None, :] + deviations
    second = np.array([-0.02, 0.0, 0.02, 0.04])[None, :] + deviations
    return np.vstack([first, second])


def test_cscv_pbo_exact_small_matrix_and_stable_comparison() -> None:
    overfit = cscv_pbo(_overfit_matrix(), n_blocks=2)
    # With two blocks, A wins block 1 and is worst in block 2; D wins
    # block 2 and is worst in block 1. Both out-of-sample logits are negative.
    assert overfit.statistic == pytest.approx(1.0)
    assert overfit.details["n_splits"] == 2
    assert overfit.details["test_ranks"].tolist() == [1.0, 1.0]

    stable = cscv_pbo(np.vstack([_overfit_matrix()[:4], _overfit_matrix()[:4]]), n_blocks=2)
    assert stable.statistic == pytest.approx(0.0)
    assert overfit.statistic > stable.statistic


def test_cscv_reports_insufficient_instead_of_passing() -> None:
    result = cscv_pbo(np.ones((4, 2)), n_blocks=2)
    assert result.status == "insufficient"
    assert result.passed is None

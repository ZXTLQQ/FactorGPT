"""Statistical gates for factor discovery and strategy-selection overfitting."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from itertools import combinations
from math import comb, exp, log
from numbers import Real
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy.stats import binomtest, norm

GateStatus = Literal["pass", "fail", "insufficient"]


@dataclass(frozen=True)
class GateResult:
    """Structured result; insufficient input is never reported as a pass."""

    gate: str
    status: GateStatus
    statistic: float = float("nan")
    p_value: float = float("nan")
    threshold: float = float("nan")
    details: Mapping[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool | None:
        """True for pass, False for fail, and None for insufficient input."""
        if self.status == "insufficient":
            return None
        return self.status == "pass"

    @property
    def name(self) -> str:
        """Alias for the gate identifier."""
        return self.gate


def _finite_array(values: object) -> np.ndarray:
    if isinstance(values, (pd.Series, pd.Index)):
        array = pd.to_numeric(values, errors="raise").to_numpy(dtype=float)
    else:
        array = np.asarray(values, dtype=float)
    return np.ravel(array)[np.isfinite(np.ravel(array))]


def _lag_count(lags: int) -> int:
    if isinstance(lags, bool) or not isinstance(lags, (int, np.integer)):
        raise TypeError("lags must be an integer")
    if int(lags) < 0:
        raise ValueError("lags must be non-negative")
    return int(lags)


def newey_west_tstat(
    values: object,
    *,
    lags: int | None = None,
    null_mean: float = 0.0,
) -> float:
    """Return a mean t-statistic with a Bartlett Newey-West HAC variance.

    Autocovariances use denominator ``n`` and Bartlett weight
    ``1-k/(lags+1)``.  The default lag is
    ``floor(4*(n/100)**(2/9))``.  Zero long-run variance yields NaN.
    """
    array = _finite_array(values)
    n = len(array)
    if n < 2:
        return float("nan")
    if not isinstance(null_mean, Real) or not np.isfinite(float(null_mean)):
        raise ValueError("null_mean must be finite")
    max_lag = int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0))) if lags is None else _lag_count(lags)
    max_lag = min(max_lag, n - 1)
    centered = array - float(np.mean(array))
    long_run_variance = float(np.dot(centered, centered) / n)
    for lag in range(1, max_lag + 1):
        covariance = float(np.dot(centered[lag:], centered[:-lag]) / n)
        weight = 1.0 - lag / (max_lag + 1.0)
        long_run_variance += 2.0 * weight * covariance
    if long_run_variance <= 0.0 or not np.isfinite(long_run_variance):
        return float("nan")
    mean_error = float(np.mean(array) - float(null_mean))
    return float(mean_error / np.sqrt(long_run_variance / n))


def newey_west_gate(
    values: object,
    *,
    lags: int | None = None,
    null_mean: float = 0.0,
    alpha: float = 0.05,
    min_obs: int = 5,
) -> GateResult:
    """Gate a nonzero mean using a two-sided Newey-West normal test."""
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    array = _finite_array(values)
    statistic = newey_west_tstat(array, lags=lags, null_mean=null_mean)
    if len(array) < min_obs or not np.isfinite(statistic):
        return GateResult(
            "newey_west",
            "insufficient",
            statistic=statistic,
            threshold=alpha,
            details={"n": len(array), "reason": "too few observations or zero HAC variance"},
        )
    p_value = float(2.0 * norm.sf(abs(statistic)))
    return GateResult(
        "newey_west",
        "pass" if p_value < alpha else "fail",
        statistic=statistic,
        p_value=p_value,
        threshold=alpha,
        details={"n": len(array), "null_mean": float(null_mean)},
    )


def bh_fdr(
    p_values: object,
    *,
    alpha: float = 0.05,
    return_q: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Apply Benjamini-Hochberg FDR control to finite p-values.

    NaN p-values are retained as NaN q-values and are never rejected.  Set
    ``return_q=True`` to obtain both rejection flags and monotone adjusted
    q-values.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    raw = np.asarray(p_values, dtype=float).ravel()
    if np.isinf(raw).any() or ((raw[np.isfinite(raw)] < 0.0) | (raw[np.isfinite(raw)] > 1.0)).any():
        raise ValueError("p-values must lie in [0, 1] or be NaN")
    valid_positions = np.flatnonzero(np.isfinite(raw))
    rejected = np.zeros(len(raw), dtype=bool)
    adjusted = np.full(len(raw), np.nan, dtype=float)
    if len(valid_positions):
        valid = raw[valid_positions]
        order = np.argsort(valid, kind="mergesort")
        ranked = valid[order]
        m = len(valid)
        q_ranked = ranked * m / np.arange(1, m + 1, dtype=float)
        q_ranked = np.minimum.accumulate(q_ranked[::-1])[::-1]
        q_ranked = np.minimum(q_ranked, 1.0)
        q_valid = np.empty(m, dtype=float)
        q_valid[order] = q_ranked
        adjusted[valid_positions] = q_valid
        rejected[valid_positions] = q_valid <= alpha
    return (rejected, adjusted) if return_q else rejected


def benjamini_hochberg(p_values: object, *, alpha: float = 0.05) -> np.ndarray:
    """Return BH-FDR rejection flags."""
    return bh_fdr(p_values, alpha=alpha, return_q=False)


def _trial_count(n_trials: int) -> int:
    if isinstance(n_trials, bool) or not isinstance(n_trials, (int, np.integer)):
        raise TypeError("n_trials must be an integer")
    if int(n_trials) < 1:
        raise ValueError("n_trials must be >= 1")
    return int(n_trials)


def deflated_sharpe_ratio(
    returns: object,
    *,
    n_trials: int = 1,
    benchmark_sharpe: float = 0.0,
    sharpe_variance: float | None = None,
    alpha: float = 0.05,
    min_obs: int = 5,
) -> GateResult:
    """Return the Deflated Sharpe Ratio gate with multiplicity correction.

    ``n_trials`` records the number of attempted configurations, including
    unsuccessful ones, and must be at least one.  The observed Sharpe ratio is
    per-period.  Skewness and non-excess kurtosis adjust its sampling variance.
    For multiple trials, the expected maximum benchmark uses the usual
    Euler-Mascheroni extreme-value approximation.  Optionally supply the
    cross-trial Sharpe variance; otherwise the single-series sampling
    estimate is used.  DSR is the probability that the observed Sharpe exceeds
    this deflated benchmark, and passes at ``DSR >= 1-alpha``.
    """
    n_trials = _trial_count(n_trials)
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    if not np.isfinite(benchmark_sharpe):
        raise ValueError("benchmark_sharpe must be finite")
    array = _finite_array(returns)
    n = len(array)
    if n < max(3, min_obs):
        return GateResult(
            "deflated_sharpe",
            "insufficient",
            threshold=1.0 - alpha,
            details={"n": n, "n_trials": n_trials, "reason": "too few observations"},
        )
    centered = array - np.mean(array)
    variance = float(np.mean(centered * centered))
    if variance <= 0.0 or not np.isfinite(variance):
        return GateResult(
            "deflated_sharpe",
            "insufficient",
            threshold=1.0 - alpha,
            details={"n": n, "n_trials": n_trials, "reason": "zero return variance"},
        )
    sample_std = float(np.std(array, ddof=1))
    sharpe = float(np.mean(array) / sample_std)
    skewness = float(np.mean(centered**3) / variance**1.5)
    kurtosis = float(np.mean(centered**4) / variance**2)
    denominator = 1.0 - skewness * sharpe + (kurtosis - 1.0) * sharpe * sharpe / 4.0
    if denominator <= 0.0 or not np.isfinite(denominator):
        return GateResult(
            "deflated_sharpe",
            "insufficient",
            statistic=float("nan"),
            threshold=1.0 - alpha,
            details={"n": n, "n_trials": n_trials, "reason": "invalid Sharpe variance"},
        )
    if sharpe_variance is None:
        variance_of_sharpe = denominator / (n - 1.0)
    else:
        if isinstance(sharpe_variance, bool) or not isinstance(sharpe_variance, Real):
            raise TypeError("sharpe_variance must be a real number or None")
        variance_of_sharpe = float(sharpe_variance)
        if not np.isfinite(variance_of_sharpe) or variance_of_sharpe < 0.0:
            raise ValueError("sharpe_variance must be finite and non-negative")
    if n_trials == 1 or variance_of_sharpe == 0.0:
        expected_max = float(benchmark_sharpe)
    else:
        euler = 0.5772156649015329
        expected_max = float(benchmark_sharpe) + np.sqrt(variance_of_sharpe) * (
            (1.0 - euler) * norm.ppf(1.0 - 1.0 / n_trials)
            + euler * norm.ppf(1.0 - 1.0 / (n_trials * exp(1.0)))
        )
    numerator = (sharpe - expected_max) * np.sqrt(n - 1.0)
    dsr = float(norm.cdf(numerator / np.sqrt(denominator)))
    details = {
        "n": n,
        "n_trials": n_trials,
        "observed_sharpe_per_period": sharpe,
        "expected_max_sharpe_per_period": float(expected_max),
        "sharpe_variance": float(variance_of_sharpe),
        "skewness": skewness,
        "kurtosis_non_excess": kurtosis,
    }
    return GateResult(
        "deflated_sharpe",
        "pass" if dsr >= 1.0 - alpha else "fail",
        statistic=dsr,
        p_value=1.0 - dsr,
        threshold=1.0 - alpha,
        details=details,
    )


def _score_block(block: np.ndarray, metric: str) -> np.ndarray:
    means = np.mean(block, axis=0)
    if metric == "mean":
        return means
    stds = np.std(block, axis=0, ddof=1)
    scores = np.empty(block.shape[1], dtype=float)
    for index, (mean, std) in enumerate(zip(means, stds, strict=True)):
        if std > 0.0:
            scores[index] = mean / std
        elif mean > 0.0:
            scores[index] = np.inf
        elif mean < 0.0:
            scores[index] = -np.inf
        else:
            scores[index] = 0.0
    return scores


def cscv_pbo(
    returns: pd.DataFrame | np.ndarray,
    *,
    n_blocks: int = 16,
    metric: str = "sharpe",
    min_block_size: int = 2,
) -> GateResult:
    """Estimate Probability of Backtest Overfitting with genuine CSCV.

    Rows are ordered time observations and columns are strategy trials.  The
    matrix is split into an even number of contiguous blocks.  Every choice of
    half the blocks is training data and its complement is test data.  The
    strategy with best training score is ranked by its test score using
    average ties; ``logit(rank/(S+1))`` is negative when it is below the test
    median.  PBO is the fraction of negative logits.

    ``metric='sharpe'`` uses per-block means and pooled train/test sample
    standard deviations; ``metric='mean'`` is also available.  No rows are
    shuffled, preserving each strategy's within-block time ordering.
    """
    if isinstance(n_blocks, bool) or not isinstance(n_blocks, (int, np.integer)):
        raise TypeError("n_blocks must be an integer")
    n_blocks = int(n_blocks)
    if n_blocks < 2 or n_blocks % 2:
        raise ValueError("n_blocks must be an even integer >= 2")
    if metric not in {"sharpe", "mean"}:
        raise ValueError("metric must be 'sharpe' or 'mean'")
    if isinstance(min_block_size, bool) or not isinstance(min_block_size, (int, np.integer)):
        raise TypeError("min_block_size must be an integer")
    min_block_size = int(min_block_size)
    if min_block_size < 2:
        raise ValueError("min_block_size must be >= 2")
    frame = returns.copy() if isinstance(returns, pd.DataFrame) else pd.DataFrame(returns)
    matrix = frame.apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
    if matrix.ndim != 2:
        raise ValueError("returns must be a two-dimensional matrix")
    if np.isinf(matrix).any():
        raise ValueError("returns must not contain infinity")
    matrix = matrix[np.isfinite(matrix).all(axis=1)]
    n_obs, n_strategies = matrix.shape
    expected_splits = comb(n_blocks, n_blocks // 2)
    if n_strategies < 4 or n_strategies % 2 or n_obs < n_blocks * min_block_size:
        return GateResult(
            "cscv_pbo",
            "insufficient",
            threshold=0.5,
            details={
                "n": n_obs,
                "n_strategies": n_strategies,
                "n_blocks": n_blocks,
                "n_splits": 0,
                "reason": "need an even >=4 strategy count and at least min_block_size rows per block",
            },
        )

    edges = np.linspace(0, n_obs, n_blocks + 1, dtype=int)
    blocks = [matrix[edges[i] : edges[i + 1]] for i in range(n_blocks)]
    logits: list[float] = []
    selected: list[int] = []
    test_ranks: list[float] = []
    half = n_blocks // 2
    all_blocks = set(range(n_blocks))
    for train_blocks in combinations(range(n_blocks), half):
        test_blocks = sorted(all_blocks.difference(train_blocks))
        train = np.concatenate([blocks[i] for i in train_blocks], axis=0)
        test = np.concatenate([blocks[i] for i in test_blocks], axis=0)
        train_scores = _score_block(train, metric)
        best_score = np.max(train_scores)
        best = int(np.flatnonzero(train_scores == best_score)[0])
        test_scores = _score_block(test, metric)
        ranks = pd.Series(test_scores).rank(method="average", ascending=True).to_numpy(dtype=float)
        normalized_rank = float(ranks[best] / (n_strategies + 1.0))
        logits.append(float(log(normalized_rank / (1.0 - normalized_rank))))
        selected.append(best)
        test_ranks.append(float(ranks[best]))

    values = np.asarray(logits, dtype=float)
    pbo = float(np.mean(values < 0.0))
    negative_count = int(np.sum(values < 0.0))
    p_value = float(binomtest(negative_count, len(values), p=0.5, alternative="greater").pvalue)
    return GateResult(
        "cscv_pbo",
        "pass" if pbo < 0.5 else "fail",
        statistic=pbo,
        p_value=p_value,
        threshold=0.5,
        details={
            "n": n_obs,
            "n_strategies": n_strategies,
            "n_blocks": n_blocks,
            "n_splits": len(values),
            "expected_splits": expected_splits,
            "negative_logits": negative_count,
            "logits": values,
            "selected_strategies": np.asarray(selected, dtype=int),
            "test_ranks": np.asarray(test_ranks, dtype=float),
            "metric": metric,
        },
    )


def pbo(returns: pd.DataFrame | np.ndarray, **kwargs: Any) -> float:
    """Return only the CSCV PBO statistic (NaN for insufficient input)."""
    return cscv_pbo(returns, **kwargs).statistic


__all__ = [
    "GateResult",
    "GateStatus",
    "benjamini_hochberg",
    "bh_fdr",
    "cscv_pbo",
    "deflated_sharpe_ratio",
    "newey_west_gate",
    "newey_west_tstat",
    "pbo",
]

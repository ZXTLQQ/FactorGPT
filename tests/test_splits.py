from __future__ import annotations

import pandas as pd
import pytest

from factorgpt.validation.splits import (
    Fold,
    SplitError,
    WalkForwardSplitter,
    walk_forward_splits,
)


def test_h_greater_than_one_purge_and_embargo_exact_boundaries() -> None:
    dates = pd.bdate_range("2024-01-01", periods=30)
    # Supply repeated, reversed dates: splitting must still use sorted unique dates.
    supplied = dates.repeat(2)[::-1]

    folds = walk_forward_splits(
        supplied,
        train_size=10,
        test_size=3,
        execution_lag=2,
        horizon=3,
        embargo=2,
        step=10,
        n_splits=2,
    )

    first, second = folds
    assert first.train_dates == tuple(dates[:5])
    assert first.purge_dates == tuple(dates[5:10])
    assert first.test_dates == tuple(dates[10:13])
    assert first.embargo_dates == tuple(dates[13:15])
    assert not set(second.train_dates).intersection(dates[13:15])
    assert second.train_dates == tuple(dates[:13])
    assert second.purge_dates == tuple(dates[15:20])
    assert second.test_dates == tuple(dates[20:23])


def test_validation_has_purge_on_both_regime_boundaries() -> None:
    dates = pd.bdate_range("2024-01-01", periods=24)

    fold = walk_forward_splits(
        dates,
        train_size=10,
        validation_size=4,
        test_size=2,
        execution_lag=0,
        horizon=2,
        n_splits=1,
    )[0]

    assert fold.train_dates == tuple(dates[:8])
    assert fold.validation_dates == tuple(dates[10:12])
    assert fold.test_dates == tuple(dates[14:16])
    assert fold.purge_dates == tuple(dates[8:10]) + tuple(dates[12:14])


def test_confirmation_is_evaluation_only_and_fold_is_json_serializable() -> None:
    dates = pd.bdate_range("2024-01-01", periods=28)

    folds = WalkForwardSplitter(
        train_size=10,
        test_size=3,
        execution_lag=1,
        horizon=2,
        confirmation_size=2,
        n_splits=2,
    ).split(dates)

    for fold in folds:
        assert fold.confirmation_dates == tuple(dates[-2:])
        assert not set(fold.train_dates).intersection(fold.confirm_dates)
        assert not set(fold.test_dates).intersection(fold.confirm_dates)
        assert set(fold.confirm_dates).issubset(fold.evaluation_dates)
        assert Fold.from_json(fold.to_json()) == fold
        assert Fold.from_dict(fold.to_dict()) == fold


def test_insufficient_samples_or_requested_folds_raise_instead_of_full_sample_reuse() -> None:
    dates = pd.bdate_range("2024-01-01", periods=12)

    with pytest.raises(SplitError, match="insufficient"):
        walk_forward_splits(dates, train_size=10, test_size=3)
    with pytest.raises(SplitError, match="only 2 fit"):
        walk_forward_splits(dates, train_size=6, test_size=3, n_splits=3)
    with pytest.raises(SplitError, match="after purge"):
        walk_forward_splits(
            dates,
            train_size=3,
            test_size=2,
            execution_lag=2,
            horizon=2,
        )


def test_expanding_and_rolling_windows_remain_chronological() -> None:
    dates = pd.bdate_range("2024-01-01", periods=30)
    expanding = walk_forward_splits(
        dates, train_size=8, test_size=3, execution_lag=0, horizon=1, n_splits=3
    )
    rolling = walk_forward_splits(
        dates,
        train_size=8,
        test_size=3,
        execution_lag=0,
        horizon=1,
        n_splits=3,
        expanding=False,
    )

    assert expanding[0].train_dates[0] == dates[0]
    assert len(expanding[-1].train_dates) > len(expanding[0].train_dates)
    assert len({len(fold.train_dates) for fold in rolling}) == 1
    for folds in (expanding, rolling):
        for fold in folds:
            assert max(fold.train_dates) < min(fold.purge_dates)
            assert max(fold.purge_dates) < min(fold.test_dates)

"""Serializable causal walk-forward folds with exact purge and embargo dates."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from numbers import Integral
from typing import Any

import numpy as np
import pandas as pd


class SplitError(ValueError):
    """Raised when a causal split is impossible or has insufficient observations."""


def _date_tuple(values: Iterable[Any]) -> tuple[pd.Timestamp, ...]:
    dates = pd.DatetimeIndex(pd.to_datetime(list(values))).normalize()
    if dates.isna().any() or isinstance(dates.dtype, pd.DatetimeTZDtype):
        raise SplitError("fold dates must be non-null and timezone-naive")
    return tuple(dates)


@dataclass(frozen=True)
class Fold:
    """One walk-forward fold; every date collection is an immutable tuple.

    ``confirmation_dates`` are evaluation-only and disjoint from every training
    fold. ``purge_dates`` records both train/validation and validation/test gaps.
    ``embargo_dates`` contains exactly the requested dates immediately after test.
    """

    train_dates: tuple[pd.Timestamp, ...]
    test_dates: tuple[pd.Timestamp, ...]
    validation_dates: tuple[pd.Timestamp, ...] = ()
    confirmation_dates: tuple[pd.Timestamp, ...] = ()
    purge_dates: tuple[pd.Timestamp, ...] = ()
    embargo_dates: tuple[pd.Timestamp, ...] = ()
    fold_id: int = 0

    @property
    def val_dates(self) -> tuple[pd.Timestamp, ...]:
        """Alias for ``validation_dates``."""

        return self.validation_dates

    @property
    def confirm_dates(self) -> tuple[pd.Timestamp, ...]:
        """Alias for the evaluation-only ``confirmation_dates``."""

        return self.confirmation_dates

    @property
    def evaluation_dates(self) -> tuple[pd.Timestamp, ...]:
        """Return validation, test and confirmation dates in calendar order."""

        return tuple(sorted(self.validation_dates + self.test_dates + self.confirmation_dates))

    def to_dict(self) -> dict[str, Any]:
        """Convert the fold to a JSON-compatible dictionary of ISO date strings."""

        return {
            "fold_id": self.fold_id,
            "train_dates": [date.isoformat() for date in self.train_dates],
            "validation_dates": [date.isoformat() for date in self.validation_dates],
            "test_dates": [date.isoformat() for date in self.test_dates],
            "confirmation_dates": [date.isoformat() for date in self.confirmation_dates],
            "purge_dates": [date.isoformat() for date in self.purge_dates],
            "embargo_dates": [date.isoformat() for date in self.embargo_dates],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> Fold:
        """Reconstruct a fold from :meth:`to_dict` output."""

        return cls(
            fold_id=int(payload.get("fold_id", 0)),
            train_dates=_date_tuple(payload.get("train_dates", ())),
            validation_dates=_date_tuple(payload.get("validation_dates", ())),
            test_dates=_date_tuple(payload.get("test_dates", ())),
            confirmation_dates=_date_tuple(payload.get("confirmation_dates", ())),
            purge_dates=_date_tuple(payload.get("purge_dates", ())),
            embargo_dates=_date_tuple(payload.get("embargo_dates", ())),
        )

    def to_json(self) -> str:
        """Serialize this fold as deterministic JSON."""

        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True)

    @classmethod
    def from_json(cls, payload: str) -> Fold:
        """Deserialize a fold produced by :meth:`to_json`."""

        return cls.from_dict(json.loads(payload))


def _unique_dates(dates: Iterable[Any] | pd.DataFrame) -> pd.DatetimeIndex:
    source = dates["date"] if isinstance(dates, pd.DataFrame) else dates
    if isinstance(source, pd.DataFrame):
        raise SplitError("dates must be an iterable or a DataFrame with one date column")
    parsed = pd.DatetimeIndex(pd.to_datetime(list(source))).normalize()
    if parsed.isna().any() or isinstance(parsed.dtype, pd.DatetimeTZDtype):
        raise SplitError("split dates must be non-null and timezone-naive")
    return parsed.unique().sort_values()


def _integer(name: str, value: int, *, minimum: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < minimum:
        raise SplitError(f"{name} must be an integer >= {minimum}")
    return int(value)


def walk_forward_splits(
    dates: Iterable[Any] | pd.DataFrame,
    *,
    train_size: int,
    test_size: int,
    validation_size: int = 0,
    n_splits: int | None = None,
    step: int | None = None,
    expanding: bool = True,
    execution_lag: int = 1,
    horizon: int = 1,
    embargo: int = 0,
    confirmation_size: int = 0,
) -> list[Fold]:
    """Create chronological folds on unique dates, never by shuffling rows.

    ``train_size`` is the candidate training-window length before purging. The
    final ``execution_lag + horizon`` candidate dates are excluded before each
    evaluation regime. If validation is requested, the same purge is applied at
    its train and test boundaries. ``embargo`` dates after every test block are
    excluded from all later training folds. ``step`` defaults to the complete
    validation/test block plus embargo so evaluation and embargo cannot overlap.

    The last ``confirmation_size`` unique dates are reserved before any fold is
    built and appear only as evaluation-only confirmation data. A request with no
    feasible fold raises :class:`SplitError`; no full-sample fallback is performed.
    """

    calendar = _unique_dates(dates)
    train_length = _integer("train_size", train_size, minimum=1)
    test_length = _integer("test_size", test_size, minimum=1)
    validation_length = _integer("validation_size", validation_size, minimum=0)
    embargo_length = _integer("embargo", embargo, minimum=0)
    lag = _integer("execution_lag", execution_lag, minimum=0)
    holding = _integer("horizon", horizon, minimum=1)
    confirmation_length = _integer("confirmation_size", confirmation_size, minimum=0)
    purge_length = lag + holding
    evaluation_length = validation_length + test_length
    if train_length <= purge_length:
        raise SplitError(
            f"train_size={train_length} leaves no training dates after purge={purge_length}"
        )
    if validation_length and validation_length <= purge_length:
        raise SplitError(
            f"validation_size={validation_length} leaves no validation dates after "
            f"purge={purge_length}"
        )
    step_length = (
        evaluation_length + embargo_length if step is None else _integer("step", step, minimum=1)
    )
    if step_length < evaluation_length + embargo_length:
        raise SplitError("step must cover validation/test plus embargo dates")

    available = len(calendar) - confirmation_length
    minimum = train_length + evaluation_length
    if available < minimum:
        raise SplitError(
            f"insufficient unique dates: need at least {minimum} before confirmation, "
            f"got {available}"
        )
    max_splits = (available - minimum) // step_length + 1
    if n_splits is None:
        split_count = max_splits
    else:
        split_count = _integer("n_splits", n_splits, minimum=1)
        if split_count > max_splits:
            raise SplitError(
                f"requested {split_count} folds but only {max_splits} fit without reuse"
            )
    if split_count < 1:
        raise SplitError("insufficient unique dates for even one walk-forward fold")

    confirmation = tuple(calendar[available:]) if confirmation_length else ()
    folds: list[Fold] = []
    previous_embargoes: set[pd.Timestamp] = set()
    for fold_id in range(split_count):
        validation_start = train_length + fold_id * step_length
        test_start = validation_start + validation_length
        test_end = test_start + test_length
        training_start = 0 if expanding else validation_start - train_length
        raw_train = calendar[training_start:validation_start]
        if purge_length:
            train = raw_train[:-purge_length]
            train_purge = raw_train[-purge_length:]
        else:
            train = raw_train
            train_purge = raw_train[:0]
        if previous_embargoes:
            train = train[~train.isin(previous_embargoes)]
        if len(train) == 0:
            raise SplitError(f"fold {fold_id} has no training dates after purge/embargo")

        if validation_length:
            raw_validation = calendar[validation_start:test_start]
            validation = raw_validation[:-purge_length]
            validation_purge = raw_validation[-purge_length:]
        else:
            validation = calendar[:0]
            validation_purge = calendar[:0]
        test = calendar[test_start:test_end]
        current_embargo = calendar[test_end : test_end + embargo_length]
        purge = train_purge.union(validation_purge).sort_values()
        fold = Fold(
            train_dates=tuple(train),
            validation_dates=tuple(validation),
            test_dates=tuple(test),
            confirmation_dates=confirmation,
            purge_dates=tuple(purge),
            embargo_dates=tuple(current_embargo),
            fold_id=fold_id,
        )
        folds.append(fold)
        previous_embargoes.update(current_embargo)
    return folds


@dataclass(frozen=True)
class WalkForwardSplitter:
    """Reusable configuration object for :func:`walk_forward_splits`."""

    train_size: int
    test_size: int
    validation_size: int = 0
    n_splits: int | None = None
    step: int | None = None
    expanding: bool = True
    execution_lag: int = 1
    horizon: int = 1
    embargo: int = 0
    confirmation_size: int = 0

    def split(self, dates: Iterable[Any] | pd.DataFrame) -> list[Fold]:
        """Generate folds for a new date collection using this configuration."""

        return walk_forward_splits(
            dates,
            train_size=self.train_size,
            test_size=self.test_size,
            validation_size=self.validation_size,
            n_splits=self.n_splits,
            step=self.step,
            expanding=self.expanding,
            execution_lag=self.execution_lag,
            horizon=self.horizon,
            embargo=self.embargo,
            confirmation_size=self.confirmation_size,
        )


walk_forward = walk_forward_splits

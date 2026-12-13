"""Factor metadata, computation protocol and deterministic registry."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from numbers import Integral
from typing import Any, Protocol, runtime_checkable

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class FactorSpec:
    """Immutable metadata describing a factor's causality and operational contract."""

    name: str
    version: str
    lookback: int
    execution_lag: int
    source: str
    severity: str

    def __post_init__(self) -> None:
        """Reject incomplete metadata or invalid non-negative window declarations."""

        for field_name in ("name", "version", "source", "severity"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"FactorSpec.{field_name} must be a non-empty string")
        for field_name in ("lookback", "execution_lag"):
            value = getattr(self, field_name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < 0:
                raise ValueError(f"FactorSpec.{field_name} must be a non-negative integer")


@runtime_checkable
class Factor(Protocol):
    """Protocol implemented by causal factors returning date/symbol series."""

    spec: FactorSpec

    def compute(self, data: pd.DataFrame, **kwargs: Any) -> pd.Series:
        """Compute one value per input key, preserving warm-up rows as NaN."""
        ...


def validate_factor_series(values: pd.Series) -> pd.Series:
    """Validate the common factor output index and numeric value dtype.

    A valid result has unique, sorted ``(date, symbol)`` MultiIndex keys, normalized
    timezone-naive dates and non-empty string symbols. NaN is permitted for warm-up
    and unavailable inputs; infinite factor values are rejected.
    """

    if not isinstance(values, pd.Series) or not isinstance(values.index, pd.MultiIndex):
        raise ValueError("factor output must be a Series with a MultiIndex")
    if list(values.index.names) != ["date", "symbol"]:
        raise ValueError("factor index names must be ['date', 'symbol']")
    if values.index.has_duplicates:
        raise ValueError("factor output keys must be unique")
    if not values.index.is_monotonic_increasing:
        raise ValueError("factor output must be sorted by date then symbol")
    dates = pd.DatetimeIndex(values.index.get_level_values("date"))
    if dates.isna().any() or not dates.equals(dates.normalize()):
        raise ValueError("factor dates must be normalized and non-null")
    symbols = values.index.get_level_values("symbol")
    if not symbols.map(lambda value: isinstance(value, str) and bool(value.strip())).all():
        raise ValueError("factor symbols must be non-empty strings")
    array = values.to_numpy(dtype=float, na_value=np.nan)
    if np.isinf(array).any():
        raise ValueError("factor values cannot be infinite")
    return values


def series_from_wide(wide: pd.DataFrame, name: str) -> pd.Series:
    """Flatten a sorted date-by-symbol matrix into the standard factor index."""

    dates = pd.DatetimeIndex(wide.index).sort_values()
    symbols = pd.Index(sorted(wide.columns), dtype=object)
    aligned = wide.reindex(index=dates, columns=symbols)
    index = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])
    values = pd.Series(aligned.to_numpy().reshape(-1, order="C"), index=index, name=name)
    return validate_factor_series(values)


def bars_index(bars: pd.DataFrame) -> pd.MultiIndex:
    """Build a validated standard factor index from normalized long-form bars."""

    index = pd.MultiIndex.from_arrays(
        [bars["date"].to_numpy(), bars["symbol"].to_numpy()],
        names=["date", "symbol"],
    )
    empty = pd.Series(np.nan, index=index, dtype=float)
    validate_factor_series(empty)
    return index


@dataclass(frozen=True)
class FunctionalFactor:
    """Adapt a Python callable to the :class:`Factor` protocol."""

    spec: FactorSpec
    function: Callable[..., pd.Series]

    def compute(self, data: pd.DataFrame, **kwargs: Any) -> pd.Series:
        """Evaluate the wrapped callable and enforce the common output contract."""

        return validate_factor_series(self.function(data, **kwargs))

    def __call__(self, data: pd.DataFrame, **kwargs: Any) -> pd.Series:
        """Allow a registered factor to be called like a plain function."""

        return self.compute(data, **kwargs)


class FactorRegistry:
    """In-memory registry keyed by unique factor name."""

    def __init__(self) -> None:
        """Create an empty registry."""

        self._factors: dict[str, Factor] = {}

    def register(self, factor: Factor) -> Factor:
        """Register and return a factor, rejecting duplicate or incomplete specs."""

        spec = getattr(factor, "spec", None)
        if not isinstance(spec, FactorSpec):
            raise TypeError("registered factors must expose a FactorSpec")
        if spec.name in self._factors:
            raise ValueError(f"factor already registered: {spec.name}")
        self._factors[spec.name] = factor
        return factor

    def get(self, name: str) -> Factor:
        """Return a named factor or raise a descriptive KeyError."""

        try:
            return self._factors[name]
        except KeyError as exc:
            raise KeyError(f"unknown factor: {name}") from exc

    def names(self) -> tuple[str, ...]:
        """Return factor names in deterministic registration order."""

        return tuple(self._factors)

    def catalog(self) -> pd.DataFrame:
        """Return all factor specifications as a serializable DataFrame."""

        columns = ["name", "version", "lookback", "execution_lag", "source", "severity"]
        rows = [
            {
                "name": factor.spec.name,
                "version": factor.spec.version,
                "lookback": factor.spec.lookback,
                "execution_lag": factor.spec.execution_lag,
                "source": factor.spec.source,
                "severity": factor.spec.severity,
            }
            for factor in self._factors.values()
        ]
        return pd.DataFrame(rows, columns=columns)

    def __len__(self) -> int:
        """Return the number of registered factors."""

        return len(self._factors)

    def __iter__(self) -> Iterator[Factor]:
        """Iterate over factors in registration order."""

        return iter(self._factors.values())


registry = FactorRegistry()

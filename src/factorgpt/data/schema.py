"""Strict long-form market-data contract and panel conversion helpers."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_datetime64_any_dtype, is_numeric_dtype

REQUIRED_BAR_COLUMNS = (
    "date",
    "symbol",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "amount",
)
PRICE_COLUMNS = ("open", "high", "low", "close")
BOOLEAN_BAR_COLUMNS = ("tradable", "limit_up", "limit_down", "is_st")

_VOLUME_FACTORS = {
    "shares": 1.0,
    "share": 1.0,
    "股": 1.0,
    "lots": 100.0,
    "lot": 100.0,
    "手": 100.0,
}
_AMOUNT_FACTORS = {
    "cny": 1.0,
    "yuan": 1.0,
    "元": 1.0,
    "k_cny": 1_000.0,
    "thousand_yuan": 1_000.0,
    "千元": 1_000.0,
}
_PRICE_ADJUSTMENTS = {
    "none": "none",
    "raw": "none",
    "unadjusted": "none",
    "不复权": "none",
    "forward": "forward",
    "qfq": "forward",
    "前复权": "forward",
    "backward": "backward",
    "hfq": "backward",
    "后复权": "backward",
}


class DataContractError(ValueError):
    """Raised when a data frame violates the explicit market-data contract."""


def _metadata_or_argument(
    bars: pd.DataFrame,
    argument: str | None,
    key: str,
) -> str:
    value = argument if argument is not None else bars.attrs.get(key)
    if not isinstance(value, str) or not value.strip():
        raise DataContractError(
            f"missing {key!r}; declare it explicitly or set bars.attrs[{key!r}]"
        )
    return value.strip()


def _normalise_dates(values: pd.Series, column: str) -> pd.Series:
    try:
        converted = pd.to_datetime(values, errors="raise")
    except (TypeError, ValueError) as exc:
        raise DataContractError(f"{column} must contain valid datetimes") from exc
    if isinstance(converted.dtype, pd.DatetimeTZDtype):
        raise DataContractError(f"{column} must be timezone-naive datetime64")
    return converted.dt.normalize()


def normalise_bars(
    bars: pd.DataFrame,
    *,
    volume_unit: str | None = None,
    amount_unit: str | None = None,
    price_adjustment: str | None = None,
    vwap_adjustment: str | None = None,
) -> pd.DataFrame:
    """Return a sorted, validated copy using shares, CNY and naive normalized dates.

    Unit arguments are declarations, not inferred from magnitudes. Supported volume
    units are shares/lots (one lot is 100 shares); supported amount units are CNY
    and thousand CNY. ``price_adjustment`` must be ``none``, ``forward`` (qfq), or
    ``backward`` (hfq). The same declarations may instead be stored in ``attrs``.

    A supplied VWAP is never recomputed here. On adjusted bars its adjustment
    convention must be declared independently and must match the OHLC convention.
    Use :func:`compute_vwap` only on unadjusted bars after unit normalization.
    """

    if not isinstance(bars, pd.DataFrame):
        raise DataContractError("bars must be a pandas DataFrame")
    missing = sorted(set(REQUIRED_BAR_COLUMNS).difference(bars.columns))
    if missing:
        raise DataContractError(f"missing required bar columns: {missing}")

    volume_name = _metadata_or_argument(bars, volume_unit, "volume_unit")
    amount_name = _metadata_or_argument(bars, amount_unit, "amount_unit")
    adjustment_name = _metadata_or_argument(bars, price_adjustment, "price_adjustment")
    volume_key = volume_name.lower()
    amount_key = amount_name.lower()
    adjustment_key = adjustment_name.lower()
    if volume_key not in _VOLUME_FACTORS:
        raise DataContractError(f"unsupported volume_unit: {volume_name!r}")
    if amount_key not in _AMOUNT_FACTORS:
        raise DataContractError(f"unsupported amount_unit: {amount_name!r}")
    if adjustment_key not in _PRICE_ADJUSTMENTS:
        raise DataContractError(f"unsupported price_adjustment: {adjustment_name!r}")

    result = bars.copy(deep=True)
    result["date"] = _normalise_dates(result["date"], "date")
    if "list_date" in result:
        result["list_date"] = _normalise_dates(result["list_date"], "list_date")
    if result["symbol"].isna().any():
        raise DataContractError("symbol cannot be missing")
    result["symbol"] = result["symbol"].astype(object)

    for column in (*PRICE_COLUMNS, "volume", "amount", "market_cap", "vwap"):
        if column not in result:
            continue
        try:
            result[column] = pd.to_numeric(result[column], errors="raise")
        except (TypeError, ValueError) as exc:
            raise DataContractError(f"{column} must be numeric") from exc

    result["volume"] = result["volume"] * _VOLUME_FACTORS[volume_key]
    result["amount"] = result["amount"] * _AMOUNT_FACTORS[amount_key]
    result.attrs = dict(bars.attrs)
    result.attrs["volume_unit"] = "shares"
    result.attrs["amount_unit"] = "CNY"
    result.attrs["price_adjustment"] = _PRICE_ADJUSTMENTS[adjustment_key]

    if "vwap" in result:
        declared_vwap = vwap_adjustment or bars.attrs.get("vwap_adjustment")
        if declared_vwap is None:
            if result.attrs["price_adjustment"] != "none":
                raise DataContractError("adjusted bars with vwap require vwap_adjustment")
            declared_vwap = "none"
        if not isinstance(declared_vwap, str) or (
            declared_vwap.lower() not in _PRICE_ADJUSTMENTS
        ):
            raise DataContractError(f"unsupported vwap_adjustment: {declared_vwap!r}")
        result.attrs["vwap_adjustment"] = _PRICE_ADJUSTMENTS[declared_vwap.lower()]

    result = result.sort_values(["date", "symbol"], kind="mergesort").reset_index(drop=True)
    return validate_bars(result)


def _validate_numeric(
    bars: pd.DataFrame,
    column: str,
    *,
    positive: bool,
    allow_missing: bool = False,
) -> None:
    values = bars[column]
    if not is_numeric_dtype(values.dtype) or is_bool_dtype(values.dtype):
        raise DataContractError(f"{column} must have a non-boolean numeric dtype")
    array = values.to_numpy(dtype=float, na_value=np.nan)
    finite = np.isfinite(array)
    missing = values.isna().to_numpy()
    if not allow_missing and missing.any():
        raise DataContractError(f"{column} cannot contain missing values")
    if np.isinf(array).any():
        raise DataContractError(f"{column} cannot contain infinite values")
    comparable = array[finite]
    if positive and (comparable <= 0).any():
        raise DataContractError(f"{column} must be > 0")
    if not positive and (comparable < 0).any():
        raise DataContractError(f"{column} must be >= 0")


def validate_bars(bars: pd.DataFrame) -> pd.DataFrame:
    """Validate and return ``bars`` without modifying it or silently removing rows.

    The accepted schema is one unique ``(date, symbol)`` key per row, normalized
    timezone-naive dates, string symbols, positive finite OHLC prices, non-negative
    finite share volume and CNY amount, and deterministic date/symbol ordering.
    Canonical units and the price-adjustment convention are mandatory metadata in
    ``bars.attrs``. Optional boolean fields must have a non-null boolean dtype.
    """

    if not isinstance(bars, pd.DataFrame):
        raise DataContractError("bars must be a pandas DataFrame")
    missing = sorted(set(REQUIRED_BAR_COLUMNS).difference(bars.columns))
    if missing:
        raise DataContractError(f"missing required bar columns: {missing}")

    dates = bars["date"]
    if not is_datetime64_any_dtype(dates.dtype) or isinstance(
        dates.dtype, pd.DatetimeTZDtype
    ):
        raise DataContractError("date must have timezone-naive datetime64 dtype")
    if dates.isna().any() or not dates.eq(dates.dt.normalize()).all():
        raise DataContractError("date must be non-null and normalized to midnight")
    if bars["symbol"].isna().any() or not bars["symbol"].map(
        lambda value: isinstance(value, str) and bool(value.strip())
    ).all():
        raise DataContractError("symbol must contain non-empty Python strings")

    for column in PRICE_COLUMNS:
        _validate_numeric(bars, column, positive=True)
    _validate_numeric(bars, "volume", positive=False)
    _validate_numeric(bars, "amount", positive=False)

    open_values = bars["open"].to_numpy(dtype=float)
    high_values = bars["high"].to_numpy(dtype=float)
    low_values = bars["low"].to_numpy(dtype=float)
    close_values = bars["close"].to_numpy(dtype=float)
    upper_body = np.maximum(open_values, close_values)
    lower_body = np.minimum(open_values, close_values)
    if (
        (high_values < upper_body).any()
        or (low_values > lower_body).any()
        or (high_values < low_values).any()
    ):
        raise DataContractError("OHLC logic violated: low <= open/close <= high is required")
    no_volume = bars["volume"].to_numpy(dtype=float) == 0
    if no_volume.any() and (bars.loc[no_volume, "amount"].to_numpy(dtype=float) != 0).any():
        raise DataContractError("zero share volume requires zero CNY amount")

    duplicated = bars.duplicated(["date", "symbol"], keep=False)
    if duplicated.any():
        examples = bars.loc[duplicated, ["date", "symbol"]].head(3).to_dict("records")
        raise DataContractError(f"duplicate (date, symbol) keys are forbidden: {examples}")
    ordered = bars[["date", "symbol"]].sort_values(
        ["date", "symbol"], kind="mergesort"
    ).index
    if not bars.index.equals(ordered):
        raise DataContractError("bars must be sorted by date then symbol")

    expected_metadata = {
        "volume_unit": "shares",
        "amount_unit": "CNY",
    }
    for key, expected in expected_metadata.items():
        if bars.attrs.get(key) != expected:
            raise DataContractError(
                f"bars.attrs[{key!r}] must be {expected!r}; call normalise_bars first"
            )
    if bars.attrs.get("price_adjustment") not in {"none", "forward", "backward"}:
        raise DataContractError("bars.attrs['price_adjustment'] must be none/forward/backward")

    for column in BOOLEAN_BAR_COLUMNS:
        if column in bars and (
            not is_bool_dtype(bars[column].dtype) or bars[column].isna().any()
        ):
            raise DataContractError(f"{column} must be a non-null boolean series")
    if "market_cap" in bars:
        _validate_numeric(bars, "market_cap", positive=True, allow_missing=True)
    if "industry" in bars:
        valid = bars["industry"].isna() | bars["industry"].map(
            lambda value: isinstance(value, str) and bool(value.strip())
        )
        if not valid.all():
            raise DataContractError("industry must contain strings or missing values")
    if "list_date" in bars:
        list_dates = bars["list_date"]
        if not is_datetime64_any_dtype(list_dates.dtype) or isinstance(
            list_dates.dtype, pd.DatetimeTZDtype
        ):
            raise DataContractError("list_date must have timezone-naive datetime64 dtype")
        if list_dates.isna().any() or not list_dates.eq(list_dates.dt.normalize()).all():
            raise DataContractError("list_date must be non-null and normalized")
        if (list_dates > dates).any():
            raise DataContractError("list_date cannot be after the observation date")
    if "vwap" in bars:
        _validate_numeric(bars, "vwap", positive=True, allow_missing=True)
        if bars.loc[~no_volume, "vwap"].isna().any():
            raise DataContractError("vwap is required on rows with positive volume")
        if bars.attrs.get("vwap_adjustment") != bars.attrs["price_adjustment"]:
            raise DataContractError("vwap_adjustment must match price_adjustment")
    return bars


def compute_vwap(bars: pd.DataFrame) -> pd.Series:
    """Compute unadjusted VWAP in CNY per share as ``amount / volume``.

    Zero-volume rows produce NaN without division warnings. Deriving raw VWAP for
    forward/backward-adjusted OHLC data is rejected because the price bases differ.
    """

    validate_bars(bars)
    if bars.attrs["price_adjustment"] != "none":
        raise DataContractError("amount/volume VWAP is only valid for unadjusted prices")
    volume = bars["volume"].to_numpy(dtype=float)
    amount = bars["amount"].to_numpy(dtype=float)
    result = np.full(len(bars), np.nan, dtype=float)
    np.divide(amount, volume, out=result, where=volume > 0)
    return pd.Series(result, index=bars.index, name="vwap")


def to_wide(bars: pd.DataFrame, value: str) -> pd.DataFrame:
    """Pivot one validated long-form column to a date-by-symbol wide matrix."""

    validate_bars(bars)
    if not isinstance(value, str) or value not in bars.columns:
        raise DataContractError(f"unknown wide value column: {value!r}")
    wide = bars.pivot(index="date", columns="symbol", values=value)
    return wide.sort_index(axis=0).sort_index(axis=1)


def from_wide(
    wide: pd.DataFrame | Mapping[str, pd.DataFrame],
    *,
    name: str = "value",
    attrs: Mapping[str, Any] | None = None,
) -> pd.DataFrame:
    """Convert one matrix or named matrices to deterministic long form.

    Matrix indices and columns are interpreted as dates and symbols. For a single
    matrix, ``name`` determines the output value column; mappings use their keys.
    Every matrix cell is retained, including NaN. Metadata can be supplied for a
    subsequent :func:`validate_bars` call; this helper itself does not infer units.
    """

    if not isinstance(name, str) or not name.strip():
        raise DataContractError("name must be a non-empty string")
    matrices = {name: wide} if isinstance(wide, pd.DataFrame) else dict(wide)
    if not matrices:
        raise DataContractError("at least one wide matrix is required")
    first = next(iter(matrices.values()))
    if not isinstance(first, pd.DataFrame):
        raise DataContractError("all wide values must be pandas DataFrames")
    index = pd.DatetimeIndex(pd.to_datetime(first.index)).normalize()
    columns = pd.Index(first.columns, dtype=object)
    if index.has_duplicates or columns.has_duplicates:
        raise DataContractError("wide dates and symbols must be unique")
    dates = index.sort_values()
    symbols = pd.Index(sorted(columns), dtype=object)
    result = pd.DataFrame(
        {
            "date": np.repeat(dates.to_numpy(), len(symbols)),
            "symbol": np.tile(symbols.to_numpy(), len(dates)),
        }
    )
    for name, matrix in matrices.items():
        if not isinstance(matrix, pd.DataFrame):
            raise DataContractError("all wide values must be pandas DataFrames")
        matrix_index = pd.DatetimeIndex(pd.to_datetime(matrix.index)).normalize()
        if not matrix_index.equals(index) or not matrix.columns.equals(first.columns):
            raise DataContractError("all wide matrices must have identical axes")
        aligned = matrix.reindex(index=dates, columns=symbols)
        result[name] = aligned.to_numpy().reshape(-1, order="C")
    result.attrs = dict(attrs or {})
    return result

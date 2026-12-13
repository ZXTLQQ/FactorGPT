from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from factorgpt.data.schema import (
    DataContractError,
    compute_vwap,
    from_wide,
    normalise_bars,
    to_wide,
    validate_bars,
)


def _bars() -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-02", "2024-01-03"]),
            "symbol": ["000001.SZ", "000001.SZ"],
            "open": [10.0, 10.5],
            "high": [11.0, 11.5],
            "low": [9.5, 10.0],
            "close": [10.5, 11.0],
            "volume": [1_000.0, 2_000.0],
            "amount": [10_300.0, 21_800.0],
        }
    )
    frame.attrs.update(volume_unit="shares", amount_unit="CNY", price_adjustment="none")
    return frame


def test_normalise_explicit_units_and_vwap() -> None:
    raw = _bars()
    raw["volume"] = [10.0, 20.0]
    raw["amount"] = [10.3, 21.8]

    result = normalise_bars(
        raw,
        volume_unit="lots",
        amount_unit="thousand_yuan",
        price_adjustment="raw",
    )

    assert result["volume"].tolist() == [1_000.0, 2_000.0]
    assert result["amount"].tolist() == [10_300.0, 21_800.0]
    assert result.attrs["volume_unit"] == "shares"
    assert result.attrs["amount_unit"] == "CNY"
    assert result.attrs["price_adjustment"] == "none"
    np.testing.assert_allclose(compute_vwap(result), [10.3, 10.9])


def test_units_are_declared_not_guessed() -> None:
    raw = _bars()
    raw.attrs.clear()
    with pytest.raises(DataContractError, match="volume_unit"):
        normalise_bars(raw)


def test_duplicate_keys_are_rejected_not_deduplicated() -> None:
    raw = _bars()
    duplicate = pd.concat([raw, raw.iloc[[0]]], ignore_index=True)
    duplicate.attrs = dict(raw.attrs)

    with pytest.raises(DataContractError, match="duplicate"):
        normalise_bars(duplicate)
    assert len(raw) == 2


def test_validate_rejects_non_normalized_dates_unsorted_rows_and_bad_ohlc() -> None:
    raw = _bars()
    raw.loc[0, "date"] = pd.Timestamp("2024-01-02 09:30:00")
    with pytest.raises(DataContractError, match="normalized"):
        validate_bars(raw)

    unsorted = _bars().iloc[::-1].reset_index(drop=True)
    with pytest.raises(DataContractError, match="sorted"):
        validate_bars(unsorted)

    invalid = _bars()
    invalid.loc[0, "high"] = 9.0
    with pytest.raises(DataContractError, match="OHLC"):
        validate_bars(invalid)


def test_non_finite_prices_and_amount_units_are_strict() -> None:
    raw = _bars()
    raw.loc[0, "close"] = np.inf
    with pytest.raises(DataContractError, match="infinite"):
        validate_bars(raw)

    wrong_metadata = _bars()
    wrong_metadata.attrs["amount_unit"] = "thousand_yuan"
    with pytest.raises(DataContractError, match="amount_unit"):
        validate_bars(wrong_metadata)


def test_vwap_cannot_mix_raw_amount_with_adjusted_prices() -> None:
    raw = _bars()
    raw.attrs["price_adjustment"] = "forward"

    with pytest.raises(DataContractError, match="unadjusted"):
        compute_vwap(raw)


def test_wide_round_trip_preserves_all_cells() -> None:
    raw = _bars()
    wide = to_wide(raw, "close")
    rebuilt = from_wide(wide, attrs=raw.attrs)

    assert rebuilt.columns.tolist() == ["date", "symbol", "value"]
    assert rebuilt["value"].tolist() == raw["close"].tolist()
    assert from_wide(wide, name="close").columns.tolist() == ["date", "symbol", "close"]
    matrices = from_wide({"close": wide, "open": to_wide(raw, "open")})
    assert matrices.columns.tolist() == ["date", "symbol", "close", "open"]
    assert len(matrices) == 2

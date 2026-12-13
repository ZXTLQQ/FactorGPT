from __future__ import annotations

import pandas as pd
import pytest

from factorgpt.data.pit import (
    DataContractError,
    effective_announcements,
    fundamental_ttm,
    interval_membership,
    point_in_time,
)


def _announcement(
    report_date: str,
    ann_date: str,
    value: float,
    version: int = 0,
) -> dict[str, object]:
    return {
        "symbol": "000001.SZ",
        "report_date": pd.Timestamp(report_date),
        "ann_date": pd.Timestamp(ann_date),
        "value": value,
        "version": version,
    }


def test_report_is_never_visible_before_conservative_effective_date() -> None:
    dates = pd.bdate_range("2024-01-01", periods=10)
    announcements = pd.DataFrame(
        [
            _announcement("2023-12-31", dates[1].strftime("%Y-%m-%d"), 1.0),
            _announcement("2024-01-01", dates[5].strftime("%Y-%m-%d"), 2.0),
        ]
    )

    projected = point_in_time(announcements, dates, lag=1)

    assert dates[1] not in set(projected["date"])
    first = projected.loc[projected["date"] == dates[2]].iloc[0]
    assert first["value"] == 1.0
    assert projected.loc[projected["date"] < dates[6], "value"].eq(1.0).all()
    assert projected.loc[projected["date"] == dates[6], "value"].item() == 2.0


def test_restatement_order_is_deterministic_under_input_permutation() -> None:
    dates = pd.bdate_range("2024-01-01", periods=6)
    rows = [
        _announcement("2023-12-31", dates[1].strftime("%Y-%m-%d"), 10.0, 0),
        _announcement("2023-12-31", dates[1].strftime("%Y-%m-%d"), 12.0, 2),
        _announcement("2023-12-31", dates[1].strftime("%Y-%m-%d"), 11.0, 1),
    ]
    forward = point_in_time(pd.DataFrame(rows), dates, lag=1)
    reversed_result = point_in_time(pd.DataFrame(rows[::-1]), dates, lag=1)

    pd.testing.assert_frame_equal(forward, reversed_result)
    assert forward.loc[forward["date"] == dates[2], "value"].item() == 12.0
    assert forward.loc[forward["date"] == dates[2], "version"].item() == 2


def test_invalid_report_timing_and_duplicates_are_rejected() -> None:
    dates = pd.bdate_range("2024-01-01", periods=4)
    invalid = pd.DataFrame([_announcement("2024-01-03", "2024-01-02", 1.0)])
    with pytest.raises(DataContractError, match="earlier"):
        point_in_time(invalid, dates)

    duplicate = pd.DataFrame(
        [
            _announcement("2023-12-31", "2024-01-02", 1.0),
            _announcement("2023-12-31", "2024-01-02", 2.0),
        ]
    )
    with pytest.raises(DataContractError, match="duplicate"):
        point_in_time(duplicate, dates)


def test_membership_uses_historical_intervals_not_current_static_list() -> None:
    dates = pd.bdate_range("2024-01-01", periods=7)
    intervals = pd.DataFrame(
        {
            "symbol": ["future.SZ", "leaving.SZ"],
            "start_date": [dates[3], dates[0]],
            "end_date": [pd.NaT, dates[4]],
        }
    )

    projected = interval_membership(intervals, dates)

    assert not (projected.loc[projected["symbol"] == "future.SZ", "date"] < dates[3]).any()
    assert projected.loc[projected["symbol"] == "leaving.SZ", "date"].max() == dates[4]
    with pytest.raises(DataContractError, match="DataFrame"):
        interval_membership(["future.SZ"], dates)  # type: ignore[arg-type]


def test_ttm_requires_four_consecutive_fiscal_quarters() -> None:
    report_dates = pd.to_datetime(["2022-12-31", "2023-03-31", "2023-06-30", "2023-09-30"])
    announcements = pd.DataFrame(
        [
            _announcement(
                report_date.strftime("%Y-%m-%d"),
                (report_date + pd.DateOffset(days=20)).strftime("%Y-%m-%d"),
                float(index + 1),
            )
            for index, report_date in enumerate(report_dates)
        ]
    )
    dates = pd.bdate_range("2022-12-01", "2023-12-29")
    fourth_effective = effective_announcements(announcements.iloc[[3]], dates, lag=1)[
        "effective_date"
    ].iloc[0]

    projected = fundamental_ttm(announcements, dates, lag=1)

    assert projected["date"].min() == fourth_effective
    assert projected.loc[projected["date"] == fourth_effective, "value"].item() == 10.0
    assert not projected["date"].lt(fourth_effective).any()

    missing_quarter = announcements.drop(index=1).reset_index(drop=True)
    assert fundamental_ttm(missing_quarter, dates, lag=1).empty


def test_later_restatement_does_not_rewrite_historical_ttm() -> None:
    report_dates = pd.to_datetime(["2022-12-31", "2023-03-31", "2023-06-30", "2023-09-30"])
    rows = [
        _announcement(
            report_date.strftime("%Y-%m-%d"),
            (report_date + pd.DateOffset(days=20)).strftime("%Y-%m-%d"),
            float(index + 1),
        )
        for index, report_date in enumerate(report_dates)
    ]
    rows.append(_announcement("2023-03-31", "2023-12-15", 10.0, version=1))
    dates = pd.bdate_range("2022-12-01", "2023-12-29")

    projected = fundamental_ttm(pd.DataFrame(rows), dates, lag=1)

    assert projected.loc[projected["date"] < pd.Timestamp("2023-12-15"), "value"].eq(10.0).all()
    assert projected.loc[projected["date"] >= pd.Timestamp("2023-12-18"), "value"].eq(18.0).all()

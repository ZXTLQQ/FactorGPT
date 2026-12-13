"""Point-in-time announcement projection and historical-universe utilities."""

from __future__ import annotations

from collections.abc import Iterable
from numbers import Integral
from typing import Any

import numpy as np
import pandas as pd

from .schema import DataContractError

ANNOUNCEMENT_COLUMNS = ("symbol", "report_date", "ann_date", "value")


def _calendar(trading_dates: Iterable[Any]) -> pd.DatetimeIndex:
    dates = pd.DatetimeIndex(pd.to_datetime(list(trading_dates))).normalize()
    if dates.isna().any():
        raise DataContractError("trading_dates cannot contain NaT")
    if dates.has_duplicates:
        raise DataContractError("trading_dates must be unique")
    if not dates.is_monotonic_increasing:
        raise DataContractError("trading_dates must be sorted in increasing order")
    return dates


def _version_key(value: Any) -> tuple[int, Any]:
    if isinstance(value, (bool, np.bool_)):
        raise DataContractError("announcement version cannot be boolean")
    if isinstance(value, Integral):
        if int(value) < 0:
            raise DataContractError("announcement version must be non-negative")
        return (0, int(value))
    if isinstance(value, str) and value.strip():
        return (1, value)
    raise DataContractError("announcement version must be a non-negative integer or string")


def validate_announcements(announcements: pd.DataFrame) -> pd.DataFrame:
    """Return a normalized, deterministically ordered copy of announcements.

    Required columns are ``symbol/report_date/ann_date/value``. Announcement dates
    before their report period are invalid. An optional ``version`` column accepts
    non-negative integers or strings and defaults to zero. Exact duplicate report
    announcements are rejected instead of being resolved by original row order.
    """

    if not isinstance(announcements, pd.DataFrame):
        raise DataContractError("announcements must be a pandas DataFrame")
    missing = sorted(set(ANNOUNCEMENT_COLUMNS).difference(announcements.columns))
    if missing:
        raise DataContractError(f"missing announcement columns: {missing}")
    result = announcements.copy(deep=True)
    if result["symbol"].isna().any() or not result["symbol"].map(
        lambda value: isinstance(value, str) and bool(value.strip())
    ).all():
        raise DataContractError("announcement symbol must contain non-empty strings")
    for column in ("report_date", "ann_date"):
        try:
            result[column] = pd.to_datetime(result[column], errors="raise").dt.normalize()
        except (TypeError, ValueError) as exc:
            raise DataContractError(f"{column} must contain valid dates") from exc
        if result[column].isna().any():
            raise DataContractError(f"{column} cannot contain NaT")
    if (result["ann_date"] < result["report_date"]).any():
        raise DataContractError("ann_date cannot be earlier than report_date")
    try:
        result["value"] = pd.to_numeric(result["value"], errors="raise")
    except (TypeError, ValueError) as exc:
        raise DataContractError("announcement value must be numeric") from exc
    values = result["value"].to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(values).all():
        raise DataContractError("announcement value must be finite and non-null")
    if "version" not in result:
        result["version"] = 0
    keys = result["version"].map(_version_key)
    result["_version_rank"] = keys.map(lambda key: key[0])
    result["_version_value"] = keys.map(lambda key: key[1])

    business_key = ["symbol", "report_date", "ann_date", "_version_rank", "_version_value"]
    if result.duplicated(business_key, keep=False).any():
        raise DataContractError(
            "duplicate symbol/report_date/ann_date/version announcements are forbidden"
        )
    sort_columns = [
        "symbol",
        "ann_date",
        "_version_rank",
        "_version_value",
        "report_date",
    ]
    return result.sort_values(sort_columns, kind="mergesort").reset_index(drop=True)


def effective_announcements(
    announcements: pd.DataFrame,
    trading_dates: Iterable[Any],
    *,
    lag: int = 1,
) -> pd.DataFrame:
    """Attach each announcement's first eligible trading date.

    ``lag=0`` uses the first trading date on or after ``ann_date``; the default
    ``lag=1`` conservatively waits one further trading day. Announcements after the
    supplied calendar are retained with a NaT ``effective_date``.
    """

    if isinstance(lag, (bool, np.bool_)) or not isinstance(lag, Integral) or lag < 0:
        raise DataContractError("lag must be a non-negative integer number of trading days")
    dates = _calendar(trading_dates)
    result = validate_announcements(announcements)
    positions = dates.searchsorted(result["ann_date"].to_numpy(), side="left") + int(lag)
    effective = pd.Series(pd.NaT, index=result.index, dtype="datetime64[ns]")
    valid = positions < len(dates)
    if valid.any():
        effective.loc[valid] = dates[positions[valid]].to_numpy()
    result["effective_date"] = effective
    return result


def _latest_events(events: pd.DataFrame) -> pd.DataFrame:
    ordered = events.sort_values(
        [
            "symbol",
            "effective_date",
            "ann_date",
            "_version_rank",
            "_version_value",
            "report_date",
        ],
        kind="mergesort",
    )
    return ordered.drop_duplicates(["symbol", "effective_date"], keep="last")


def point_in_time(
    announcements: pd.DataFrame,
    trading_dates: Iterable[Any],
    *,
    lag: int = 1,
) -> pd.DataFrame:
    """Project announcement values onto every trading date without look-ahead.

    The result has ``date/symbol/value/report_date/ann_date/version/effective_date``
    columns. Values begin only on their effective trading date and are carried
    forward until superseded. If several restatements become effective together,
    ordering by announcement date, version and report date determines the value.
    """

    dates = _calendar(trading_dates)
    events = effective_announcements(announcements, dates, lag=lag)
    output_columns = [
        "date",
        "symbol",
        "value",
        "report_date",
        "ann_date",
        "version",
        "effective_date",
    ]
    if events.empty or len(dates) == 0:
        return pd.DataFrame(columns=output_columns)
    events = events.loc[events["effective_date"].notna()]
    if events.empty:
        return pd.DataFrame(columns=output_columns)

    frames: list[pd.DataFrame] = []
    for symbol, group in events.groupby("symbol", sort=True):
        latest = _latest_events(group).sort_values("effective_date", kind="mergesort")
        effective_dates = pd.DatetimeIndex(latest["effective_date"])
        source_positions = effective_dates.searchsorted(dates, side="right") - 1
        valid = source_positions >= 0
        if not valid.any():
            continue
        selected = latest.iloc[source_positions[valid]].reset_index(drop=True)
        frame = pd.DataFrame(
            {
                "date": dates[valid],
                "symbol": symbol,
                "value": selected["value"].to_numpy(),
                "report_date": selected["report_date"].to_numpy(),
                "ann_date": selected["ann_date"].to_numpy(),
                "version": selected["version"].to_numpy(),
                "effective_date": selected["effective_date"].to_numpy(),
            }
        )
        frames.append(frame)
    if not frames:
        return pd.DataFrame(columns=output_columns)
    return (
        pd.concat(frames, ignore_index=True)
        .sort_values(["date", "symbol"], kind="mergesort")
        .reset_index(drop=True)
    )


def interval_membership(
    intervals: pd.DataFrame,
    trading_dates: Iterable[Any],
) -> pd.DataFrame:
    """Expand historical ``symbol/start_date/end_date`` intervals onto trading dates.

    ``end_date`` is inclusive and may be NaT for an open-ended membership. A bare
    current symbol list is deliberately not accepted: only dated intervals define
    a point-in-time universe. Overlapping intervals represent the same membership
    and therefore produce one output key.
    """

    if not isinstance(intervals, pd.DataFrame):
        raise DataContractError("historical membership must be an interval DataFrame")
    required = {"symbol", "start_date", "end_date"}
    missing = sorted(required.difference(intervals.columns))
    if missing:
        raise DataContractError(f"missing membership columns: {missing}")
    dates = _calendar(trading_dates)
    frame = intervals.copy(deep=True)
    if frame["symbol"].isna().any() or not frame["symbol"].map(
        lambda value: isinstance(value, str) and bool(value.strip())
    ).all():
        raise DataContractError("membership symbols must be non-empty strings")
    for column in ("start_date", "end_date"):
        try:
            frame[column] = pd.to_datetime(frame[column], errors="raise").dt.normalize()
        except (TypeError, ValueError) as exc:
            raise DataContractError(f"{column} must contain valid dates") from exc
    if frame["start_date"].isna().any():
        raise DataContractError("start_date cannot be NaT")
    if (frame["end_date"].notna() & (frame["end_date"] < frame["start_date"])).any():
        raise DataContractError("membership end_date cannot precede start_date")
    if frame.duplicated(["symbol", "start_date", "end_date"], keep=False).any():
        raise DataContractError("duplicate membership intervals are forbidden")

    memberships: list[pd.DataFrame] = []
    for row in frame.itertuples(index=False):
        mask = dates >= row.start_date
        if pd.notna(row.end_date):
            mask &= dates <= row.end_date
        selected = dates[mask]
        if len(selected):
            memberships.append(pd.DataFrame({"date": selected, "symbol": row.symbol}))
    if not memberships:
        return pd.DataFrame(columns=["date", "symbol"])
    return (
        pd.concat(memberships, ignore_index=True)
        .drop_duplicates(["date", "symbol"])
        .sort_values(["date", "symbol"], kind="mergesort")
        .reset_index(drop=True)
    )


def fundamental_ttm(
    announcements: pd.DataFrame,
    trading_dates: Iterable[Any],
    *,
    lag: int = 1,
) -> pd.DataFrame:
    """Compute and project causal four-quarter TTM values from quarterly reports.

    ``value`` must be a standalone quarter's value, not a year-to-date amount.
    Four exact consecutive fiscal quarter ends are required; 250-trading-day
    windows are never substituted. At each effective announcement event only
    reports already effective are used, so later restatements cannot rewrite the
    past. The returned schema matches :func:`point_in_time`.
    """

    dates = _calendar(trading_dates)
    events = effective_announcements(announcements, dates, lag=lag)
    if events.empty:
        return point_in_time(events, dates, lag=lag)
    events = events.loc[events["effective_date"].notna()].copy()
    periods = events["report_date"].dt.to_period("Q")
    quarter_ends = periods.dt.end_time.dt.normalize()
    if not events["report_date"].eq(quarter_ends).all():
        raise DataContractError("report_date must be an exact fiscal quarter end")
    events["_report_period"] = periods

    ttm_events: list[dict[str, Any]] = []
    for symbol, group in events.groupby("symbol", sort=True):
        history: dict[pd.Period, float] = {}
        group = group.sort_values(
            [
                "effective_date",
                "ann_date",
                "_version_rank",
                "_version_value",
                "report_date",
            ],
            kind="mergesort",
        )
        for effective_date, simultaneous in group.groupby("effective_date", sort=True):
            for _, row in simultaneous.iterrows():
                history[row["_report_period"]] = float(row["value"])
            latest_period = max(history)
            required = [latest_period - offset for offset in range(3, -1, -1)]
            if any(period not in history for period in required):
                continue
            last = simultaneous.iloc[-1]
            ttm_events.append(
                {
                    "symbol": symbol,
                    "report_date": latest_period.end_time.normalize(),
                    "ann_date": last["ann_date"],
                    "value": float(sum(history[period] for period in required)),
                    "version": last["version"],
                    "_effective_date": effective_date,
                }
            )
    if not ttm_events:
        empty = pd.DataFrame(columns=[*ANNOUNCEMENT_COLUMNS, "version"])
        return point_in_time(empty, dates, lag=lag)
    ttm = pd.DataFrame(ttm_events)
    # The event was already calendar-projected. Projecting the last simultaneous
    # announcement again with the same lag yields the identical effective date.
    projected = point_in_time(ttm.drop(columns="_effective_date"), dates, lag=lag)
    return projected

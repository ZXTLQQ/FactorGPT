"""Reproducible small A-share-style data with explicitly causal weak signals."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import Any

import numpy as np
import pandas as pd

from .pit import point_in_time
from .schema import normalise_bars


@dataclass(frozen=True)
class SyntheticDataset:
    """Container for synthetic bars, reports, membership intervals and calendar."""

    bars: pd.DataFrame
    announcements: pd.DataFrame
    membership: pd.DataFrame
    trading_dates: pd.DatetimeIndex
    synthetic: bool = True

    def as_dict(self) -> dict[str, Any]:
        """Return the dataset as a dictionary suitable for pipeline wiring."""

        return {
            "bars": self.bars,
            "announcements": self.announcements,
            "membership": self.membership,
            "trading_dates": self.trading_dates,
            "synthetic": self.synthetic,
        }


def generate_synthetic_data(
    *,
    start: str | pd.Timestamp = "2020-01-02",
    n_days: int = 140,
    n_symbols: int = 12,
    seed: int = 7,
) -> SyntheticDataset:
    """Generate deterministic A-share-style bars with weak momentum/quality signals.

    Business days are used as a compact synthetic trading calendar. Each symbol has
    an industry, daily market capitalization, listing date, dated membership,
    suspensions and price-limit observations. Quarterly ROE reports have delayed
    announcement dates. A return at date *t* depends only on returns before *t*
    and ROE already effective under the conservative next-trading-day rule.
    """

    if isinstance(n_days, (bool, np.bool_)) or not isinstance(n_days, Integral) or n_days < 30:
        raise ValueError("n_days must be an integer >= 30")
    if (
        isinstance(n_symbols, (bool, np.bool_))
        or not isinstance(n_symbols, Integral)
        or n_symbols < 2
    ):
        raise ValueError("n_symbols must be an integer >= 2")
    start_date = pd.Timestamp(start).normalize()
    if pd.isna(start_date):
        raise ValueError("start must be a valid date")
    dates = pd.bdate_range(start_date, periods=int(n_days))
    symbols = [f"{index + 1:06d}.SZ" for index in range(int(n_symbols))]
    rng = np.random.default_rng(seed)
    industries = ("银行", "医药", "电子", "消费", "机械", "新能源")

    announcement_rows: list[dict[str, Any]] = []
    report_periods = pd.period_range(
        (start_date - pd.DateOffset(days=450)).to_period("Q"),
        dates[-1].to_period("Q"),
        freq="Q",
    )
    quality_base = np.clip(rng.normal(0.10, 0.025, len(symbols)), 0.02, 0.22)
    for symbol_index, symbol in enumerate(symbols):
        for report_index, period in enumerate(report_periods):
            report_date = period.end_time.normalize()
            seasonal = 0.004 * np.sin(2 * np.pi * report_index / 4)
            innovation = rng.normal(0, 0.003)
            roe = float(np.clip(quality_base[symbol_index] + seasonal + innovation, 0.005, 0.30))
            announcement_rows.append(
                {
                    "symbol": symbol,
                    "report_date": report_date,
                    "ann_date": report_date + pd.DateOffset(days=30),
                    "value": roe,
                    "version": 0,
                    "synthetic": True,
                }
            )
    announcements = pd.DataFrame(announcement_rows).sort_values(
        ["symbol", "report_date", "ann_date"], kind="mergesort"
    )
    announcements = announcements.reset_index(drop=True)

    membership_rows: list[dict[str, Any]] = []
    for index, symbol in enumerate(symbols):
        if index % 4 == 0:
            member_start = start_date - pd.DateOffset(days=30)
            member_end = pd.NaT
        elif index % 4 == 1:
            member_start = dates[min(5, len(dates) - 1)]
            member_end = pd.NaT
        elif index % 4 == 2:
            member_start = start_date - pd.DateOffset(days=60)
            member_end = dates[(len(dates) - 1) * 3 // 4]
        else:
            member_start = dates[min(10, len(dates) - 1)]
            member_end = dates[-1]
        membership_rows.append(
            {
                "symbol": symbol,
                "start_date": member_start,
                "end_date": member_end,
                "synthetic": True,
            }
        )
    membership = pd.DataFrame(membership_rows)

    quality = point_in_time(announcements, dates, lag=1)
    quality_lookup = {
        (row.date, row.symbol): float(row.value)
        for row in quality.itertuples(index=False)
    }
    rows: list[dict[str, Any]] = []
    shares_outstanding = rng.uniform(2e8, 2e9, len(symbols))
    base_turnover = rng.uniform(2e6, 2e7, len(symbols))

    for symbol_index, symbol in enumerate(symbols):
        closes = [float(rng.uniform(8, 35))]
        for date_index, date in enumerate(dates):
            previous_close = closes[-1]
            known_quality = quality_lookup.get((date, symbol), np.nan)
            quality_signal = 0.0 if np.isnan(known_quality) else known_quality - 0.10
            if date_index >= 21:
                momentum_signal = closes[date_index - 1] / closes[date_index - 21] - 1
            else:
                momentum_signal = 0.0
            suspended = rng.random() < 0.025
            daily_return = (
                0.00015
                + 0.08 * np.clip(momentum_signal, -0.25, 0.25)
                + 0.03 * quality_signal
                + rng.normal(0, 0.012)
            )
            limit_up = False
            limit_down = False
            # Deterministic limit events ensure the synthetic schema exercises both flags.
            if date_index == 15 + symbol_index % 3:
                daily_return = 0.10 if symbol_index % 2 == 0 else -0.10
                suspended = False
            daily_return = float(np.clip(daily_return, -0.10, 0.10))
            limit_up = daily_return >= 0.099999
            limit_down = daily_return <= -0.099999

            if suspended:
                open_price = high_price = low_price = close_price = previous_close
                volume = 0
                amount = 0.0
                vwap = np.nan
            else:
                close_price = previous_close * (1.0 + daily_return)
                open_price = previous_close * (1.0 + rng.normal(0, 0.003))
                high_price = max(open_price, close_price) * (1.0 + rng.uniform(0, 0.004))
                low_price = min(open_price, close_price) * (1.0 - rng.uniform(0, 0.004))
                volume = int(100 * max(1, round(base_turnover[symbol_index] * np.exp(rng.normal(0, 0.25)) / 100)))
                vwap = (open_price + high_price + low_price + close_price) / 4.0
                amount = float(volume * vwap)
            closes.append(float(close_price))
            rows.append(
                {
                    "date": date,
                    "symbol": symbol,
                    "open": open_price,
                    "high": high_price,
                    "low": low_price,
                    "close": close_price,
                    "volume": volume,
                    "amount": amount,
                    "vwap": vwap,
                    "tradable": not suspended,
                    "limit_up": limit_up,
                    "limit_down": limit_down,
                    "is_st": symbol_index == len(symbols) - 1,
                    "industry": industries[symbol_index % len(industries)],
                    "market_cap": float(close_price * shares_outstanding[symbol_index]),
                    "list_date": start_date - pd.DateOffset(days=365 + symbol_index),
                    "synthetic": True,
                }
            )

    bars = pd.DataFrame(rows)
    bars.attrs.update(
        {
            "volume_unit": "shares",
            "amount_unit": "CNY",
            "price_adjustment": "none",
            "vwap_adjustment": "none",
            "synthetic": True,
        }
    )
    bars = normalise_bars(bars)
    bars.attrs["synthetic"] = True
    return SyntheticDataset(
        bars=bars,
        announcements=announcements,
        membership=membership,
        trading_dates=dates,
        synthetic=True,
    )


def make_synthetic_data(
    *,
    start: str | pd.Timestamp = "2020-01-02",
    n_days: int = 140,
    n_symbols: int = 12,
    seed: int = 7,
) -> SyntheticDataset:
    """Alias of :func:`generate_synthetic_data` with the same causal guarantees."""

    return generate_synthetic_data(start=start, n_days=n_days, n_symbols=n_symbols, seed=seed)

"""Explicit, two-sided A-share transaction cost calculations."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Real

import numpy as np


def _nonnegative(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    result = float(value)
    if not np.isfinite(result) or result < 0.0:
        raise ValueError(f"{name} must be finite and non-negative")
    return result


def _notional(value: float) -> float:
    result = _nonnegative(value, "notional")
    return result


@dataclass(frozen=True)
class CostBreakdown:
    """Itemized costs for an executed trade, in currency units."""

    commission: float
    stamp_tax: float
    transfer_fee: float
    slippage: float = 0.0

    @property
    def fees(self) -> float:
        """Cash fees excluding slippage already embedded in execution price."""
        return self.commission + self.stamp_tax + self.transfer_fee

    @property
    def total(self) -> float:
        """Total economic cost including absolute slippage."""
        return self.fees + self.slippage


@dataclass(frozen=True)
class CostModel:
    """A-share costs in basis points, with a minimum commission per order.

    Commission and transfer fees apply to both buys and sells.  Stamp tax is
    charged only on sells.  Slippage is adverse on both sides: buys execute
    above and sells below the reference close.
    """

    commission_bps: float = 2.5
    min_commission: float = 5.0
    stamp_tax_bps: float = 5.0
    transfer_fee_bps: float = 0.1
    slippage_bps: float = 0.0

    def __post_init__(self) -> None:
        for field_name in (
            "commission_bps",
            "min_commission",
            "stamp_tax_bps",
            "transfer_fee_bps",
            "slippage_bps",
        ):
            object.__setattr__(
                self, field_name, _nonnegative(getattr(self, field_name), field_name)
            )

    @staticmethod
    def _side(side: str) -> str:
        if not isinstance(side, str) or side.lower() not in {"buy", "sell"}:
            raise ValueError("side must be 'buy' or 'sell'")
        return side.lower()

    def execution_price(self, reference_price: float, side: str) -> float:
        """Apply adverse slippage to a reference price."""
        side = self._side(side)
        price = _nonnegative(reference_price, "reference_price")
        if price == 0.0:
            raise ValueError("reference_price must be positive")
        direction = 1.0 if side == "buy" else -1.0
        return price * (1.0 + direction * self.slippage_bps / 10_000.0)

    def breakdown(self, notional: float, side: str) -> CostBreakdown:
        """Itemize cash fees for an executed notional amount.

        Slippage is reported separately by the engine because it is the
        difference between reference-price and execution-price notionals.
        """
        side = self._side(side)
        amount = _notional(notional)
        if amount == 0.0:
            return CostBreakdown(0.0, 0.0, 0.0, 0.0)
        commission = max(self.min_commission, amount * self.commission_bps / 10_000.0)
        stamp_tax = amount * self.stamp_tax_bps / 10_000.0 if side == "sell" else 0.0
        transfer_fee = amount * self.transfer_fee_bps / 10_000.0
        return CostBreakdown(commission, stamp_tax, transfer_fee, 0.0)

    def fees(self, notional: float, side: str) -> float:
        """Return total cash fees, excluding price slippage."""
        return self.breakdown(notional, side).fees

    def calculate_cost(self, notional: float, side: str) -> float:
        """Alias for :meth:`fees`, useful in standalone cost calculations."""
        return self.fees(notional, side)

    def buy_cost(self, notional: float) -> float:
        """Return buy-side cash fees."""
        return self.fees(notional, "buy")

    def sell_cost(self, notional: float) -> float:
        """Return sell-side cash fees, including stamp tax."""
        return self.fees(notional, "sell")


__all__ = ["CostBreakdown", "CostModel"]

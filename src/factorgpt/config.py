"""Strict YAML configuration for reproducible experiments."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, TypeVar

import yaml


@dataclass(frozen=True)
class DataConfig:
    source: str = "synthetic"
    bars_path: str | None = None
    announcements_path: str | None = None
    membership_path: str | None = None
    volume_unit: str | None = None
    amount_unit: str | None = None
    price_adjustment: str | None = None
    vwap_adjustment: str | None = None
    start: str = "2020-01-02"
    n_days: int = 220
    n_symbols: int = 24
    seed: int = 7

    def __post_init__(self) -> None:
        if self.source not in {"synthetic", "files"}:
            raise ValueError("data.source must be 'synthetic' or 'files'")
        if self.source == "files":
            if not all([self.bars_path, self.announcements_path, self.membership_path]):
                raise ValueError("file data requires bars/announcements/membership paths")
            if not all(
                [self.volume_unit, self.amount_unit, self.price_adjustment, self.vwap_adjustment]
            ):
                raise ValueError("file data requires explicit units and adjustment declarations")
        else:
            for name, default in (
                ("volume_unit", "shares"),
                ("amount_unit", "CNY"),
                ("price_adjustment", "none"),
                ("vwap_adjustment", "none"),
            ):
                if getattr(self, name) is None:
                    object.__setattr__(self, name, default)
        if self.n_days < 30 or self.n_symbols < 2:
            raise ValueError("synthetic data requires n_days>=30 and n_symbols>=2")


@dataclass(frozen=True)
class SplitConfig:
    train_size: int = 80
    validation_size: int = 15
    test_size: int = 20
    n_splits: int = 2
    step: int | None = None
    expanding: bool = True
    execution_lag: int = 1
    horizon: int = 1
    embargo: int = 1
    confirmation_size: int = 35

    def __post_init__(self) -> None:
        for name in ("train_size", "test_size", "n_splits", "horizon"):
            if getattr(self, name) < 1:
                raise ValueError(f"split.{name} must be positive")
        if self.execution_lag < 1 or self.embargo < 0 or self.confirmation_size < 1:
            raise ValueError("execution_lag/confirmation>=1 and embargo>=0 are required")


@dataclass(frozen=True)
class ModelConfig:
    kind: str = "ridge"
    seed: int = 42
    options: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.kind not in {"ridge", "hist_gradient_boosting", "gru"}:
            raise ValueError("model.kind must be ridge, hist_gradient_boosting or gru")


@dataclass(frozen=True)
class CostConfig:
    commission_bps: float = 3.0
    min_commission: float = 5.0
    stamp_tax_bps: float = 5.0
    transfer_fee_bps: float = 0.1
    slippage_bps: float = 5.0

    def __post_init__(self) -> None:
        import math

        for name in (
            "commission_bps",
            "min_commission",
            "stamp_tax_bps",
            "transfer_fee_bps",
            "slippage_bps",
        ):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(f"costs.{name} must be finite and non-negative")


@dataclass(frozen=True)
class PortfolioConfig:
    top_k: int = 5
    max_weight: float = 0.30
    industry_cap: float = 0.45
    min_amount: float = 1_000_000.0
    max_participation: float = 0.05
    initial_cash: float = 1_000_000.0

    def __post_init__(self) -> None:
        import math

        if isinstance(self.top_k, bool) or not isinstance(self.top_k, int) or self.top_k < 1:
            raise ValueError("portfolio.top_k must be a positive integer")
        for name in ("max_weight", "industry_cap", "max_participation"):
            value = getattr(self, name)
            if not math.isfinite(value) or not 0 < value <= 1:
                raise ValueError(f"portfolio.{name} must be in (0, 1]")
        if not math.isfinite(self.min_amount) or self.min_amount < 0:
            raise ValueError("portfolio.min_amount must be finite and non-negative")
        if not math.isfinite(self.initial_cash) or self.initial_cash <= 0:
            raise ValueError("portfolio.initial_cash must be finite and positive")


@dataclass(frozen=True)
class ExperimentConfig:
    experiment_id: str = "baseline"
    output_dir: str = "runs"
    seed: int = 42
    n_trials: int = 1
    factors: tuple[str, ...] = (
        "momentum_20_5",
        "reversal_5",
        "volatility_20",
        "amihud_20",
        "quality_roe",
    )
    data: DataConfig = field(default_factory=DataConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    costs: CostConfig = field(default_factory=CostConfig)
    portfolio: PortfolioConfig = field(default_factory=PortfolioConfig)

    def __post_init__(self) -> None:
        if not isinstance(self.experiment_id, str) or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", self.experiment_id
        ):
            raise ValueError("experiment_id must be 1-64 safe filename characters")
        if not self.factors:
            raise ValueError("at least one factor is required")
        if (
            isinstance(self.n_trials, bool)
            or not isinstance(self.n_trials, int)
            or self.n_trials < 1
        ):
            raise ValueError("n_trials must be a positive integer including failed searches")
        if len(set(self.factors)) != len(self.factors):
            raise ValueError("factors must be unique")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


T = TypeVar("T")


def _strict_dataclass(cls: type[T], values: Mapping[str, Any] | None) -> T:
    values = {} if values is None else dict(values)
    expected = {item.name for item in fields(cls)}
    unknown = set(values).difference(expected)
    if unknown:
        raise ValueError(f"unknown {cls.__name__} fields: {sorted(unknown)}")
    return cls(**values)


def config_from_dict(values: Mapping[str, Any]) -> ExperimentConfig:
    """Build a fully validated config and reject misspelled/unknown keys."""

    if not isinstance(values, Mapping):
        raise ValueError("configuration root must be a mapping")
    expected = {item.name for item in fields(ExperimentConfig)}
    unknown = set(values).difference(expected)
    if unknown:
        raise ValueError(f"unknown configuration fields: {sorted(unknown)}")
    payload = dict(values)
    for key, cls in (
        ("data", DataConfig),
        ("split", SplitConfig),
        ("model", ModelConfig),
        ("costs", CostConfig),
        ("portfolio", PortfolioConfig),
    ):
        if key in payload:
            payload[key] = _strict_dataclass(cls, payload[key])
    if "factors" in payload:
        payload["factors"] = tuple(payload["factors"])
    return ExperimentConfig(**payload)


def load_config(path: str | Path | None = None) -> ExperimentConfig:
    """Load UTF-8 YAML, or return the deterministic synthetic default."""

    if path is None:
        return ExperimentConfig()
    source = Path(path)
    raw = yaml.safe_load(source.read_text(encoding="utf-8"))
    return config_from_dict(raw or {})


__all__ = [
    "CostConfig",
    "DataConfig",
    "ExperimentConfig",
    "ModelConfig",
    "PortfolioConfig",
    "SplitConfig",
    "config_from_dict",
    "load_config",
]

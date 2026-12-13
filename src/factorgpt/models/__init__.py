"""FactorGPT 可训练模型公共 API；PyTorch 模型采用惰性导入。"""

from __future__ import annotations

from typing import Any

from .base import ModelMetadata, NotFittedError, TrainableModel
from .baselines import HistGradientBoostingBaseline, RidgeBaseline
from .drift import (
    DDG_DA_STATUS,
    RollingRetrainWindow,
    rolling_retrain_plan,
    time_decay_weights,
)

__all__ = [
    "DDG_DA_STATUS",
    "CausalWindowDataset",
    "GRUConfig",
    "GRURegressor",
    "HistGradientBoostingBaseline",
    "ModelMetadata",
    "NotFittedError",
    "RidgeBaseline",
    "RollingRetrainWindow",
    "SequenceNormalizer",
    "TrainableModel",
    "rolling_retrain_plan",
    "time_decay_weights",
]


def __getattr__(name: str) -> Any:
    """仅在显式访问序列模型时导入可选 PyTorch 依赖。"""

    if name in {"CausalWindowDataset", "GRUConfig", "GRURegressor", "SequenceNormalizer"}:
        from . import sequence

        return getattr(sequence, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

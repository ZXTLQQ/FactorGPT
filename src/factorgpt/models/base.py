"""可训练模型的公共契约与可序列化元数据。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, fields
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Self


def utc_now_iso() -> str:
    """返回带时区的 UTC ISO-8601 时间。"""

    return datetime.now(UTC).isoformat()


class NotFittedError(RuntimeError):
    """在模型完成训练前请求推理时抛出。"""


@dataclass
class ModelMetadata:
    """所有可训练模型必须维护的训练元数据。"""

    n_samples: int = 0
    feature_names: tuple[str, ...] = ()
    seed: int = 0
    training_started_at: str | None = None
    training_finished_at: str | None = None
    model_version: str = "1.0"
    is_trained: bool = False

    def __post_init__(self) -> None:
        """校验元数据不会让未训练状态被误认为已训练。"""

        if isinstance(self.n_samples, bool) or self.n_samples < 0:
            raise ValueError("n_samples 必须是非负整数")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError("seed 必须是整数")
        if not self.model_version:
            raise ValueError("model_version 不能为空")
        self.feature_names = tuple(str(name) for name in self.feature_names)
        if self.is_trained:
            if self.n_samples <= 0 or not self.feature_names:
                raise ValueError("已训练模型必须有训练样本和特征名")
            if not self.training_started_at or not self.training_finished_at:
                raise ValueError("已训练模型必须记录训练起止时间")

    def to_dict(self) -> dict[str, Any]:
        """转换为仅含 JSON 标量的字典。"""

        result = asdict(self)
        result["feature_names"] = list(self.feature_names)
        return result

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> Self:
        """从字典严格恢复元数据，拒绝未知字段。"""

        if not isinstance(value, dict):
            raise TypeError("metadata 必须是 JSON 对象")
        expected = {field.name for field in fields(cls)}
        if set(value) != expected:
            raise ValueError(f"metadata 字段必须严格为 {sorted(expected)}")
        payload = dict(value)
        payload["feature_names"] = tuple(payload["feature_names"])
        return cls(**payload)


class TrainableModel(ABC):
    """可训练回归模型的抽象接口。

    实现类必须在训练成功后原子地更新元数据。``predict`` 不允许在未训练时
    返回随机初始化网络的输出。
    """

    def __init__(self, *, seed: int, model_version: str = "1.0") -> None:
        self._metadata = ModelMetadata(seed=seed, model_version=model_version)

    @property
    def metadata(self) -> ModelMetadata:
        """返回当前训练元数据。"""

        return self._metadata

    def require_trained(self) -> None:
        """若模型尚未成功训练则抛出 ``NotFittedError``。"""

        if not self._metadata.is_trained:
            raise NotFittedError("模型尚未完成 fit，不能 predict 或 save")

    @abstractmethod
    def fit(self, X: Any, y: Any, **kwargs: Any) -> Self:
        """使用调用方提供的数据训练模型并返回自身。"""

    @abstractmethod
    def predict(self, X: Any, **kwargs: Any) -> Any:
        """对已训练模型执行推理。"""

    @abstractmethod
    def save(self, path: str | Path) -> None:
        """将训练后的模型持久化到指定路径。"""

    @classmethod
    @abstractmethod
    def load(cls, path: str | Path, **kwargs: Any) -> Self:
        """从持久化产物恢复模型。"""

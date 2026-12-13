"""使用 PyTorch 的因果窗口 Dataset 与 GRU 回归器。

本模块是唯一强制依赖 PyTorch 的模型模块。未安装可选依赖时，导入会给出
明确错误；导入 ``factorgpt.models`` 或 ``baselines`` 不会进入本模块。
"""

from __future__ import annotations

import copy
import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Self

import numpy as np
import pandas as pd

try:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Dataset
except ImportError as exc:  # pragma: no cover - 由无 torch 环境验证
    raise ImportError(
        "factorgpt.models.sequence 需要可选依赖 PyTorch；"
        "请安装项目的 sequence/torch optional extra 或安装 torch。"
    ) from exc

from .base import ModelMetadata, TrainableModel, utc_now_iso


def _timestamp(value: Any, name: str) -> pd.Timestamp:
    """解析日期边界并统一为去时区的 UTC 时间戳。"""

    try:
        result = pd.Timestamp(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} 不是合法日期") from exc
    if pd.isna(result):
        raise ValueError(f"{name} 不能是 NaT")
    if result.tzinfo is not None:
        result = result.tz_convert("UTC").tz_localize(None)
    return result


def _datetime_index(values: Any) -> pd.DatetimeIndex:
    """解析数据日期，避免天真时间与带时区时间直接比较。"""

    try:
        result = pd.DatetimeIndex(pd.to_datetime(values, errors="raise"))
    except (TypeError, ValueError) as exc:
        raise ValueError("日期列包含无法解析的值") from exc
    if result.hasnans:
        raise ValueError("日期列不能包含 NaT")
    if result.tz is not None:
        result = result.tz_convert("UTC").tz_localize(None)
    return result


@dataclass(frozen=True)
class GRUConfig:
    """GRU 网络、优化器与可复现训练配置。"""

    lookback: int = 16
    hidden_size: int = 32
    num_layers: int = 1
    dropout: float = 0.0
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 32
    max_epochs: int = 50
    patience: int = 5
    gradient_clip: float = 1.0
    seed: int = 42
    model_version: str = "1.0"

    def __post_init__(self) -> None:
        """拒绝会产生不明确训练行为的配置。"""

        for name in ("lookback", "hidden_size", "num_layers", "batch_size", "max_epochs"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} 必须是正整数")
        if isinstance(self.patience, bool) or self.patience < 0:
            raise ValueError("patience 必须是非负整数")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout 必须位于 [0, 1)")
        for name in ("learning_rate", "gradient_clip"):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} 必须是有限正数")
        if not np.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight_decay 必须是有限非负数")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError("seed 必须是整数")
        if not self.model_version:
            raise ValueError("model_version 不能为空")

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> Self:
        """从严格字段集合恢复配置。"""

        if not isinstance(value, dict):
            raise TypeError("config 必须是 JSON 对象")
        expected = {field.name for field in fields(cls)}
        if set(value) != expected:
            raise ValueError(f"config 字段必须严格为 {sorted(expected)}")
        return cls(**value)


@dataclass
class SequenceNormalizer:
    """按特征保存训练期均值和标准差；缺失观测不参与统计。"""

    mean: np.ndarray
    scale: np.ndarray

    def __post_init__(self) -> None:
        self.mean = np.asarray(self.mean, dtype=np.float64)
        self.scale = np.asarray(self.scale, dtype=np.float64)
        if self.mean.ndim != 1 or self.scale.shape != self.mean.shape:
            raise ValueError("mean 和 scale 必须是等长一维数组")
        if len(self.mean) == 0 or not np.isfinite(self.mean).all():
            raise ValueError("normalizer 的均值必须是非空有限数组")
        if not np.isfinite(self.scale).all() or (self.scale <= 0).any():
            raise ValueError("normalizer 的标准差必须是有限正数")

    @classmethod
    def identity(cls, n_features: int) -> Self:
        """构造不缩放特征的 normalizer。"""

        return cls(np.zeros(n_features, dtype=np.float64), np.ones(n_features, dtype=np.float64))

    @classmethod
    def fit(cls, values: np.ndarray) -> Self:
        """仅用给定训练行的有限值估计均值和标准差。"""

        array = np.asarray(values, dtype=np.float64)
        if array.ndim != 2 or len(array) == 0:
            raise ValueError("normalizer 训练值必须是非空二维数组")
        finite = np.isfinite(array)
        counts = finite.sum(axis=0)
        safe = np.where(finite, array, 0.0)
        mean = safe.sum(axis=0) / np.maximum(counts, 1)
        centered = np.where(finite, array - mean, 0.0)
        variance = np.square(centered).sum(axis=0) / np.maximum(counts, 1)
        scale = np.sqrt(variance)
        scale = np.where(scale > 1e-12, scale, 1.0)
        return cls(mean, scale)

    def transform(self, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """返回标准化值和原始有限值 mask；缺失位置归零而非前向填充。"""

        array = np.asarray(values, dtype=np.float64)
        if array.ndim != 2 or array.shape[1] != len(self.mean):
            raise ValueError("输入特征维度与 normalizer 不一致")
        finite = np.isfinite(array)
        scaled = (array - self.mean) / self.scale
        return np.where(finite, scaled, 0.0), finite

    def to_dict(self) -> dict[str, Any]:
        """转换为 JSON 可序列化字典。"""

        return {"mean": self.mean.tolist(), "scale": self.scale.tolist()}

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> Self:
        """从严格 JSON 字典恢复 normalizer。"""

        if not isinstance(value, dict) or set(value) != {"mean", "scale"}:
            raise ValueError("normalization 必须且只能包含 mean 和 scale")
        return cls(np.asarray(value["mean"], dtype=np.float64), np.asarray(value["scale"]))


class CausalWindowDataset(Dataset):
    """按股票构造只含当前及过去 ``lookback`` 行的监督窗口。

    ``y`` 由外部提供，绝不会由特征自动向未来平移生成。只有历史行数足够且
    外部标签有限的行才进入监督 Dataset；预测时 ``y=None`` 则只要求历史充足。
    特征中的 NaN/无穷值通过 mask 表示，并在标准化后归零，不做未来填充。
    """

    def __init__(
        self,
        X: pd.DataFrame,
        y: pd.Series | np.ndarray | None = None,
        *,
        lookback: int,
        feature_columns: tuple[str, ...] | list[str] | None = None,
        date_column: str = "date",
        symbol_column: str = "symbol",
        start: Any = None,
        end: Any = None,
        normalizer: SequenceNormalizer | None = None,
        sample_dates: Iterable[Any] | None = None,
    ) -> None:
        """构建窗口端点，不执行任何随机训练/验证切分。"""

        if isinstance(lookback, bool) or not isinstance(lookback, int) or lookback <= 0:
            raise ValueError("lookback 必须是正整数")
        if not isinstance(X, pd.DataFrame) or len(X) == 0:
            raise ValueError("X 必须是非空 pandas.DataFrame")
        if not X.index.is_unique:
            raise ValueError("序列模型要求 X 的索引唯一，以安全映射预测输出")
        if date_column not in X or symbol_column not in X:
            raise ValueError(f"X 必须包含 {date_column!r} 和 {symbol_column!r}")
        if X[symbol_column].isna().any():
            raise ValueError("股票代码不能缺失")
        if feature_columns is None:
            feature_columns = [
                str(column) for column in X.columns if column not in {date_column, symbol_column}
            ]
        self.feature_names = tuple(str(column) for column in feature_columns)
        if not self.feature_names or len(set(self.feature_names)) != len(self.feature_names):
            raise ValueError("至少需要一个不重复的特征列")
        missing_columns = [name for name in self.feature_names if name not in X.columns]
        if missing_columns:
            raise ValueError(f"缺少特征列: {missing_columns}")
        if date_column in self.feature_names or symbol_column in self.feature_names:
            raise ValueError("日期和股票代码不能同时作为数值特征")

        frame = X.copy()
        dates = _datetime_index(frame[date_column])
        frame[date_column] = dates
        if frame.duplicated([symbol_column, date_column]).any():
            raise ValueError("同一股票同一日期不能有重复行")
        try:
            numeric = (
                frame.loc[:, list(self.feature_names)]
                .apply(pd.to_numeric, errors="raise")
                .astype(np.float64)
            )
        except (TypeError, ValueError) as exc:
            raise ValueError("序列特征必须为数值或可安全转换为数值") from exc

        if isinstance(y, pd.Series):
            if not y.index.equals(frame.index):
                raise ValueError("y 的索引必须与 X 完全一致，以避免标签错位")
            target = pd.to_numeric(y, errors="raise").to_numpy(dtype=np.float64)
        elif y is None:
            target = np.full(len(frame), np.nan, dtype=np.float64)
        else:
            target = np.asarray(y, dtype=np.float64)
            if target.ndim != 1 or len(target) != len(frame):
                raise ValueError("y 必须是一维且长度与 X 相同")

        self.lookback = lookback
        self.normalizer = normalizer or SequenceNormalizer.identity(len(self.feature_names))
        values, finite = self.normalizer.transform(numeric.to_numpy(dtype=np.float64))
        ordered = frame.sort_values([symbol_column, date_column], kind="mergesort")
        ordered_positions = frame.index.get_indexer(ordered.index)
        self._values = np.asarray(values[ordered_positions], dtype=np.float32)
        self._mask = np.asarray(finite[ordered_positions], dtype=np.float32)
        ordered_dates = _datetime_index(ordered[date_column])
        ordered_target = target[ordered_positions]
        start_bound = None if start is None else _timestamp(start, "start")
        end_bound = None if end is None else _timestamp(end, "end")
        if start_bound is not None and end_bound is not None and start_bound > end_bound:
            raise ValueError("start 不能晚于 end")
        allowed_dates = None if sample_dates is None else set(_datetime_index(list(sample_dates)))

        starts: list[int] = []
        ends: list[int] = []
        groups = ordered.groupby(symbol_column, sort=False).indices
        for group_rows in groups.values():
            rows = np.asarray(group_rows, dtype=np.int64)
            for local_end in range(lookback - 1, len(rows)):
                global_end = int(rows[local_end])
                date = ordered_dates[global_end]
                if start_bound is not None and date < start_bound:
                    continue
                if end_bound is not None and date > end_bound:
                    continue
                if allowed_dates is not None and date not in allowed_dates:
                    continue
                if y is not None and not np.isfinite(ordered_target[global_end]):
                    continue
                ends.append(global_end)
                starts.append(global_end - lookback + 1)
        self._starts = np.asarray(starts, dtype=np.int64)
        self._ends = np.asarray(ends, dtype=np.int64)
        self.sample_positions = ordered_positions[self._ends]
        self.sample_index = frame.index[self.sample_positions]
        self.dates = ordered_dates[self._ends]
        self.symbols = ordered[symbol_column].to_numpy()[self._ends]
        self._targets = np.asarray(ordered_target[self._ends], dtype=np.float32)

    def __len__(self) -> int:
        """返回历史充足且标签有效的窗口数量。"""

        return len(self._ends)

    def __getitem__(self, item: int) -> dict[str, torch.Tensor | int]:
        """返回一个窗口、缺失 mask、外部标签及原始行位置。"""

        start = int(self._starts[item])
        stop = int(self._ends[item]) + 1
        features = torch.from_numpy(self._values[start:stop]).clone()
        mask = torch.from_numpy(self._mask[start:stop]).clone()
        target = torch.tensor(self._targets[item], dtype=torch.float32)
        return {
            "features": features,
            "mask": mask,
            "target": target,
            "position": int(self.sample_positions[item]),
        }


class _GRUNetwork(nn.Module):
    """将缺失 mask 一并输入 GRU 的轻量回归头。"""

    def __init__(self, n_features: int, config: GRUConfig) -> None:
        super().__init__()
        recurrent_dropout = config.dropout if config.num_layers > 1 else 0.0
        self.gru = nn.GRU(
            input_size=n_features * 2,
            hidden_size=config.hidden_size,
            num_layers=config.num_layers,
            batch_first=True,
            dropout=recurrent_dropout,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(config.hidden_size),
            nn.Linear(config.hidden_size, 1),
        )

    def forward(self, features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        sequence = torch.cat((features, mask), dim=-1)
        _, hidden = self.gru(sequence)
        return self.head(hidden[-1]).squeeze(-1)


def _seed_everything(seed: int) -> None:
    """为网络初始化和 DataLoader 之外的 PyTorch 操作固定种子。"""

    torch.manual_seed(seed)
    if torch.cuda.is_available():  # pragma: no cover - CPU CI 不执行
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    if hasattr(torch.backends, "cudnn"):  # pragma: no cover - CPU 构建通常无影响
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


class GRURegressor(TrainableModel):
    """外部时间边界驱动、支持 early stopping 的因果 GRU 回归器。"""

    def __init__(self, config: GRUConfig | None = None, *, device: str = "cpu") -> None:
        self.config = config or GRUConfig()
        super().__init__(seed=self.config.seed, model_version=self.config.model_version)
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("请求了 CUDA，但当前 PyTorch 环境没有可用 CUDA")
        self.normalizer: SequenceNormalizer | None = None
        self._network: _GRUNetwork | None = None
        self.training_history: list[dict[str, float | int]] = []

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series | np.ndarray,
        *,
        train_start: Any,
        train_end: Any,
        validation_start: Any = None,
        validation_end: Any = None,
        train_dates: Iterable[Any] | None = None,
        validation_dates: Iterable[Any] | None = None,
    ) -> Self:
        """在调用方给定日期区间训练，不在内部随机切分验证集。

        训练窗口可以使用 ``train_start`` 之前的行作为历史，但监督端点必须落在
        训练区间内。归一化只使用训练区间内的原始行。若给出验证区间，两个边界
        必须同时提供且验证起点晚于训练终点。
        """

        train_start_ts = _timestamp(train_start, "train_start")
        train_end_ts = _timestamp(train_end, "train_end")
        if train_start_ts > train_end_ts:
            raise ValueError("train_start 不能晚于 train_end")
        if (validation_start is None) != (validation_end is None):
            raise ValueError("validation_start 和 validation_end 必须同时提供")
        validation_start_ts = None
        validation_end_ts = None
        if validation_start is not None:
            validation_start_ts = _timestamp(validation_start, "validation_start")
            validation_end_ts = _timestamp(validation_end, "validation_end")
            if validation_start_ts > validation_end_ts:
                raise ValueError("validation_start 不能晚于 validation_end")
            if validation_start_ts <= train_end_ts:
                raise ValueError("验证区间必须晚于训练区间，禁止重叠或随机切分")
        if not isinstance(X, pd.DataFrame) or len(X) == 0:
            raise ValueError("X 必须是非空 pandas.DataFrame")
        if "date" not in X or "symbol" not in X:
            raise ValueError("X 必须包含 date 和 symbol 列")
        feature_names = tuple(
            str(column) for column in X.columns if column not in {"date", "symbol"}
        )
        dates = _datetime_index(X["date"])
        train_rows = (dates >= train_start_ts) & (dates <= train_end_ts)
        if train_dates is not None:
            train_rows &= dates.isin(_datetime_index(list(train_dates)))
        if not train_rows.any():
            raise ValueError("给定训练日期内没有原始行")
        try:
            numeric = (
                X.loc[:, list(feature_names)]
                .apply(pd.to_numeric, errors="raise")
                .astype(np.float64)
            )
        except (TypeError, ValueError) as exc:
            raise ValueError("序列特征必须为数值或可安全转换为数值") from exc

        self._metadata = ModelMetadata(
            feature_names=feature_names,
            seed=self.config.seed,
            model_version=self.config.model_version,
        )
        started = utc_now_iso()
        _seed_everything(self.config.seed)
        self.normalizer = SequenceNormalizer.fit(numeric.to_numpy()[train_rows])
        train_dataset = CausalWindowDataset(
            X,
            y,
            lookback=self.config.lookback,
            feature_columns=list(feature_names),
            start=train_start_ts,
            end=train_end_ts,
            normalizer=self.normalizer,
            sample_dates=train_dates,
        )
        if len(train_dataset) == 0:
            raise ValueError("训练区间内没有历史充足且标签有效的样本")
        validation_dataset: CausalWindowDataset | None = None
        if validation_start_ts is not None:
            validation_dataset = CausalWindowDataset(
                X,
                y,
                lookback=self.config.lookback,
                feature_columns=list(feature_names),
                start=validation_start_ts,
                end=validation_end_ts,
                normalizer=self.normalizer,
                sample_dates=validation_dates,
            )
            if len(validation_dataset) == 0:
                raise ValueError("验证区间内没有历史充足且标签有效的样本")

        generator = torch.Generator(device="cpu")
        generator.manual_seed(self.config.seed)
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            generator=generator,
            num_workers=0,
            pin_memory=False,
        )
        validation_loader = None
        if validation_dataset is not None:
            validation_loader = DataLoader(
                validation_dataset,
                batch_size=self.config.batch_size,
                shuffle=False,
                num_workers=0,
                pin_memory=False,
            )
        self._network = _GRUNetwork(len(feature_names), self.config).to(self.device)
        optimizer = torch.optim.AdamW(
            self._network.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )
        loss_function = nn.MSELoss()
        best_validation = float("inf")
        best_state: dict[str, torch.Tensor] | None = None
        stale_epochs = 0
        self.training_history = []

        for epoch in range(1, self.config.max_epochs + 1):
            self._network.train()
            train_loss = 0.0
            train_count = 0
            for batch in train_loader:
                features = batch["features"].to(self.device)
                mask = batch["mask"].to(self.device)
                target = batch["target"].to(self.device)
                optimizer.zero_grad(set_to_none=True)
                prediction = self._network(features, mask)
                loss = loss_function(prediction, target)
                if not torch.isfinite(loss):
                    raise RuntimeError("GRU 训练产生了非有限损失")
                loss.backward()
                nn.utils.clip_grad_norm_(
                    self._network.parameters(),
                    self.config.gradient_clip,
                    error_if_nonfinite=True,
                )
                optimizer.step()
                count = int(target.shape[0])
                train_loss += float(loss.detach().cpu()) * count
                train_count += count
            epoch_result: dict[str, float | int] = {
                "epoch": epoch,
                "train_loss": train_loss / train_count,
            }

            if validation_loader is not None:
                self._network.eval()
                validation_loss = 0.0
                validation_count = 0
                with torch.no_grad():
                    for batch in validation_loader:
                        features = batch["features"].to(self.device)
                        mask = batch["mask"].to(self.device)
                        target = batch["target"].to(self.device)
                        prediction = self._network(features, mask)
                        loss = loss_function(prediction, target)
                        count = int(target.shape[0])
                        validation_loss += float(loss.detach().cpu()) * count
                        validation_count += count
                mean_validation = validation_loss / validation_count
                if not np.isfinite(mean_validation):
                    raise RuntimeError("GRU 验证产生了非有限损失")
                epoch_result["validation_loss"] = mean_validation
                if mean_validation < best_validation - 1e-12:
                    best_validation = mean_validation
                    best_state = copy.deepcopy(self._network.state_dict())
                    stale_epochs = 0
                else:
                    stale_epochs += 1
            self.training_history.append(epoch_result)
            if validation_loader is not None and stale_epochs > self.config.patience:
                break

        if best_state is not None:
            self._network.load_state_dict(best_state)
        self._metadata = ModelMetadata(
            n_samples=len(train_dataset),
            feature_names=feature_names,
            seed=self.config.seed,
            training_started_at=started,
            training_finished_at=utc_now_iso(),
            model_version=self.config.model_version,
            is_trained=True,
        )
        return self

    def predict(
        self,
        X: pd.DataFrame,
        *,
        start: Any = None,
        end: Any = None,
    ) -> pd.Series:
        """只返回历史充足的窗口端点预测，保留原始索引和行序。"""

        self.require_trained()
        assert self._network is not None and self.normalizer is not None
        dataset = CausalWindowDataset(
            X,
            None,
            lookback=self.config.lookback,
            feature_columns=list(self.metadata.feature_names),
            start=start,
            end=end,
            normalizer=self.normalizer,
        )
        loader = DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=False,
        )
        output: list[np.ndarray] = []
        self._network.eval()
        with torch.no_grad():
            for batch in loader:
                features = batch["features"].to(self.device)
                mask = batch["mask"].to(self.device)
                prediction = self._network(features, mask)
                output.append(prediction.detach().cpu().numpy().astype(np.float64))
        values = np.concatenate(output) if output else np.empty(0, dtype=np.float64)
        if not np.isfinite(values).all():
            raise RuntimeError("GRU 产生了非有限预测")
        return pd.Series(values, index=dataset.sample_index, name="prediction")

    def save(self, path: str | Path) -> None:
        """保存 config、state、normalization、metadata 和训练历史。"""

        self.require_trained()
        assert self._network is not None and self.normalizer is not None
        destination = Path(path)
        destination.mkdir(parents=True, exist_ok=True)
        (destination / "config.json").write_text(
            json.dumps(asdict(self.config), indent=2, sort_keys=True), encoding="utf-8"
        )
        (destination / "normalization.json").write_text(
            json.dumps(self.normalizer.to_dict(), indent=2, sort_keys=True), encoding="utf-8"
        )
        (destination / "metadata.json").write_text(
            json.dumps(self.metadata.to_dict(), indent=2, sort_keys=True), encoding="utf-8"
        )
        (destination / "history.json").write_text(
            json.dumps(self.training_history, indent=2), encoding="utf-8"
        )
        torch.save(self._network.state_dict(), destination / "state.pt")

    @classmethod
    def load(cls, path: str | Path, *, device: str = "cpu") -> Self:
        """从完整目录恢复模型，加载权重时使用 ``weights_only=True``。"""

        source = Path(path)
        config = GRUConfig.from_dict(
            json.loads((source / "config.json").read_text(encoding="utf-8"))
        )
        metadata = ModelMetadata.from_dict(
            json.loads((source / "metadata.json").read_text(encoding="utf-8"))
        )
        normalizer = SequenceNormalizer.from_dict(
            json.loads((source / "normalization.json").read_text(encoding="utf-8"))
        )
        history = json.loads((source / "history.json").read_text(encoding="utf-8"))
        if not isinstance(history, list):
            raise ValueError("history.json 必须是数组")
        model = cls(config, device=device)
        _seed_everything(config.seed)
        model._network = _GRUNetwork(len(metadata.feature_names), config).to(model.device)
        state = torch.load(source / "state.pt", map_location=model.device, weights_only=True)
        model._network.load_state_dict(state)
        model.normalizer = normalizer
        model._metadata = metadata
        model.training_history = history
        model.require_trained()
        model._network.eval()
        return model

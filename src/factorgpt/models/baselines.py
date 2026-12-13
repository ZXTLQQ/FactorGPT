"""仅依赖 NumPy、pandas 和 scikit-learn 的可训练基线。"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any, Self

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .base import ModelMetadata, TrainableModel, utc_now_iso


def _numeric_frame(
    X: pd.DataFrame,
    *,
    feature_names: tuple[str, ...] | None = None,
) -> pd.DataFrame:
    """转换为 float64，并把正负无穷显式视作缺失值。"""

    if not isinstance(X, pd.DataFrame):
        raise TypeError("X 必须是 pandas.DataFrame")
    if X.columns.has_duplicates:
        raise ValueError("特征列名不能重复")
    if feature_names is None:
        if len(X.columns) == 0:
            raise ValueError("至少需要一个特征列")
        selected = X.copy()
    else:
        missing = [name for name in feature_names if name not in X.columns]
        if missing:
            raise ValueError(f"缺少训练特征列: {missing}")
        selected = X.loc[:, list(feature_names)].copy()
    try:
        numeric = selected.apply(pd.to_numeric, errors="raise").astype(np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("所有特征必须为数值或可安全转换为数值") from exc
    return numeric.mask(~np.isfinite(numeric), np.nan)


def _target_array(y: Any, index: pd.Index) -> np.ndarray:
    """对齐并校验监督标签，不丢弃含缺失标签的行。"""

    if isinstance(y, pd.Series):
        if not y.index.equals(index):
            raise ValueError("y 的索引必须与 X 完全一致，以避免隐式错位")
        values = pd.to_numeric(y, errors="raise").to_numpy(dtype=np.float64)
    else:
        values = np.asarray(y, dtype=np.float64)
        if values.ndim != 1 or len(values) != len(index):
            raise ValueError("y 必须是一维且长度与 X 相同")
    if not np.isfinite(values).all():
        raise ValueError("基线训练标签不能包含 NaN 或无穷值")
    return values


def _sample_weight_array(sample_weight: Any, index: pd.Index) -> np.ndarray | None:
    """校验可选样本权重。"""

    if sample_weight is None:
        return None
    if isinstance(sample_weight, pd.Series):
        if not sample_weight.index.equals(index):
            raise ValueError("sample_weight 的索引必须与 X 完全一致")
        values = sample_weight.to_numpy(dtype=np.float64)
    else:
        values = np.asarray(sample_weight, dtype=np.float64)
    if values.ndim != 1 or len(values) != len(index):
        raise ValueError("sample_weight 必须是一维且长度与 X 相同")
    if not np.isfinite(values).all() or (values < 0).any() or not values.any():
        raise ValueError("sample_weight 必须有限、非负且至少一个为正")
    return values


class _SklearnBaseline(TrainableModel):
    """共享预处理、索引保持和序列化逻辑。"""

    def __init__(self, *, seed: int, model_version: str) -> None:
        super().__init__(seed=seed, model_version=model_version)
        self.preprocessor: Pipeline | None = None
        self.estimator: Any = None

    def _build_pipeline(self) -> Pipeline:
        raise NotImplementedError

    def _fit_pipeline(self, X: pd.DataFrame, y: Any, sample_weight: Any) -> int:
        started = utc_now_iso()
        numeric = _numeric_frame(X)
        if len(numeric) == 0:
            raise ValueError("训练集不能为空")
        if numeric.isna().all(axis=0).any():
            names = numeric.columns[numeric.isna().all(axis=0)].tolist()
            raise ValueError(f"以下训练特征完全没有可估计缺失值的观测: {names}")
        target = _target_array(y, X.index)
        weights = _sample_weight_array(sample_weight, X.index)
        feature_names = tuple(str(name) for name in numeric.columns)
        numeric.columns = feature_names
        self._metadata = ModelMetadata(
            feature_names=feature_names,
            seed=self.metadata.seed,
            model_version=self.metadata.model_version,
        )
        pipeline = self._build_pipeline()
        fit_params = {} if weights is None else {"model__sample_weight": weights}
        pipeline.fit(numeric, target, **fit_params)
        self.preprocessor = pipeline
        self.estimator = pipeline.named_steps["model"]
        self._metadata = ModelMetadata(
            n_samples=len(numeric),
            feature_names=feature_names,
            seed=self.metadata.seed,
            training_started_at=started,
            training_finished_at=utc_now_iso(),
            model_version=self.metadata.model_version,
            is_trained=True,
        )
        return len(numeric)

    def predict(self, X: pd.DataFrame, **kwargs: Any) -> pd.Series:
        """返回与输入索引及行序完全一致的预测 Series。"""

        del kwargs
        self.require_trained()
        assert self.preprocessor is not None
        numeric = _numeric_frame(X, feature_names=self.metadata.feature_names)
        values = np.asarray(self.preprocessor.predict(numeric), dtype=np.float64)
        if not np.isfinite(values).all():
            raise RuntimeError("模型产生了非有限预测")
        return pd.Series(values, index=X.index, name="prediction")

    def save(self, path: str | Path) -> None:
        """使用 joblib 保存完整训练管线及元数据。"""

        self.require_trained()
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, destination)

    @classmethod
    def load(cls, path: str | Path, **kwargs: Any) -> Self:
        """从 joblib 文件恢复模型并检查具体类型。"""

        del kwargs
        # NumPy 2.5 弃用了 ndarray.shape 赋值，而 joblib 1.x 的数组读取器仍使用它。
        # 仅屏蔽该精确第三方告警，其它 DeprecationWarning 仍按项目配置报错。
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r"Setting the shape on a NumPy array has been deprecated.*",
                category=DeprecationWarning,
                module=r"joblib\.numpy_pickle",
            )
            model = joblib.load(Path(path))
        if not isinstance(model, cls):
            raise TypeError(f"存档不是 {cls.__name__}")
        model.require_trained()
        return model


class RidgeBaseline(_SklearnBaseline):
    """带训练中位数填补和训练期标准化的 Ridge 回归。"""

    def __init__(
        self,
        *,
        alpha: float = 1.0,
        seed: int = 42,
        model_version: str = "1.0",
    ) -> None:
        super().__init__(seed=seed, model_version=model_version)
        if alpha <= 0:
            raise ValueError("alpha 必须为正")
        self.alpha = float(alpha)

    def _build_pipeline(self) -> Pipeline:
        return Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", Ridge(alpha=self.alpha, random_state=self.metadata.seed)),
            ]
        )

    def fit(
        self,
        X: pd.DataFrame,
        y: Any,
        *,
        sample_weight: Any = None,
    ) -> Self:
        """只在本次训练数据上拟合填补器、缩放器和 Ridge。"""

        self._fit_pipeline(X, y, sample_weight)
        return self


class HistGradientBoostingBaseline(_SklearnBaseline):
    """带显式中位数填补的直方图梯度提升回归基线。"""

    def __init__(
        self,
        *,
        learning_rate: float = 0.05,
        max_iter: int = 200,
        max_leaf_nodes: int = 31,
        l2_regularization: float = 0.0,
        seed: int = 42,
        model_version: str = "1.0",
    ) -> None:
        super().__init__(seed=seed, model_version=model_version)
        if learning_rate <= 0 or max_iter <= 0 or max_leaf_nodes < 2:
            raise ValueError("学习率、迭代数或叶子节点数不合法")
        if l2_regularization < 0:
            raise ValueError("l2_regularization 不能为负")
        self.learning_rate = float(learning_rate)
        self.max_iter = int(max_iter)
        self.max_leaf_nodes = int(max_leaf_nodes)
        self.l2_regularization = float(l2_regularization)

    def _build_pipeline(self) -> Pipeline:
        return Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    HistGradientBoostingRegressor(
                        learning_rate=self.learning_rate,
                        max_iter=self.max_iter,
                        max_leaf_nodes=self.max_leaf_nodes,
                        l2_regularization=self.l2_regularization,
                        early_stopping=False,
                        random_state=self.metadata.seed,
                    ),
                ),
            ]
        )

    def fit(
        self,
        X: pd.DataFrame,
        y: Any,
        *,
        sample_weight: Any = None,
    ) -> Self:
        """训练梯度提升模型；不会从训练集内部随机划出验证集。"""

        self._fit_pipeline(X, y, sample_weight)
        return self

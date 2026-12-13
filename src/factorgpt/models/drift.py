"""滚动重训与时间衰减工具，不包含虚构的未来分布生成。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class RollingRetrainWindow:
    """一个严格先训练、后推理的滚动时间窗口。"""

    train_start: pd.Timestamp
    train_end: pd.Timestamp
    inference_start: pd.Timestamp
    inference_end: pd.Timestamp


@dataclass(frozen=True)
class ResearchExtensionStatus:
    """研究扩展的真实实现状态。"""

    name: str
    implemented: bool
    description: str


DDG_DA_STATUS = ResearchExtensionStatus(
    name="DDG-DA",
    implemented=False,
    description=(
        "DDG-DA 仅为后续研究扩展；当前模块不生成未来分布、不合成未来样本，"
        "也不把滚动重训或时间衰减宣称为 DDG-DA。"
    ),
)


def rolling_retrain_plan(
    dates: object,
    *,
    train_periods: int,
    retrain_every: int,
    expanding: bool = False,
) -> tuple[RollingRetrainWindow, ...]:
    """根据排序后的唯一日期构造滚动重训计划。

    Args:
        dates: 可用日期，函数内部排序但不修改调用方对象。
        train_periods: 非 expanding 模式下每次训练使用的最近日期数；也是
            expanding 模式首次训练所需的最少日期数。
        retrain_every: 每次重训之间向前推进的日期数。
        expanding: 为真时保留全部历史，否则使用固定长度滚动窗口。

    Returns:
        训练区间与后续推理区间绝不重叠的窗口元组。
    """

    if train_periods <= 0 or retrain_every <= 0:
        raise ValueError("train_periods 和 retrain_every 必须为正")
    calendar = pd.DatetimeIndex(pd.to_datetime(dates, errors="raise")).sort_values().unique()
    if len(calendar) <= train_periods:
        return ()
    windows: list[RollingRetrainWindow] = []
    for inference_pos in range(train_periods, len(calendar), retrain_every):
        train_pos = 0 if expanding else inference_pos - train_periods
        inference_end_pos = min(inference_pos + retrain_every, len(calendar)) - 1
        windows.append(
            RollingRetrainWindow(
                train_start=calendar[train_pos],
                train_end=calendar[inference_pos - 1],
                inference_start=calendar[inference_pos],
                inference_end=calendar[inference_end_pos],
            )
        )
    return tuple(windows)


def time_decay_weights(
    dates: object,
    *,
    half_life: float,
    unit: str = "D",
    index: pd.Index | None = None,
) -> pd.Series:
    """计算最新样本权重为 1 的指数时间衰减权重。

    ``half_life`` 以 ``unit`` 指定的 pandas 时间单位计量，例如默认的日。
    每个权重为 ``0.5 ** (年龄 / 半衰期)``，不做可能掩盖跨度的归一化。
    """

    if not np.isfinite(half_life) or half_life <= 0:
        raise ValueError("half_life 必须是有限正数")
    timestamps = pd.DatetimeIndex(pd.to_datetime(dates, errors="raise"))
    if timestamps.hasnans:
        raise ValueError("dates 不能包含 NaT")
    if index is None:
        index = pd.RangeIndex(len(timestamps))
    if len(index) != len(timestamps):
        raise ValueError("index 与 dates 长度必须一致")
    half_life_delta = pd.Timedelta(half_life, unit=unit)
    if half_life_delta <= pd.Timedelta(0):
        raise ValueError("half_life 在当前 unit 下必须为正")
    newest = timestamps.max()
    ages = np.asarray(
        [(newest - timestamp) / half_life_delta for timestamp in timestamps],
        dtype=np.float64,
    )
    return pd.Series(np.power(0.5, ages), index=index, name="sample_weight")

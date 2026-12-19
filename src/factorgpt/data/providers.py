"""用户可注册的数据源：本地文件、SQL 数据库、Tushare 与 AkShare。

适配器只负责取数与列名映射；单位与复权口径必须显式声明，最终统一交给
:func:`factorgpt.data.schema.normalise_bars` 校验，不会从数量级猜测单位。
第三方依赖全部惰性导入，缺失时抛出 :class:`ProviderError` 而非静默降级。
"""

from __future__ import annotations

import importlib
import os
import re
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

import pandas as pd

from .io import load_bars as load_file_bars
from .schema import normalise_bars

_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)?$")
_SAFE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
_ALLOWED_VOLUME_UNITS = {"shares", "lots"}
_ALLOWED_AMOUNT_UNITS = {"CNY", "k_CNY"}
_ALLOWED_ADJUSTMENTS = {"none", "forward", "backward"}
_AKSHARE_ADJUST = {"none": "", "forward": "qfq", "backward": "hfq"}

TUSHARE_COLUMNS = {
    "ts_code": "symbol",
    "trade_date": "date",
    "open": "open",
    "high": "high",
    "low": "low",
    "close": "close",
    "vol": "volume",
    "amount": "amount",
}
AKSHARE_COLUMNS = {
    "日期": "date",
    "股票代码": "symbol",
    "开盘": "open",
    "收盘": "close",
    "最高": "high",
    "最低": "low",
    "成交量": "volume",
    "成交额": "amount",
}


class ProviderError(RuntimeError):
    """数据源不可用、依赖缺失或返回结构不符合预期。"""


@dataclass(frozen=True)
class SourceSpec:
    """一个已注册的数据源及其显式单位/复权声明。"""

    name: str
    kind: str
    options: dict[str, Any] = field(default_factory=dict)
    volume_unit: str = "shares"
    amount_unit: str = "CNY"
    price_adjustment: str = "none"
    vwap_adjustment: str = "none"

    def __post_init__(self) -> None:
        if not self.name or not _SAFE_NAME.fullmatch(self.name):
            raise ProviderError("数据源名称必须是 1-64 个安全字符")
        if self.kind not in {"file", "db", "tushare", "akshare"}:
            raise ProviderError(f"不支持的数据源类型: {self.kind}")
        if self.volume_unit not in _ALLOWED_VOLUME_UNITS:
            raise ProviderError("volume_unit 必须是 shares 或 lots")
        if self.amount_unit not in _ALLOWED_AMOUNT_UNITS:
            raise ProviderError("amount_unit 必须是 CNY 或 k_CNY")
        if self.price_adjustment not in _ALLOWED_ADJUSTMENTS:
            raise ProviderError("price_adjustment 必须是 none/forward/backward")
        if self.vwap_adjustment not in _ALLOWED_ADJUSTMENTS:
            raise ProviderError("vwap_adjustment 必须是 none/forward/backward")


def redact_dsn(dsn: str) -> str:
    """返回不含用户信息的 DSN 摘要，用于终端展示。"""

    try:
        parsed = urlsplit(dsn)
    except ValueError:
        return "<dsn>"
    if not parsed.scheme:
        return "<dsn>"
    host = parsed.hostname or ""
    if parsed.port:
        host = f"{host}:{parsed.port}"
    return f"{parsed.scheme}://{host}{parsed.path}"


def _import(module: str, feature: str) -> Any:
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        raise ProviderError(
            f"{feature} 需要安装可选依赖：pip install 'factorgpt[connectors]'"
        ) from exc


def _map_columns(frame: pd.DataFrame, mapping: dict[str, str], source: str) -> pd.DataFrame:
    missing = [key for key in mapping if key not in frame.columns]
    if missing:
        raise ProviderError(f"{source} 返回缺少列 {missing}；实际列为 {list(frame.columns)}")
    return frame[list(mapping)].rename(columns=mapping).copy()


def _read_db(*, dsn: str, table: str, limit: int | None = None) -> pd.DataFrame:
    if not dsn:
        raise ProviderError("数据库数据源缺少 dsn")
    if not _IDENTIFIER.fullmatch(table):
        raise ProviderError("table 必须是合法的 SQL 标识符，可带 schema 前缀")
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 1):
        raise ProviderError("limit 必须是正整数")
    sqlalchemy = _import("sqlalchemy", "数据库接入")
    # table 已通过 _IDENTIFIER 白名单校验，limit 为正整数，不存在注入面。
    query = f"SELECT * FROM {table}"  # noqa: S608
    if limit is not None:
        query += f" LIMIT {limit}"
    engine = sqlalchemy.create_engine(dsn)
    try:
        return pd.read_sql_query(query, engine)
    finally:
        engine.dispose()


def _read_tushare(*, symbols: list[str], start: str, end: str, token_env: str) -> pd.DataFrame:
    token = os.environ.get(token_env, "").strip()
    if not token:
        raise ProviderError(f"环境变量 {token_env} 未设置 Tushare token")
    if not symbols:
        raise ProviderError("Tushare 数据源缺少 symbols")
    tushare = _import("tushare", "Tushare 接入")
    pro = tushare.pro_api(token)
    frames = []
    for symbol in symbols:
        frame = pro.daily(ts_code=symbol, start_date=start, end_date=end)
        if frame is None or len(frame) == 0:
            continue
        frames.append(frame)
    if not frames:
        raise ProviderError("Tushare 未返回任何行情，请检查代码与日期区间")
    mapped = _map_columns(pd.concat(frames, ignore_index=True), TUSHARE_COLUMNS, "Tushare")
    mapped["date"] = pd.to_datetime(mapped["date"], format="%Y%m%d", errors="raise").dt.normalize()
    return mapped


def _read_akshare(*, symbols: list[str], start: str, end: str, adjust: str) -> pd.DataFrame:
    if not symbols:
        raise ProviderError("AkShare 数据源缺少 symbols")
    akshare = _import("akshare", "AkShare 接入")
    frames = []
    for symbol in symbols:
        frame = akshare.stock_zh_a_hist(
            symbol=symbol, period="daily", start_date=start, end_date=end, adjust=adjust
        )
        if frame is None or len(frame) == 0:
            continue
        frames.append(frame)
    if not frames:
        raise ProviderError("AkShare 未返回任何行情，请检查代码与日期区间")
    mapped = _map_columns(pd.concat(frames, ignore_index=True), AKSHARE_COLUMNS, "AkShare")
    mapped["date"] = pd.to_datetime(mapped["date"], errors="raise").dt.normalize()
    return mapped


def load_bars_from_source(spec: SourceSpec) -> pd.DataFrame:
    """按注册信息取数并统一通过行情契约校验。"""

    if spec.kind == "file":
        path = spec.options.get("path")
        if not path:
            raise ProviderError("file 数据源缺少 path")
        return load_file_bars(
            path,
            volume_unit=spec.volume_unit,
            amount_unit=spec.amount_unit,
            price_adjustment=spec.price_adjustment,
            vwap_adjustment=spec.vwap_adjustment,
        )
    if spec.kind == "tushare" and spec.price_adjustment != "none":
        raise ProviderError("Tushare daily 接口返回不复权行情，price_adjustment 只能声明为 none")
    if spec.kind == "db":
        raw = _read_db(
            dsn=spec.options.get("dsn", ""),
            table=spec.options.get("table", ""),
            limit=spec.options.get("limit"),
        )
    elif spec.kind == "tushare":
        raw = _read_tushare(
            symbols=list(spec.options.get("symbols", [])),
            start=str(spec.options.get("start", "")),
            end=str(spec.options.get("end", "")),
            token_env=str(spec.options.get("token_env", "TUSHARE_TOKEN")),
        )
    else:
        raw = _read_akshare(
            symbols=list(spec.options.get("symbols", [])),
            start=str(spec.options.get("start", "")),
            end=str(spec.options.get("end", "")),
            adjust=_AKSHARE_ADJUST[spec.price_adjustment],
        )
    return normalise_bars(
        raw,
        volume_unit=spec.volume_unit,
        amount_unit=spec.amount_unit,
        price_adjustment=spec.price_adjustment,
        vwap_adjustment=spec.vwap_adjustment,
    )


__all__ = [
    "AKSHARE_COLUMNS",
    "TUSHARE_COLUMNS",
    "ProviderError",
    "SourceSpec",
    "load_bars_from_source",
    "redact_dsn",
]

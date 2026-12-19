from __future__ import annotations

import sys
import types
from pathlib import Path

import pandas as pd
import pytest

import factorgpt.data.providers as providers
from factorgpt.data.providers import (
    ProviderError,
    SourceSpec,
    load_bars_from_source,
    redact_dsn,
)


def _bars_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": ["2020-01-02", "2020-01-03"],
            "symbol": ["000001.SZ", "000001.SZ"],
            "open": [10.0, 10.5],
            "high": [11.0, 11.5],
            "low": [9.0, 10.0],
            "close": [10.5, 11.0],
            "volume": [1000.0, 1200.0],
            "amount": [10500.0, 13200.0],
        }
    )


def test_source_spec_rejects_invalid_declarations() -> None:
    with pytest.raises(ProviderError, match="数据源名称"):
        SourceSpec(name="bad name", kind="file")
    with pytest.raises(ProviderError, match="不支持的数据源类型"):
        SourceSpec(name="ok", kind="ftp")
    with pytest.raises(ProviderError, match="volume_unit"):
        SourceSpec(name="ok", kind="file", volume_unit="kg")
    with pytest.raises(ProviderError, match="amount_unit"):
        SourceSpec(name="ok", kind="file", amount_unit="USD")
    with pytest.raises(ProviderError, match="price_adjustment"):
        SourceSpec(name="ok", kind="file", price_adjustment="auto")
    with pytest.raises(ProviderError, match="vwap_adjustment"):
        SourceSpec(name="ok", kind="file", vwap_adjustment="auto")


def test_redact_dsn_hides_credentials() -> None:
    assert redact_dsn("postgresql+psycopg://user:secret@localhost:5432/db") == (
        "postgresql+psycopg://localhost:5432/db"
    )
    assert redact_dsn("sqlite:///data.db") == "sqlite:///data.db"
    assert redact_dsn("not-a-dsn") == "<dsn>"


def test_file_source_loads_through_contract(tmp_path: Path) -> None:
    bars = tmp_path / "bars.csv"
    _bars_frame().to_csv(bars, index=False)
    spec = SourceSpec(name="local", kind="file", options={"path": str(bars)})
    frame = load_bars_from_source(spec)
    assert len(frame) == 2
    assert list(frame.columns)[:2] == ["date", "symbol"]

    with pytest.raises(ProviderError, match="缺少 path"):
        load_bars_from_source(SourceSpec(name="local", kind="file"))


def test_db_source_uses_validated_identifier(monkeypatch: pytest.MonkeyPatch) -> None:
    disposed = {"value": False}
    captured: dict[str, object] = {}

    class FakeEngine:
        def dispose(self) -> None:
            disposed["value"] = True

    fake_sqlalchemy = types.ModuleType("sqlalchemy")
    fake_sqlalchemy.create_engine = lambda dsn: FakeEngine()
    monkeypatch.setitem(sys.modules, "sqlalchemy", fake_sqlalchemy)

    def fake_read_sql_query(query: str, engine: object) -> pd.DataFrame:
        captured["query"] = query
        return _bars_frame()

    monkeypatch.setattr(providers.pd, "read_sql_query", fake_read_sql_query)
    spec = SourceSpec(
        name="warehouse",
        kind="db",
        options={"dsn": "postgresql://u:p@h/db", "table": "bars", "limit": 10},
    )
    frame = load_bars_from_source(spec)
    assert len(frame) == 2
    assert captured["query"] == "SELECT * FROM bars LIMIT 10"
    assert disposed["value"] is True


def test_db_source_rejects_unsafe_table_and_bad_limit() -> None:
    with pytest.raises(ProviderError, match="SQL 标识符"):
        load_bars_from_source(
            SourceSpec(
                name="warehouse",
                kind="db",
                options={"dsn": "postgresql://u:p@h/db", "table": "bars; DROP TABLE x"},
            )
        )
    with pytest.raises(ProviderError, match="limit"):
        load_bars_from_source(
            SourceSpec(
                name="warehouse",
                kind="db",
                options={"dsn": "postgresql://u:p@h/db", "table": "bars", "limit": 0},
            )
        )


def test_tushare_source_maps_columns_and_units(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, str, str]] = []

    class FakePro:
        def daily(self, ts_code: str, start_date: str, end_date: str) -> pd.DataFrame:
            calls.append((ts_code, start_date, end_date))
            return pd.DataFrame(
                {
                    "ts_code": [ts_code],
                    "trade_date": ["20200102"],
                    "open": [10.0],
                    "high": [11.0],
                    "low": [9.0],
                    "close": [10.5],
                    "vol": [100.0],
                    "amount": [1050.0],
                }
            )

    fake_tushare = types.ModuleType("tushare")
    fake_tushare.pro_api = lambda token: FakePro()
    monkeypatch.setitem(sys.modules, "tushare", fake_tushare)
    monkeypatch.setenv("TUSHARE_TOKEN", "secret-token")

    spec = SourceSpec(
        name="ts",
        kind="tushare",
        options={
            "symbols": ["000001.SZ"],
            "start": "20200101",
            "end": "20200131",
            "token_env": "TUSHARE_TOKEN",
        },
        volume_unit="lots",
        amount_unit="k_CNY",
    )
    frame = load_bars_from_source(spec)
    assert calls == [("000001.SZ", "20200101", "20200131")]
    assert frame["volume"].iloc[0] == 100.0 * 100
    assert frame["amount"].iloc[0] == 1050.0 * 1000
    assert str(frame["date"].iloc[0]) == "2020-01-02 00:00:00"


def test_tushare_requires_token_and_unadjusted_prices(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TUSHARE_TOKEN", raising=False)
    spec = SourceSpec(
        name="ts",
        kind="tushare",
        options={"symbols": ["000001.SZ"], "start": "20200101", "end": "20200131"},
        volume_unit="lots",
        amount_unit="k_CNY",
    )
    with pytest.raises(ProviderError, match="TUSHARE_TOKEN"):
        load_bars_from_source(spec)

    adjusted = SourceSpec(
        name="ts",
        kind="tushare",
        options={"symbols": ["000001.SZ"], "start": "20200101", "end": "20200131"},
        volume_unit="lots",
        amount_unit="k_CNY",
        price_adjustment="forward",
    )
    with pytest.raises(ProviderError, match="不复权"):
        load_bars_from_source(adjusted)


def test_akshare_source_maps_columns_and_adjust(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def stock_zh_a_hist(
        symbol: str, period: str, start_date: str, end_date: str, adjust: str
    ) -> pd.DataFrame:
        calls.append(adjust)
        return pd.DataFrame(
            {
                "日期": ["2020-01-02"],
                "股票代码": [symbol],
                "开盘": [10.0],
                "收盘": [10.5],
                "最高": [11.0],
                "最低": [9.0],
                "成交量": [100.0],
                "成交额": [1050000.0],
            }
        )

    fake_akshare = types.ModuleType("akshare")
    fake_akshare.stock_zh_a_hist = stock_zh_a_hist
    monkeypatch.setitem(sys.modules, "akshare", fake_akshare)

    spec = SourceSpec(
        name="ak",
        kind="akshare",
        options={"symbols": ["000001"], "start": "20200101", "end": "20200131"},
        volume_unit="lots",
        amount_unit="CNY",
        price_adjustment="forward",
    )
    frame = load_bars_from_source(spec)
    assert calls == ["qfq"]
    assert frame["volume"].iloc[0] == 100.0 * 100
    assert frame["amount"].iloc[0] == 1050000.0


def test_provider_errors_for_missing_columns_and_empty_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_akshare = types.ModuleType("akshare")
    fake_akshare.stock_zh_a_hist = lambda **kwargs: pd.DataFrame({"日期": ["2020-01-02"]})
    monkeypatch.setitem(sys.modules, "akshare", fake_akshare)
    spec = SourceSpec(
        name="ak",
        kind="akshare",
        options={"symbols": ["000001"], "start": "20200101", "end": "20200131"},
        volume_unit="lots",
        amount_unit="CNY",
    )
    with pytest.raises(ProviderError, match="缺少列"):
        load_bars_from_source(spec)

    fake_akshare.stock_zh_a_hist = lambda **kwargs: pd.DataFrame()
    with pytest.raises(ProviderError, match="未返回任何行情"):
        load_bars_from_source(spec)

    fake_akshare.stock_zh_a_hist = lambda **kwargs: None
    with pytest.raises(ProviderError, match="未返回任何行情"):
        load_bars_from_source(spec)


def test_missing_optional_dependency_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(name: str) -> object:
        raise ImportError(name)

    monkeypatch.setattr(providers.importlib, "import_module", boom)
    monkeypatch.setenv("TUSHARE_TOKEN", "token")
    spec = SourceSpec(
        name="ts",
        kind="tushare",
        options={"symbols": ["000001.SZ"], "start": "20200101", "end": "20200131"},
        volume_unit="lots",
        amount_unit="k_CNY",
    )
    with pytest.raises(ProviderError, match="connectors"):
        load_bars_from_source(spec)


def test_provider_requires_symbols() -> None:
    spec = SourceSpec(
        name="ak",
        kind="akshare",
        options={"symbols": [], "start": "20200101", "end": "20200131"},
        volume_unit="lots",
        amount_unit="CNY",
    )
    with pytest.raises(ProviderError, match="缺少 symbols"):
        load_bars_from_source(spec)

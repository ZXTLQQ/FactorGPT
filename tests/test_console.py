from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import factorgpt.console as console_module
from factorgpt.console import Console, _tokenize


def _console(tmp_path: Path) -> Console:
    return Console(provenance_path=tmp_path / "provenance.jsonl")


def _bars_csv(tmp_path: Path) -> Path:
    bars = tmp_path / "bars.csv"
    bars.write_text(
        "date,symbol,open,high,low,close,volume,amount\n"
        "2020-01-02,000001.SZ,10,11,9,10.5,1000,10500\n"
        "2020-01-03,000001.SZ,10.5,11.5,10,11,1200,13200\n",
        encoding="utf-8",
    )
    return bars


def test_tokenize_keeps_windows_backslashes_and_quotes() -> None:
    assert _tokenize(r"data add-file local C:\tmp\bars.csv") == [
        "data",
        "add-file",
        "local",
        r"C:\tmp\bars.csv",
    ]
    assert _tokenize('ai chat "hello world"') == ["ai", "chat", "hello world"]
    with pytest.raises(ValueError, match="引号未闭合"):
        _tokenize('ai chat "unclosed')


def test_register_inspect_and_export_file_source(tmp_path: Path) -> None:
    console = _console(tmp_path)
    bars = _bars_csv(tmp_path)
    assert "已注册数据源" in console.execute(f"data add-file local {bars}")
    assert "local" in console.execute("data list")

    inspected = console.execute("data inspect local")
    assert "行数 2" in inspected
    assert "标的数 1" in inspected

    target = tmp_path / "out.parquet"
    exported = console.execute(f"data export local {target}")
    assert "已导出 2 行" in exported
    assert target.is_file()


def test_missing_file_and_unknown_source_are_reported(tmp_path: Path) -> None:
    console = _console(tmp_path)
    assert "文件不存在" in console.execute(f"data add-file local {tmp_path / 'nope.csv'}")
    assert "未找到数据源" in console.execute("data inspect ghost")
    assert "未找到数据源" in console.execute(f"data export ghost {tmp_path / 'x.parquet'}")
    assert "尚未注册任何数据源" in console.execute("data list")


def test_registration_failures_and_parse_errors(tmp_path: Path) -> None:
    console = _console(tmp_path)
    bars = _bars_csv(tmp_path)
    assert "注册失败" in console.execute(f"data add-file 'bad name' {bars}")
    assert "参数错误" in console.execute("data add-file only-name")
    assert "未知命令" in console.execute("bogus")
    assert console.execute("") == ""


def test_secrets_are_not_printed(tmp_path: Path) -> None:
    console = _console(tmp_path)
    console.execute(
        "data add-db warehouse --dsn postgresql+psycopg://user:supersecret@localhost:5432/db "
        "--table bars"
    )
    console.execute(
        "data add-tushare ts --symbols 000001.SZ --start 20200101 --end 20201231 "
        "--token-env MY_TOKEN"
    )
    listing = console.execute("data list")
    assert "supersecret" not in listing
    assert "postgresql+psycopg://localhost:5432/db" in listing
    assert "MY_TOKEN" in listing
    assert console.sources["ts"].options.get("token") is None


def test_ai_status_and_setters(tmp_path: Path) -> None:
    console = _console(tmp_path)
    status = console.execute("ai status")
    assert "未设置" in status
    assert "不能执行代码" not in status
    assert "已设置模型" in console.execute("ai model llama3")
    assert "已设置 endpoint" in console.execute("ai endpoint http://localhost:1234/v1")
    assert "已设置 API key" in console.execute("ai key-env LOCAL_KEY")
    assert console.ai_model == "llama3"
    assert console.ai_base_url == "http://localhost:1234/v1"
    assert console.ai_api_key_env == "LOCAL_KEY"
    assert console.execute("ai") == console._ai_status()


def test_ai_chat_requires_model_then_uses_client(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    console = _console(tmp_path)
    assert "未设置模型" in console.execute("ai chat hello")

    captured: dict[str, Any] = {}

    class FakeClient:
        def __init__(self, **kwargs: Any) -> None:
            captured.update(kwargs)

        def complete(self, *, system: str, user: str) -> str:
            captured["system"] = system
            captured["user"] = user
            return f"echo:{user}"

    monkeypatch.setattr(console_module, "OpenAICompatibleClient", FakeClient)
    console.execute("ai model llama3")
    assert console.execute("ai chat 你好 世界") == "echo:你好 世界"
    assert "cannot execute code" in captured["system"]
    assert captured["model"] == "llama3"


def test_ai_chat_reports_client_errors(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    console = _console(tmp_path)
    console.execute("ai model llama3")

    class FailingClient:
        def __init__(self, **kwargs: Any) -> None:
            pass

        def complete(self, *, system: str, user: str) -> str:
            raise console_module.LLMUnavailable("boom")

    monkeypatch.setattr(console_module, "OpenAICompatibleClient", FailingClient)
    assert "AI 调用失败" in console.execute("ai chat hi")


def test_ai_context_and_ask(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    console = _console(tmp_path)
    assert "请先执行 ai context" in console.execute("ai ask a question")

    context_result = console.execute(
        "ai context --search-start 2021-01-01 --search-end 2024-12-31 "
        "--knowledge-cutoff 2024-12-31 --train-start 2020-01-01 --train-end 2024-12-31"
    )
    assert context_result == "已设置研究上下文。"
    assert console.context is not None
    assert console.knowledge_cutoff == "2024-12-31"

    console.execute("ai model llama3")

    captured: dict[str, Any] = {}

    class FakeProposal:
        def to_dict(self) -> dict[str, str]:
            return {"hypothesis": "demo"}

    class FakeCopilot:
        def __init__(self, client: object, **kwargs: Any) -> None:
            captured.update(kwargs)

        def propose(self, context: object, question: str) -> FakeProposal:
            return FakeProposal()

    monkeypatch.setattr(console_module, "ResearchCopilot", FakeCopilot)
    answer = console.execute("ai ask low turnover")
    assert json.loads(answer) == {"hypothesis": "demo"}
    assert captured["knowledge_cutoff"] == "2024-12-31"
    assert captured["prompt_version"] == console.prompt_version


def test_ai_ask_without_question_and_bad_context(tmp_path: Path) -> None:
    console = _console(tmp_path)
    assert "用法: ai ask" in console.execute("ai ask")
    assert "用法: ai chat" in console.execute("ai chat")
    bad = console.execute(
        "ai context --search-start not-a-date --search-end 2024-12-31 "
        "--knowledge-cutoff 2024-12-31 --train-start 2020-01-01 --train-end 2024-12-31"
    )
    assert "研究上下文无效" in bad
    assert console.context is None
    bad_cutoff = console.execute(
        "ai context --search-start 2021-01-01 --search-end 2024-12-31 "
        "--knowledge-cutoff 20241231 --train-start 2020-01-01 --train-end 2024-12-31"
    )
    assert "knowledge_cutoff 必须是 YYYY-MM-DD" in bad_cutoff


def test_help_status_and_quit(tmp_path: Path) -> None:
    console = _console(tmp_path)
    assert "data add-file" in console.execute("help")
    assert "已注册数据源: 0" in console.execute("status")
    assert console.execute("quit") == "已退出操作台。"
    assert console._exit is True


def test_run_loop_reads_until_quit(tmp_path: Path) -> None:
    console = _console(tmp_path)
    lines = iter(["help", "quit"])
    outputs: list[str] = []
    console.run(input_fn=lambda prompt: next(lines), output_fn=outputs.append)
    assert any("可用命令" in text for text in outputs)
    assert outputs[-1] == "已退出操作台。"


def test_run_loop_stops_on_eof(tmp_path: Path) -> None:
    console = _console(tmp_path)
    outputs: list[str] = []

    def raise_eof(prompt: str) -> str:
        raise EOFError

    console.run(input_fn=raise_eof, output_fn=outputs.append)
    assert outputs[-1] == ""


def test_run_loop_stops_on_interrupt(tmp_path: Path) -> None:
    console = _console(tmp_path)
    outputs: list[str] = []

    def raise_interrupt(prompt: str) -> str:
        raise KeyboardInterrupt

    console.run(input_fn=raise_interrupt, output_fn=outputs.append)
    assert outputs[-1] == ""

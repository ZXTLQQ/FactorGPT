"""交互式终端操作台：注册数据源、查看数据、与本地 AI 对话。

安全边界：AI 只能解释和提出受约束的因子提案，不能执行代码、SQL 或下单；
凭证（数据库口令、Tushare token、LLM key）不会出现在终端输出中。
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from .data.providers import ProviderError, SourceSpec, load_bars_from_source, redact_dsn
from .llm import (
    LLMResponseError,
    LLMUnavailable,
    OpenAICompatibleClient,
    ProvenanceLogger,
    ResearchContext,
    ResearchCopilot,
)

_BANNER = (
    "FactorGPT 终端操作台\n"
    "输入 help 查看命令，quit 退出。\n"
    "提示：AI 仅用于解释与因子提案，不能执行代码、SQL 或下单。"
)
_HELP = """可用命令：
  help
  status
  data add-file <name> <path> [--volume-unit ...] [--amount-unit ...] [--price-adjustment ...]
  data add-db <name> --dsn <dsn> --table <table> [--limit N] [单位/复权选项]
  data add-tushare <name> --symbols <csv> --start YYYYMMDD --end YYYYMMDD [--token-env NAME]
  data add-akshare <name> --symbols <csv> --start YYYYMMDD --end YYYYMMDD [--adjust none|forward|backward]
  data list
  data inspect <name>
  data export <name> <path.parquet>
  ai status
  ai model <name>
  ai endpoint <url>
  ai key-env <name>
  ai context --search-start ... --search-end ... --knowledge-cutoff ... --train-start ... --train-end ...
  ai chat <message>
  ai ask <question>
  quit
"""
_AI_SYSTEM_PROMPT = (
    "You are a FactorGPT research assistant running inside a local terminal console. "
    "Answer questions about the user's data, factors and research workflow. "
    "You cannot execute code, run SQL, place orders or modify files. "
    "Be concise, state uncertainty explicitly, and never present synthetic results "
    "as investment performance."
)


def _tokenize(line: str) -> list[str]:
    """按空白切分并支持引号，但不把反斜杠当转义符（兼容 Windows 路径）。"""

    tokens: list[str] = []
    current: list[str] = []
    quote: str | None = None
    for char in line:
        if quote is not None:
            if char == quote:
                quote = None
            else:
                current.append(char)
        elif char in "\"'":
            quote = char
        elif char.isspace():
            if current:
                tokens.append("".join(current))
                current = []
        else:
            current.append(char)
    if quote is not None:
        raise ValueError("引号未闭合")
    if current:
        tokens.append("".join(current))
    return tokens


def _iso_day(value: str, name: str) -> str:
    """严格校验 YYYY-MM-DD，避免把非法 cutoff 留到提案阶段才报错。"""

    try:
        parsed = date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"{name} 必须是 YYYY-MM-DD") from exc
    if parsed.isoformat() != value:
        raise ValueError(f"{name} 必须是 YYYY-MM-DD")
    return value


def _split_symbols(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def _add_unit_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--volume-unit", default="shares", choices=["shares", "lots"])
    parser.add_argument("--amount-unit", default="CNY", choices=["CNY", "k_CNY"])
    parser.add_argument(
        "--price-adjustment", default="none", choices=["none", "forward", "backward"]
    )
    parser.add_argument(
        "--vwap-adjustment", default="none", choices=["none", "forward", "backward"]
    )


def _parse(parser: argparse.ArgumentParser, argv: list[str]) -> tuple[Any, str | None]:
    out, err = io.StringIO(), io.StringIO()
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            return parser.parse_args(argv), None
    except SystemExit:
        text = (out.getvalue() + err.getvalue()).strip()
        return None, f"参数错误: {text}" if text else "参数错误"


def _build_data_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="data")
    sub = parser.add_subparsers(dest="action", required=True)

    add_file = sub.add_parser("add-file")
    add_file.add_argument("name")
    add_file.add_argument("path")
    _add_unit_options(add_file)

    add_db = sub.add_parser("add-db")
    add_db.add_argument("name")
    add_db.add_argument("--dsn", required=True)
    add_db.add_argument("--table", required=True)
    add_db.add_argument("--limit", type=int)
    _add_unit_options(add_db)

    add_tushare = sub.add_parser("add-tushare")
    add_tushare.add_argument("name")
    add_tushare.add_argument("--symbols", required=True)
    add_tushare.add_argument("--start", required=True)
    add_tushare.add_argument("--end", required=True)
    add_tushare.add_argument("--token-env", default="TUSHARE_TOKEN")

    add_akshare = sub.add_parser("add-akshare")
    add_akshare.add_argument("name")
    add_akshare.add_argument("--symbols", required=True)
    add_akshare.add_argument("--start", required=True)
    add_akshare.add_argument("--end", required=True)
    add_akshare.add_argument("--adjust", default="none", choices=["none", "forward", "backward"])

    sub.add_parser("list")

    inspect = sub.add_parser("inspect")
    inspect.add_argument("name")

    export = sub.add_parser("export")
    export.add_argument("name")
    export.add_argument("path")
    return parser


def _build_ai_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ai")
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("status")

    model = sub.add_parser("model")
    model.add_argument("name")

    endpoint = sub.add_parser("endpoint")
    endpoint.add_argument("url")

    key_env = sub.add_parser("key-env")
    key_env.add_argument("name")

    context = sub.add_parser("context")
    for option in (
        "--search-start",
        "--search-end",
        "--knowledge-cutoff",
        "--train-start",
        "--train-end",
    ):
        context.add_argument(option, required=True)
    return parser


@dataclass
class Console:
    ai_base_url: str = "http://localhost:11434/v1"
    ai_model: str = ""
    ai_provider: str = "local"
    ai_api_key_env: str = "OPENAI_API_KEY"
    prompt_version: str = "research-v2"
    provenance_path: Path = Path("runs/llm_provenance.jsonl")

    def __post_init__(self) -> None:
        self.sources: dict[str, SourceSpec] = {}
        self.context: ResearchContext | None = None
        self.knowledge_cutoff: str = ""
        self._exit = False
        self._data_parser = _build_data_parser()
        self._ai_parser = _build_ai_parser()

    def run(
        self,
        input_fn: Callable[[str], str] = input,
        output_fn: Callable[[str], None] = print,
    ) -> int:
        output_fn(_BANNER)
        while not self._exit:
            try:
                line = input_fn("factorgpt> ")
            except (EOFError, KeyboardInterrupt):
                output_fn("")
                break
            output_fn(self.execute(line))
        return 0

    def execute(self, line: str) -> str:
        try:
            parts = _tokenize(line)
        except ValueError as exc:
            return f"解析失败: {exc}"
        if not parts:
            return ""
        command, rest = parts[0], parts[1:]
        if command in {"quit", "exit"}:
            self._exit = True
            return "已退出操作台。"
        if command == "help":
            return _HELP
        if command == "status":
            return self._status()
        if command == "data":
            return self._data(rest)
        if command == "ai":
            return self._ai(rest)
        return f"未知命令: {command}（输入 help 查看可用命令）"

    def _status(self) -> str:
        lines = [f"已注册数据源: {len(self.sources)}"]
        lines.extend(f"  - {self._describe(spec)}" for spec in self.sources.values())
        lines.append(self._ai_status())
        return "\n".join(lines)

    def _describe(self, spec: SourceSpec) -> str:
        units = f"units={spec.volume_unit}/{spec.amount_unit} adjust={spec.price_adjustment}"
        if spec.kind == "file":
            return f"{spec.name} [file] {spec.options.get('path')} {units}"
        if spec.kind == "db":
            table = spec.options.get("table")
            return f"{spec.name} [db] {redact_dsn(str(spec.options.get('dsn', '')))} 表 {table} {units}"
        symbols = spec.options.get("symbols", [])
        span = f"{spec.options.get('start')}~{spec.options.get('end')}"
        if spec.kind == "tushare":
            env = spec.options.get("token_env", "TUSHARE_TOKEN")
            return f"{spec.name} [tushare] {len(symbols)} 个标的 {span} token环境变量={env} {units}"
        return f"{spec.name} [akshare] {len(symbols)} 个标的 {span} {units}"

    def _data(self, rest: list[str]) -> str:
        args, error = _parse(self._data_parser, rest)
        if error is not None:
            return error
        action = args.action
        if action == "list":
            if not self.sources:
                return "尚未注册任何数据源。"
            return "\n".join(self._describe(spec) for spec in self.sources.values())
        if action in {"add-file", "add-db", "add-tushare", "add-akshare"}:
            return self._register(args)
        if action == "inspect":
            return self._inspect(args.name)
        return self._export(args.name, args.path)

    def _register(self, args: argparse.Namespace) -> str:
        try:
            if args.action == "add-file":
                path = Path(args.path).expanduser()
                if not path.is_file():
                    return f"文件不存在: {path}"
                spec = SourceSpec(
                    name=args.name,
                    kind="file",
                    options={"path": str(path)},
                    volume_unit=args.volume_unit,
                    amount_unit=args.amount_unit,
                    price_adjustment=args.price_adjustment,
                    vwap_adjustment=args.vwap_adjustment,
                )
            elif args.action == "add-db":
                spec = SourceSpec(
                    name=args.name,
                    kind="db",
                    options={"dsn": args.dsn, "table": args.table, "limit": args.limit},
                    volume_unit=args.volume_unit,
                    amount_unit=args.amount_unit,
                    price_adjustment=args.price_adjustment,
                    vwap_adjustment=args.vwap_adjustment,
                )
            elif args.action == "add-tushare":
                spec = SourceSpec(
                    name=args.name,
                    kind="tushare",
                    options={
                        "symbols": _split_symbols(args.symbols),
                        "start": args.start,
                        "end": args.end,
                        "token_env": args.token_env,
                    },
                    volume_unit="lots",
                    amount_unit="k_CNY",
                    price_adjustment="none",
                )
            else:
                spec = SourceSpec(
                    name=args.name,
                    kind="akshare",
                    options={
                        "symbols": _split_symbols(args.symbols),
                        "start": args.start,
                        "end": args.end,
                    },
                    volume_unit="lots",
                    amount_unit="CNY",
                    price_adjustment=args.adjust,
                )
        except ProviderError as exc:
            return f"注册失败: {exc}"
        self.sources[spec.name] = spec
        return f"已注册数据源: {self._describe(spec)}"

    def _require(self, name: str) -> SourceSpec | None:
        spec = self.sources.get(name)
        if spec is None:
            return None
        return spec

    def _inspect(self, name: str) -> str:
        spec = self._require(name)
        if spec is None:
            return f"未找到数据源: {name}"
        try:
            frame = load_bars_from_source(spec)
        except (ProviderError, ValueError, OSError) as exc:
            return f"加载失败: {exc}"
        lines = [f"行数 {len(frame)}，列 {list(frame.columns)}"]
        if len(frame) and "date" in frame:
            lines.append(f"日期区间 {frame['date'].min()} → {frame['date'].max()}")
        if "symbol" in frame:
            lines.append(f"标的数 {frame['symbol'].nunique()}")
        lines.append(frame.head(5).to_string(index=False))
        return "\n".join(lines)

    def _export(self, name: str, path: str) -> str:
        spec = self._require(name)
        if spec is None:
            return f"未找到数据源: {name}"
        try:
            frame = load_bars_from_source(spec)
        except (ProviderError, ValueError, OSError) as exc:
            return f"加载失败: {exc}"
        target = Path(path).expanduser()
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            frame.to_parquet(target, index=False)
        except OSError as exc:
            return f"导出失败: {exc}"
        return (
            f"已导出 {len(frame)} 行到 {target}\n"
            "可在实验配置中用 data.source: files 引用该 parquet 文件。"
        )

    def _ai_status(self) -> str:
        key_present = bool(os.getenv(self.ai_api_key_env, "").strip())
        return "\n".join(
            [
                "AI 配置:",
                f"  endpoint   : {self.ai_base_url}",
                f"  model      : {self.ai_model or '(未设置)'}",
                f"  provider   : {self.ai_provider}",
                f"  api key    : {self.ai_api_key_env} ({'已设置' if key_present else '未设置'})",
                f"  prompt ver : {self.prompt_version}",
                f"  cutoff     : {self.knowledge_cutoff or '(未设置)'}",
                f"  provenance : {self.provenance_path}",
                f"  context    : {'已设置' if self.context is not None else '未设置'}",
            ]
        )

    def _client(self) -> tuple[OpenAICompatibleClient | None, str | None]:
        if not self.ai_model:
            return None, "未设置模型，请先执行: ai model <模型名>"
        try:
            client = OpenAICompatibleClient(
                base_url=self.ai_base_url,
                model=self.ai_model,
                provider=self.ai_provider,
                api_key_env=self.ai_api_key_env,
                provenance=ProvenanceLogger(self.provenance_path),
            )
        except ValueError as exc:
            return None, f"AI 配置无效: {exc}"
        return client, None

    def _ai(self, rest: list[str]) -> str:
        if not rest:
            return self._ai_status()
        if rest[0] == "chat":
            message = " ".join(rest[1:]).strip()
            if not message:
                return "用法: ai chat <消息>"
            return self._chat(message)
        if rest[0] == "ask":
            question = " ".join(rest[1:]).strip()
            if not question:
                return "用法: ai ask <问题>"
            return self._ask(question)
        args, error = _parse(self._ai_parser, rest)
        if error is not None:
            return error
        if args.action == "status":
            return self._ai_status()
        if args.action == "model":
            self.ai_model = args.name
            return f"已设置模型: {self.ai_model}"
        if args.action == "endpoint":
            self.ai_base_url = args.url
            return f"已设置 endpoint: {self.ai_base_url}"
        if args.action == "key-env":
            self.ai_api_key_env = args.name
            return f"已设置 API key 环境变量: {self.ai_api_key_env}"
        try:
            cutoff = _iso_day(args.knowledge_cutoff, "knowledge_cutoff")
            self.context = ResearchContext(
                search_start=args.search_start,
                search_end=args.search_end,
                train_start=args.train_start,
                train_end=args.train_end,
                payload={"notes": "FactorGPT console session; hypothesis generation only."},
            )
        except ValueError as exc:
            return f"研究上下文无效: {exc}"
        self.knowledge_cutoff = cutoff
        return "已设置研究上下文。"

    def _chat(self, message: str) -> str:
        client, error = self._client()
        if client is None:
            return error or "AI 不可用"
        try:
            return client.complete(system=_AI_SYSTEM_PROMPT, user=message)
        except (LLMUnavailable, LLMResponseError, ValueError) as exc:
            return f"AI 调用失败: {exc}"

    def _ask(self, question: str) -> str:
        if self.context is None:
            return "请先执行 ai context 设置研究上下文（需要 5 个日期参数）。"
        client, error = self._client()
        if client is None:
            return error or "AI 不可用"
        try:
            proposal = ResearchCopilot(
                client,
                prompt_version=self.prompt_version,
                knowledge_cutoff=self.knowledge_cutoff,
            ).propose(self.context, question)
        except (LLMUnavailable, LLMResponseError, ValueError, TypeError) as exc:
            return f"AI 提案失败: {exc}"
        return json.dumps(proposal.to_dict(), ensure_ascii=False, indent=2)


__all__ = ["Console"]

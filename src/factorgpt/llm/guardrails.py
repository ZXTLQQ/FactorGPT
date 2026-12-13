"""研究 prompt 的时间边界、防泄漏与因子白名单防线。"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from dataclasses import dataclass, field, fields
from datetime import date, datetime
from typing import Any

from .schemas import (
    ALLOWED_FIELDS,
    ALLOWED_OPERATORS,
    FactorProposal,
)


class ContextLeakageError(ValueError):
    """上下文中出现评估期信息、越界日期或不允许的键。"""


_ROOT_KEYS = frozenset(
    {
        "bibliography",
        "feature_summary",
        "features",
        "label_summary",
        "labels",
        "metrics",
        "notes",
        "training_metrics",
    }
)
_TRAIN_ROOTS = frozenset(
    {"feature_summary", "features", "label_summary", "labels", "metrics", "training_metrics"}
)
_FORBIDDEN_KEYS = frozenset(
    {
        "eval",
        "evaluation",
        "future",
        "holdout",
        "oos",
        "out_of_sample",
        "test",
        "validation",
        "val",
        "confirm",
        "confirmation",
        "sample_b",
    }
)
_DATE_PATTERNS = (
    re.compile(r"(?<!\d)(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})(?!\d)"),
    re.compile(r"(?<!\d)(\d{4})(\d{2})(\d{2})(?!\d)"),
    re.compile(r"(\d{4})年(\d{1,2})月(\d{1,2})日"),
)
_ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\ufeff"), None)


def _day(value: Any, name: str) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        try:
            parsed = date.fromisoformat(value)
        except ValueError as exc:
            raise ContextLeakageError(f"{name} 必须是 YYYY-MM-DD") from exc
        if parsed.isoformat() != value:
            raise ContextLeakageError(f"{name} 必须是 YYYY-MM-DD")
        return parsed
    raise ContextLeakageError(f"{name} 必须是 YYYY-MM-DD")


def _normalized_key(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value).translate(_ZERO_WIDTH)
    return re.sub(r"[^a-z0-9]+", "_", normalized.lower()).strip("_")


def _forbidden_key(value: str) -> bool:
    normalized = _normalized_key(value)
    tokens = set(normalized.split("_"))
    return normalized in _FORBIDDEN_KEYS or bool(tokens & _FORBIDDEN_KEYS)


def _check_dates(
    text: str,
    *,
    allowed_ranges: tuple[tuple[date, date], ...],
    location: str,
) -> None:
    normalized = unicodedata.normalize("NFKC", text).translate(_ZERO_WIDTH)
    for pattern in _DATE_PATTERNS:
        for match in pattern.finditer(normalized):
            try:
                observed = date(*(int(part) for part in match.groups()))
            except ValueError as exc:
                raise ContextLeakageError(f"{location} 包含非法日期") from exc
            if not any(start <= observed <= end for start, end in allowed_ranges):
                raise ContextLeakageError(f"{location} 的日期 {observed} 越过允许时间边界")


@dataclass(frozen=True)
class ResearchContext:
    """只描述文献检索期和训练期的研究上下文。

    ``features/labels/metrics`` 必须是训练期摘要或行记录，不能包含评估期数据。
    构造 prompt 前会递归扫描键和日期，而不是依赖调用方自觉遵守这一约定。
    """

    search_start: str
    search_end: str
    train_start: str
    train_end: str
    payload: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        search_start = _day(self.search_start, "search_start")
        search_end = _day(self.search_end, "search_end")
        train_start = _day(self.train_start, "train_start")
        train_end = _day(self.train_end, "train_end")
        if search_start > search_end or train_start > train_end:
            raise ContextLeakageError("search/train 的起始日期不能晚于结束日期")
        object.__setattr__(self, "search_start", search_start.isoformat())
        object.__setattr__(self, "search_end", search_end.isoformat())
        object.__setattr__(self, "train_start", train_start.isoformat())
        object.__setattr__(self, "train_end", train_end.isoformat())
        if not isinstance(self.payload, dict):
            raise ContextLeakageError("payload 必须是字典")
        for key in self.payload:
            if not isinstance(key, str) or key not in _ROOT_KEYS:
                raise ContextLeakageError(f"payload 根键不在研究白名单: {key!r}")
            if _forbidden_key(key):
                raise ContextLeakageError(f"payload 含评估期键: {key!r}")

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> ResearchContext:
        """严格构造上下文，因此 evaluation_start/end 等字段会被拒绝。"""

        if not isinstance(value, dict):
            raise ContextLeakageError("ResearchContext 必须是字典")
        expected = {item.name for item in fields(cls)}
        if set(value) != expected:
            raise ContextLeakageError("ResearchContext 只能包含 search/train 范围和 payload")
        return cls(**value)

    def validate(self) -> None:
        """递归验证所有键、值和日期边界。"""

        search_range = (
            (_day(self.search_start, "search_start"), _day(self.search_end, "search_end")),
        )
        train_range = ((_day(self.train_start, "train_start"), _day(self.train_end, "train_end")),)
        both_ranges = search_range + train_range
        for root_key, value in self.payload.items():
            if root_key in _TRAIN_ROOTS:
                ranges = train_range
            elif root_key == "bibliography":
                ranges = search_range
            else:
                ranges = both_ranges
            _scan_value(value, allowed_ranges=ranges, location=root_key)

    def prompt_payload(self) -> dict[str, Any]:
        """在验证后返回可 JSON 序列化的安全上下文。"""

        self.validate()
        return {
            "search_range": {"start": self.search_start, "end": self.search_end},
            "train_range": {"start": self.train_start, "end": self.train_end},
            "payload": self.payload,
        }


def _scan_value(
    value: Any,
    *,
    allowed_ranges: tuple[tuple[date, date], ...],
    location: str,
) -> None:
    if isinstance(value, dict):
        for key, nested in value.items():
            if not isinstance(key, str):
                raise ContextLeakageError(f"{location} 的键必须是字符串")
            if _forbidden_key(key):
                raise ContextLeakageError(f"{location}.{key} 涉及评估期或未来信息")
            _check_dates(key, allowed_ranges=allowed_ranges, location=f"{location}.{key}")
            _scan_value(
                nested,
                allowed_ranges=allowed_ranges,
                location=f"{location}.{key}",
            )
        return
    if isinstance(value, (list, tuple)):
        for position, nested in enumerate(value):
            _scan_value(
                nested,
                allowed_ranges=allowed_ranges,
                location=f"{location}[{position}]",
            )
        return
    if isinstance(value, datetime):
        value = value.date()
    if isinstance(value, date):
        if not any(start <= value <= end for start, end in allowed_ranges):
            raise ContextLeakageError(f"{location} 的日期 {value} 越过允许时间边界")
        return
    if isinstance(value, str):
        _check_dates(value, allowed_ranges=allowed_ranges, location=location)
        return
    if isinstance(value, float) and not math.isfinite(value):
        raise ContextLeakageError(f"{location} 含 NaN 或无穷值")
    if value is not None and not isinstance(value, (str, int, float, bool)):
        raise ContextLeakageError(f"{location} 含不可安全序列化的对象")


def _json_date(value: Any) -> str:
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    raise TypeError(f"无法序列化 {type(value).__name__}")


def build_research_prompt(context: ResearchContext, research_question: str) -> str:
    """验证此高层研究入口的上下文；低层通用 client 不自动提供时间防泄漏保证。"""

    if not isinstance(research_question, str) or not research_question.strip():
        raise ContextLeakageError("research_question 不能为空")
    search_range = (
        (_day(context.search_start, "search_start"), _day(context.search_end, "search_end")),
    )
    train_range = (
        (_day(context.train_start, "train_start"), _day(context.train_end, "train_end")),
    )
    _check_dates(
        research_question,
        allowed_ranges=search_range + train_range,
        location="research_question",
    )
    safe_context = context.prompt_payload()
    instructions = {
        "research_question": research_question.strip(),
        "context": safe_context,
        "allowed_operators": sorted(ALLOWED_OPERATORS),
        "allowed_fields": sorted(ALLOWED_FIELDS),
        "response_contract": {
            "name": "lower_snake_case",
            "operator": "one allowed operator",
            "fields": ["allowed field"],
            "parameters": {"window": "positive integer when needed"},
            "rationale": "research rationale without code",
            "citation": {
                "title": "required",
                "authors": ["required"],
                "year": "integer",
                "source": "required",
                "identifier": "DOI/URL or empty string",
            },
        },
    }
    return json.dumps(
        instructions,
        ensure_ascii=False,
        sort_keys=True,
        allow_nan=False,
        default=_json_date,
    )


_SYSTEM_PROMPT = (
    "你是受限的量化研究副驾。只输出一个完整 FactorProposal JSON 对象，不要使用代码围栏。"
    "只能使用给定 operator/field 白名单，必须给出真实文献 citation 和研究 rationale。"
    "不要输出 Python 或其他可执行代码，不要下单，不要声称访问过训练期之外的数据。"
)


class ResearchCopilot:
    """只能生成并验证因子建议，不具备交易、执行或评估集访问能力。"""

    def __init__(
        self,
        client: Any,
        *,
        prompt_version: str,
        knowledge_cutoff: str,
        allowed_operators: frozenset[str] | set[str] | None = None,
        allowed_fields: frozenset[str] | set[str] | None = None,
    ) -> None:
        if (
            not hasattr(client, "complete")
            or not hasattr(client, "model")
            or not hasattr(client, "provider")
        ):
            raise TypeError("client 必须提供 complete/model/provider")
        if not prompt_version or not knowledge_cutoff:
            raise ValueError("prompt_version 和 knowledge_cutoff 不能为空")
        self.client = client
        self.prompt_version = prompt_version
        self.knowledge_cutoff = knowledge_cutoff
        self.allowed_operators = allowed_operators
        self.allowed_fields = allowed_fields

    def propose(self, context: ResearchContext, research_question: str) -> FactorProposal:
        """构造受限 prompt、严格解析响应，并在交给因子层前再次白名单校验。"""

        prompt = build_research_prompt(context, research_question)
        response = self.client.complete(system=_SYSTEM_PROMPT, user=prompt)
        proposal = FactorProposal.from_llm_json(
            response,
            prompt_version=self.prompt_version,
            model=self.client.model,
            provider=self.client.provider,
            knowledge_cutoff=self.knowledge_cutoff,
        )
        return proposal.validate(
            allowed_operators=self.allowed_operators,
            allowed_fields=self.allowed_fields,
        )


__all__ = [
    "ContextLeakageError",
    "ResearchContext",
    "ResearchCopilot",
    "build_research_prompt",
]

"""不依赖 pydantic 的严格研究建议 Schema 与白名单校验。"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
from dataclasses import dataclass, fields
from datetime import UTC, date, datetime
from typing import Any, Self

ALLOWED_OPERATORS = frozenset(
    {
        "add",
        "correlation",
        "delay",
        "delta",
        "divide",
        "multiply",
        "negate",
        "pct_change",
        "rank",
        "subtract",
        "ts_max",
        "ts_mean",
        "ts_min",
        "ts_rank",
        "ts_std",
        "zscore",
    }
)
ALLOWED_FIELDS = frozenset(
    {
        "amount",
        "close",
        "high",
        "low",
        "market_cap",
        "open",
        "pb",
        "pe",
        "returns",
        "volume",
        "vwap",
    }
)
_OPERATOR_ARITY = {
    "add": 2,
    "correlation": 2,
    "delay": 1,
    "delta": 1,
    "divide": 2,
    "multiply": 2,
    "negate": 1,
    "pct_change": 1,
    "rank": 1,
    "subtract": 2,
    "ts_max": 1,
    "ts_mean": 1,
    "ts_min": 1,
    "ts_rank": 1,
    "ts_std": 1,
    "zscore": 1,
}
_ALLOWED_PARAMETERS = frozenset({"window", "lag", "periods", "min_periods"})
_NAME_PATTERN = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_HASH_PATTERN = re.compile(r"^[0-9a-f]{64}$")
_LLM_KEYS = frozenset({"name", "operator", "fields", "parameters", "rationale", "citation"})


class SchemaValidationError(ValueError):
    """LLM JSON、引用或因子白名单校验失败。"""


def _require_object(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise SchemaValidationError(f"{name} 必须是 JSON 对象")
    return value


def _require_keys(value: dict[str, Any], expected: set[str] | frozenset[str], name: str) -> None:
    if set(value) != set(expected):
        missing = sorted(set(expected) - set(value))
        extra = sorted(set(value) - set(expected))
        raise SchemaValidationError(f"{name} 字段不合法；缺少={missing}，额外={extra}")


def _required_string(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SchemaValidationError(f"{name} 必须是非空字符串")
    return value.strip()


def _created_at(value: Any) -> str:
    text = _required_string(value, "created_at")
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as exc:
        raise SchemaValidationError("created_at 必须是 ISO-8601 时间") from exc
    if parsed.tzinfo is None:
        raise SchemaValidationError("created_at 必须包含时区")
    return text


def _knowledge_cutoff(value: Any) -> str:
    text = _required_string(value, "knowledge_cutoff")
    try:
        parsed = date.fromisoformat(text)
    except ValueError as exc:
        raise SchemaValidationError("knowledge_cutoff 必须是 YYYY-MM-DD") from exc
    if parsed.isoformat() != text:
        raise SchemaValidationError("knowledge_cutoff 必须是 YYYY-MM-DD")
    return text


def _no_duplicate_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise SchemaValidationError(f"JSON 包含重复字段: {key}")
        result[key] = value
    return result


def _invalid_constant(value: str) -> None:
    raise SchemaValidationError(f"JSON 不允许非有限数值: {value}")


def parse_strict_json(text: str) -> Any:
    """解析单个 JSON 值，拒绝代码围栏、额外文本、重复键和 NaN。"""

    if not isinstance(text, str) or not text.strip():
        raise SchemaValidationError("LLM 响应为空或不是字符串")
    try:
        return json.loads(
            text,
            object_pairs_hook=_no_duplicate_object,
            parse_constant=_invalid_constant,
        )
    except json.JSONDecodeError as exc:
        raise SchemaValidationError("LLM 响应不是完整、合法的 JSON") from exc


def _canonical_hash(value: dict[str, Any]) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class BibliographicEvidence:
    """因子建议必须附带的文献或方法来源。"""

    title: str
    authors: tuple[str, ...]
    year: int
    source: str
    identifier: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "title", _required_string(self.title, "citation.title"))
        object.__setattr__(self, "source", _required_string(self.source, "citation.source"))
        if not isinstance(self.authors, tuple):
            object.__setattr__(self, "authors", tuple(self.authors))
        if not self.authors:
            raise SchemaValidationError("citation.authors 不能为空")
        object.__setattr__(
            self,
            "authors",
            tuple(_required_string(author, "citation.authors") for author in self.authors),
        )
        if (
            isinstance(self.year, bool)
            or not isinstance(self.year, int)
            or not 0 < self.year < 10000
        ):
            raise SchemaValidationError("citation.year 必须是合法整数年份")
        if not isinstance(self.identifier, str):
            raise SchemaValidationError("citation.identifier 必须是字符串")

    def to_dict(self) -> dict[str, Any]:
        """转换为严格 JSON 字典。"""

        return {
            "title": self.title,
            "authors": list(self.authors),
            "year": self.year,
            "source": self.source,
            "identifier": self.identifier,
        }

    @classmethod
    def from_dict(cls, value: Any) -> Self:
        """严格解析引用；缺失 citation 会在此之前被明确拒绝。"""

        payload = _require_object(value, "citation")
        expected = {field.name for field in fields(cls)}
        _require_keys(payload, expected, "citation")
        if not isinstance(payload["authors"], list) or not all(
            isinstance(author, str) for author in payload["authors"]
        ):
            raise SchemaValidationError("citation.authors 必须是字符串数组")
        authors = tuple(payload["authors"])
        return cls(
            title=payload["title"],
            authors=authors,
            year=payload["year"],
            source=payload["source"],
            identifier=payload["identifier"],
        )


@dataclass(frozen=True)
class FactorProposal:
    """只能由白名单 operator/field 组成的可审计因子建议。"""

    name: str
    operator: str
    fields: tuple[str, ...]
    parameters: dict[str, int]
    rationale: str
    citation: BibliographicEvidence
    prompt_version: str
    model: str
    provider: str
    created_at: str
    knowledge_cutoff: str
    proposal_hash: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _required_string(self.name, "name"))
        if not _NAME_PATTERN.fullmatch(self.name):
            raise SchemaValidationError("name 必须是小写 snake_case，且不超过 64 字符")
        if self.operator not in ALLOWED_OPERATORS:
            raise SchemaValidationError(f"operator 不在白名单: {self.operator!r}")
        if not isinstance(self.fields, tuple):
            object.__setattr__(self, "fields", tuple(self.fields))
        if len(self.fields) != _OPERATOR_ARITY[self.operator]:
            raise SchemaValidationError(f"operator {self.operator} 的 fields 数量不正确")
        unknown_fields = [field for field in self.fields if field not in ALLOWED_FIELDS]
        if unknown_fields:
            raise SchemaValidationError(f"fields 不在白名单: {unknown_fields}")
        if not isinstance(self.parameters, dict) or not set(self.parameters) <= _ALLOWED_PARAMETERS:
            raise SchemaValidationError(f"parameters 只能包含 {sorted(_ALLOWED_PARAMETERS)}")
        for key, value in self.parameters.items():
            if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 100000:
                raise SchemaValidationError(f"parameter {key} 必须是 1..100000 的整数")
        object.__setattr__(self, "rationale", _required_string(self.rationale, "rationale"))
        if not isinstance(self.citation, BibliographicEvidence):
            raise SchemaValidationError("缺少合法 citation，因子建议被拒绝")
        object.__setattr__(
            self, "prompt_version", _required_string(self.prompt_version, "prompt_version")
        )
        object.__setattr__(self, "model", _required_string(self.model, "model"))
        object.__setattr__(self, "provider", _required_string(self.provider, "provider"))
        _created_at(self.created_at)
        _knowledge_cutoff(self.knowledge_cutoff)
        if not isinstance(self.proposal_hash, str) or not _HASH_PATTERN.fullmatch(
            self.proposal_hash
        ):
            raise SchemaValidationError("proposal_hash 必须是 64 位小写 SHA-256")
        expected_hash = _canonical_hash(self._unsigned_dict())
        if not hmac.compare_digest(self.proposal_hash, expected_hash):
            raise SchemaValidationError("proposal_hash 与建议内容不匹配")

    def _unsigned_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "operator": self.operator,
            "fields": list(self.fields),
            "parameters": self.parameters,
            "rationale": self.rationale,
            "citation": self.citation.to_dict(),
            "prompt_version": self.prompt_version,
            "model": self.model,
            "provider": self.provider,
            "created_at": self.created_at,
            "knowledge_cutoff": self.knowledge_cutoff,
        }

    @classmethod
    def create(
        cls,
        *,
        name: str,
        operator: str,
        fields: tuple[str, ...] | list[str],
        parameters: dict[str, int] | None,
        rationale: str,
        citation: BibliographicEvidence,
        prompt_version: str,
        model: str,
        provider: str,
        created_at: str,
        knowledge_cutoff: str,
    ) -> Self:
        """由本地计算哈希并创建建议，不信任远端自报的哈希。"""

        unsigned = {
            "name": name,
            "operator": operator,
            "fields": list(fields),
            "parameters": {} if parameters is None else parameters,
            "rationale": rationale,
            "citation": citation.to_dict(),
            "prompt_version": prompt_version,
            "model": model,
            "provider": provider,
            "created_at": created_at,
            "knowledge_cutoff": knowledge_cutoff,
        }
        payload = dict(unsigned)
        payload["fields"] = tuple(fields)
        payload["citation"] = citation
        return cls(**payload, proposal_hash=_canonical_hash(unsigned))

    def validate(
        self,
        *,
        allowed_operators: frozenset[str] | set[str] | None = None,
        allowed_fields: frozenset[str] | set[str] | None = None,
    ) -> Self:
        """应用可选的更窄白名单，通过后返回自身供因子层使用。"""

        operators = ALLOWED_OPERATORS if allowed_operators is None else allowed_operators
        field_names = ALLOWED_FIELDS if allowed_fields is None else allowed_fields
        if self.operator not in operators:
            raise SchemaValidationError(f"operator 未获当前研究上下文授权: {self.operator}")
        if not set(self.fields) <= set(field_names):
            raise SchemaValidationError("建议包含当前研究上下文未授权的 field")
        return self

    def to_dict(self) -> dict[str, Any]:
        """输出完整可审计字典。"""

        return {**self._unsigned_dict(), "proposal_hash": self.proposal_hash}

    def to_json(self) -> str:
        """输出规范 JSON。"""

        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True, allow_nan=False)

    @classmethod
    def from_dict(cls, value: Any) -> Self:
        """严格恢复完整建议并验证哈希。"""

        payload = _require_object(value, "FactorProposal")
        expected = {field.name for field in fields(cls)}
        _require_keys(payload, expected, "FactorProposal")
        if not isinstance(payload["fields"], list) or not all(
            isinstance(item, str) for item in payload["fields"]
        ):
            raise SchemaValidationError("fields 必须是字符串数组")
        return cls(
            name=payload["name"],
            operator=payload["operator"],
            fields=tuple(payload["fields"]),
            parameters=payload["parameters"],
            rationale=payload["rationale"],
            citation=BibliographicEvidence.from_dict(payload["citation"]),
            prompt_version=payload["prompt_version"],
            model=payload["model"],
            provider=payload["provider"],
            created_at=payload["created_at"],
            knowledge_cutoff=payload["knowledge_cutoff"],
            proposal_hash=payload["proposal_hash"],
        )

    @classmethod
    def from_json(cls, text: str) -> Self:
        """从完整、严格 JSON 恢复建议。"""

        return cls.from_dict(parse_strict_json(text))

    @classmethod
    def from_llm_json(
        cls,
        text: str,
        *,
        prompt_version: str,
        model: str,
        provider: str,
        knowledge_cutoff: str,
        created_at: str | None = None,
    ) -> Self:
        """解析 LLM 的研究部分，并由本地附加可信来源元数据与哈希。"""

        payload = _require_object(parse_strict_json(text), "FactorProposal")
        _require_keys(payload, _LLM_KEYS, "FactorProposal")
        if not isinstance(payload["fields"], list) or not all(
            isinstance(item, str) for item in payload["fields"]
        ):
            raise SchemaValidationError("fields 必须是字符串数组")
        citation = BibliographicEvidence.from_dict(payload["citation"])
        return cls.create(
            name=payload["name"],
            operator=payload["operator"],
            fields=tuple(payload["fields"]),
            parameters=payload["parameters"],
            rationale=payload["rationale"],
            citation=citation,
            prompt_version=prompt_version,
            model=model,
            provider=provider,
            created_at=created_at or datetime.now(UTC).isoformat(),
            knowledge_cutoff=knowledge_cutoff,
        )


@dataclass(frozen=True)
class ResearchBrief:
    """含建议及支持文献的严格研究简报。"""

    proposal: FactorProposal
    evidence: tuple[BibliographicEvidence, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.proposal, FactorProposal):
            raise SchemaValidationError("ResearchBrief.proposal 不合法")
        if not isinstance(self.evidence, tuple):
            object.__setattr__(self, "evidence", tuple(self.evidence))
        if not self.evidence or not all(
            isinstance(item, BibliographicEvidence) for item in self.evidence
        ):
            raise SchemaValidationError("ResearchBrief 至少需要一条合法 evidence")
        if self.proposal.citation not in self.evidence:
            raise SchemaValidationError("proposal.citation 必须出现在 evidence 中")

    def to_dict(self) -> dict[str, Any]:
        """转换为严格 JSON 字典。"""

        return {
            "proposal": self.proposal.to_dict(),
            "evidence": [item.to_dict() for item in self.evidence],
        }

    def to_json(self) -> str:
        """输出规范 JSON。"""

        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True, allow_nan=False)

    @classmethod
    def from_dict(cls, value: Any) -> Self:
        """严格恢复研究简报。"""

        payload = _require_object(value, "ResearchBrief")
        _require_keys(payload, {"proposal", "evidence"}, "ResearchBrief")
        if not isinstance(payload["evidence"], list):
            raise SchemaValidationError("evidence 必须是数组")
        return cls(
            proposal=FactorProposal.from_dict(payload["proposal"]),
            evidence=tuple(BibliographicEvidence.from_dict(item) for item in payload["evidence"]),
        )

    @classmethod
    def from_json(cls, text: str) -> Self:
        """从严格 JSON 恢复研究简报。"""

        return cls.from_dict(parse_strict_json(text))


__all__ = [
    "ALLOWED_FIELDS",
    "ALLOWED_OPERATORS",
    "BibliographicEvidence",
    "FactorProposal",
    "ResearchBrief",
    "SchemaValidationError",
    "parse_strict_json",
]

"""严格 Schema、mock HTTP、研究上下文与审计日志测试。"""

from __future__ import annotations

import io
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest

_SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(_SRC))

import factorgpt.llm.client as client_module  # noqa: E402
from factorgpt.llm.client import LLMUnavailable, OpenAICompatibleClient  # noqa: E402
from factorgpt.llm.guardrails import (  # noqa: E402
    ContextLeakageError,
    ResearchContext,
    ResearchCopilot,
    build_research_prompt,
)
from factorgpt.llm.provenance import ProvenanceLogger  # noqa: E402
from factorgpt.llm.schemas import (  # noqa: E402
    BibliographicEvidence,
    FactorProposal,
    ResearchBrief,
    SchemaValidationError,
)


def _citation_dict() -> dict[str, Any]:
    return {
        "title": "Returns to Buying Winners and Selling Losers",
        "authors": ["Narasimhan Jegadeesh", "Sheridan Titman"],
        "year": 1993,
        "source": "Journal of Finance",
        "identifier": "10.1111/j.1540-6261.1993.tb04702.x",
    }


def _llm_dict() -> dict[str, Any]:
    return {
        "name": "medium_term_momentum",
        "operator": "ts_mean",
        "fields": ["returns"],
        "parameters": {"window": 20},
        "rationale": "检验训练区间内收益持续性的研究假设。",
        "citation": _citation_dict(),
    }


def _proposal() -> FactorProposal:
    return FactorProposal.create(
        **{key: value for key, value in _llm_dict().items() if key != "citation"},
        citation=BibliographicEvidence.from_dict(_citation_dict()),
        prompt_version="research-v1",
        model="mock-model",
        provider="mock-provider",
        created_at="2024-01-01T00:00:00+00:00",
        knowledge_cutoff="2023-12-31",
    )


def _context() -> ResearchContext:
    return ResearchContext(
        search_start="1990-01-01",
        search_end="2023-12-31",
        train_start="2024-01-01",
        train_end="2024-01-31",
        payload={
            "features": [{"date": "2024-01-02", "returns": 0.01}],
            "labels": [{"date": "2024-01-02", "forward_return": 0.02}],
            "training_metrics": [{"date": "2024-01-31", "ic": 0.03}],
            "bibliography": [{"date": "1993-01-01", "title": "Momentum"}],
        },
    )


def test_strict_schema_roundtrip_hash_and_brief() -> None:
    proposal = _proposal()
    restored = FactorProposal.from_json(proposal.to_json())
    assert restored == proposal
    assert len(proposal.proposal_hash) == 64
    brief = ResearchBrief.from_json(
        ResearchBrief(proposal=proposal, evidence=(proposal.citation,)).to_json()
    )
    assert brief.proposal == proposal
    changed = proposal.to_dict()
    changed["rationale"] = "篡改"
    with pytest.raises(SchemaValidationError, match="proposal_hash"):
        FactorProposal.from_dict(changed)


@pytest.mark.parametrize("text", ["", "not json", "```json\n{}\n```", '{"a": 1, "a": 2}'])
def test_invalid_json_is_explicitly_rejected(text: str) -> None:
    with pytest.raises(SchemaValidationError):
        FactorProposal.from_llm_json(
            text,
            prompt_version="v1",
            model="m",
            provider="p",
            knowledge_cutoff="2023-12-31",
        )


def test_missing_citation_unknown_operator_and_field_are_rejected() -> None:
    missing = _llm_dict()
    del missing["citation"]
    unknown_operator = _llm_dict()
    unknown_operator["operator"] = "python_exec"
    unknown_field = _llm_dict()
    unknown_field["fields"] = ["evaluation_return"]
    for payload in (missing, unknown_operator, unknown_field):
        with pytest.raises(SchemaValidationError):
            FactorProposal.from_llm_json(
                json.dumps(payload),
                prompt_version="v1",
                model="m",
                provider="p",
                knowledge_cutoff="2023-12-31",
            )


def test_no_api_key_fails_before_any_network(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TEST_LLM_KEY", raising=False)
    called = False

    def should_not_call(*args: Any, **kwargs: Any) -> None:
        nonlocal called
        called = True

    monkeypatch.setattr(client_module, "_open_no_redirect", should_not_call)
    client = OpenAICompatibleClient(
        base_url="https://example.invalid/v1",
        model="m",
        provider="p",
        api_key_env="TEST_LLM_KEY",
    )
    with pytest.raises(LLMUnavailable, match="TEST_LLM_KEY"):
        client.complete(system="system", user="private question")
    assert called is False


class _Response:
    def __init__(self, content: str) -> None:
        self.status = 200
        self._body = io.BytesIO(
            json.dumps({"choices": [{"message": {"content": content}}]}).encode("utf-8")
        )

    def __enter__(self) -> _Response:
        return self

    def __exit__(self, *args: Any) -> None:
        self._body.close()

    def read(self, size: int) -> bytes:
        return self._body.read(size)


def test_mock_http_temperature_zero_and_provenance_contains_no_secrets(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    requests: list[urllib.request.Request] = []
    raw_response = json.dumps(_llm_dict(), ensure_ascii=False)

    def fake_urlopen(request: urllib.request.Request, timeout: float) -> _Response:
        requests.append(request)
        assert timeout == 2.0
        return _Response(raw_response)

    monkeypatch.setattr(client_module, "_open_no_redirect", fake_urlopen)
    log_path = tmp_path / "provenance.jsonl"
    client = OpenAICompatibleClient(
        base_url="https://example.invalid/v1",
        model="m",
        provider="p",
        api_key="sk-super-secret",
        timeout=2,
        provenance=ProvenanceLogger(log_path),
    )
    content = client.complete(system="system", user="private raw research text")
    assert json.loads(content) == _llm_dict()
    assert len(requests) == 1
    body = json.loads(requests[0].data.decode("utf-8"))
    assert body["temperature"] == 0
    assert requests[0].full_url.endswith("/v1/chat/completions")
    log_text = log_path.read_text(encoding="utf-8")
    assert "sk-super-secret" not in log_text
    assert "private raw research text" not in log_text
    assert raw_response not in log_text
    record = json.loads(log_text)
    assert len(record["request_hash"]) == 64
    assert len(record["response_hash"]) == 64
    assert record["trial_count"] == 1 and record["success"] is True
    assert "sk-super-secret" not in repr(client)


def test_network_failure_is_limited_and_logged_without_private_text(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    attempts = 0

    def offline(*args: Any, **kwargs: Any) -> None:
        nonlocal attempts
        attempts += 1
        raise urllib.error.URLError("offline")

    monkeypatch.setattr(client_module, "_open_no_redirect", offline)
    log_path = tmp_path / "failures.jsonl"
    client = OpenAICompatibleClient(
        base_url="https://example.invalid/v1",
        model="m",
        provider="p",
        api_key="sk-hidden",
        max_retries=2,
        backoff_seconds=0,
        provenance=ProvenanceLogger(log_path),
    )
    with pytest.raises(LLMUnavailable, match="网络"):
        client.complete(system="private system", user="private user")
    assert attempts == 3
    log_text = log_path.read_text(encoding="utf-8")
    assert "sk-hidden" not in log_text
    assert "private system" not in log_text and "private user" not in log_text
    record = json.loads(log_text)
    assert record["trial_count"] == 3
    assert record["success"] is False and record["response_hash"] is None


def test_evaluation_context_and_out_of_range_dates_are_rejected() -> None:
    prompt = build_research_prompt(_context(), "研究中期动量")
    assert "2024-01-02" in prompt
    leaked_key = ResearchContext(
        search_start="1990-01-01",
        search_end="2023-12-31",
        train_start="2024-01-01",
        train_end="2024-01-31",
        payload={"features": {"evaluation_metrics": {"ic": 0.9}}},
    )
    with pytest.raises(ContextLeakageError):
        build_research_prompt(leaked_key, "研究")
    leaked_date = ResearchContext(
        search_start="1990-01-01",
        search_end="2023-12-31",
        train_start="2024-01-01",
        train_end="2024-01-31",
        payload={"labels": [{"date": "2024-02-01", "return": 0.2}]},
    )
    with pytest.raises(ContextLeakageError, match="时间边界"):
        build_research_prompt(leaked_date, "研究")
    with pytest.raises(ContextLeakageError):
        ResearchContext.from_dict(
            {
                "search_start": "1990-01-01",
                "search_end": "2023-12-31",
                "train_start": "2024-01-01",
                "train_end": "2024-01-31",
                "evaluation_start": "2024-02-01",
                "payload": {},
            }
        )


class _FakeClient:
    model = "local-mock"
    provider = "unit-test"

    def __init__(self) -> None:
        self.prompt = ""

    def complete(self, *, system: str, user: str) -> str:
        assert "不要输出 Python" in system
        self.prompt = user
        return json.dumps(_llm_dict(), ensure_ascii=False)


def test_copilot_returns_only_validated_proposal() -> None:
    client = _FakeClient()
    copilot = ResearchCopilot(
        client,
        prompt_version="research-v1",
        knowledge_cutoff="2023-12-31",
        allowed_operators={"ts_mean"},
        allowed_fields={"returns"},
    )
    proposal = copilot.propose(_context(), "研究中期动量")
    assert proposal.model == "local-mock"
    assert proposal.provider == "unit-test"
    assert proposal.proposal_hash
    assert "allowed_operators" in client.prompt
    restricted = ResearchCopilot(
        client,
        prompt_version="research-v1",
        knowledge_cutoff="2023-12-31",
        allowed_operators={"rank"},
    )
    with pytest.raises(SchemaValidationError):
        restricted.propose(_context(), "研究中期动量")


@pytest.mark.parametrize(
    ("key", "text"),
    [
        ("validation_performance", "rank IC"),
        ("confirmation_metrics", "rank IC"),
        ("notes", "2025/11/20"),
        ("notes", "20251120"),
        ("notes", "2025年11月20日"),
        ("notes", "２０２５年１１月２０日"),
    ],
)
def test_context_guard_rejects_synonyms_and_date_encodings(key: str, text: str) -> None:
    context = ResearchContext(
        search_start="1990-01-01",
        search_end="2023-12-31",
        train_start="2024-01-01",
        train_end="2024-01-31",
        payload={"metrics": {key: text}} if key != "notes" else {"notes": text},
    )
    with pytest.raises(ContextLeakageError):
        build_research_prompt(context, "研究")


def test_remote_plain_http_is_rejected() -> None:
    with pytest.raises(ValueError, match="HTTPS"):
        OpenAICompatibleClient(
            base_url="http://example.invalid/v1",
            model="m",
            provider="p",
            api_key="secret",
        )

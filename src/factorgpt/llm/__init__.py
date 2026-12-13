"""FactorGPT 受限 LLM 研究副驾公共 API。"""

from .client import LLMResponseError, LLMUnavailable, OpenAICompatibleClient
from .guardrails import ContextLeakageError, ResearchContext, ResearchCopilot, build_research_prompt
from .provenance import ProvenanceLogger, ProvenanceRecord, request_summary
from .schemas import (
    ALLOWED_FIELDS,
    ALLOWED_OPERATORS,
    BibliographicEvidence,
    FactorProposal,
    ResearchBrief,
    SchemaValidationError,
    parse_strict_json,
)

__all__ = [
    "ALLOWED_FIELDS",
    "ALLOWED_OPERATORS",
    "BibliographicEvidence",
    "ContextLeakageError",
    "FactorProposal",
    "LLMResponseError",
    "LLMUnavailable",
    "OpenAICompatibleClient",
    "ProvenanceLogger",
    "ProvenanceRecord",
    "ResearchBrief",
    "ResearchContext",
    "ResearchCopilot",
    "SchemaValidationError",
    "build_research_prompt",
    "parse_strict_json",
    "request_summary",
]

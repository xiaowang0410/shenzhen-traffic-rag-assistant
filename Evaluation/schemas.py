from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class EvalCase:
    case_id: str
    question: str
    expected_answer: str
    expected_terms: list[str]
    expected_document_id: str | None
    expected_source_url: str | None
    category: str
    case_type: str
    expected_refusal: bool = False
    acceptable_source_urls: list[str] = field(default_factory=list)
    acceptable_document_ids: list[str] = field(default_factory=list)
    source_groups: list[dict[str, Any]] = field(default_factory=list)
    key_points: list[str] = field(default_factory=list)
    is_time_sensitive: bool = False

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "EvalCase":
        acceptable_source_urls = list(data.get("acceptable_source_urls") or [])
        acceptable_document_ids = list(data.get("acceptable_document_ids") or [])
        expected_source_url = data.get("expected_source_url")
        expected_document_id = data.get("expected_document_id")
        if expected_source_url and expected_source_url not in acceptable_source_urls:
            acceptable_source_urls.append(expected_source_url)
        if expected_document_id and expected_document_id not in acceptable_document_ids:
            acceptable_document_ids.append(expected_document_id)
        return cls(
            case_id=str(data["case_id"]),
            question=str(data["question"]),
            expected_answer=str(data.get("expected_answer") or ""),
            expected_terms=list(data.get("expected_terms") or []),
            expected_document_id=expected_document_id,
            expected_source_url=expected_source_url,
            category=str(data.get("category") or ""),
            case_type=str(data.get("case_type") or "regular"),
            expected_refusal=bool(data.get("expected_refusal", False)),
            acceptable_source_urls=acceptable_source_urls,
            acceptable_document_ids=acceptable_document_ids,
            source_groups=list(data.get("source_groups") or []),
            key_points=list(data.get("key_points") or data.get("expected_terms") or []),
            is_time_sensitive=bool(data.get("is_time_sensitive", False)),
        )


@dataclass(slots=True)
class RetrievalCaseResult:
    case_id: str
    question: str
    case_type: str
    expected_document_id: str | None
    expected_source_url: str | None
    hit_rank: int | None
    hit_at_1: bool
    hit_at_3: bool
    hit_at_5: bool
    reciprocal_rank: float
    source_group_coverage: float
    covered_source_groups: int
    required_source_groups: int
    top_sources: list[dict[str, Any]]

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class AnswerCaseResult:
    case_id: str
    question: str
    case_type: str
    source_correct: bool
    term_coverage: float
    source_group_coverage: float
    refused_correctly: bool | None
    passed: bool
    answer: str
    sources: list[dict[str, Any]]

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

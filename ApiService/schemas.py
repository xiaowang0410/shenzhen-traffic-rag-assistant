from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=500)
    top_k: int = Field(default=5, ge=1, le=10)
    use_vector: bool = True
    use_rerank: bool = True


class SourceResponse(BaseModel):
    index: int
    title: str
    source_org: str
    source_url: str
    publish_date: str | None = None
    effective_date: str | None = None
    expire_date: str | None = None
    status: str
    category: str
    score: float


class AskResponse(BaseModel):
    question: str
    answer: str
    sources: list[SourceResponse]


class ErrorResponse(BaseModel):
    detail: str


class ManualActionRequest(BaseModel):
    note: str = ""
    reviewer: str = "local_user"


class ManualActionResponse(BaseModel):
    candidate_id: str
    action: str
    path: str


class SourceSyncRequest(BaseModel):
    refresh_indexes: bool = True
    max_items: int | None = Field(default=20, ge=1, le=200)
    max_sources: int | None = Field(default=None, ge=1, le=50)
    max_items_per_source: int | None = Field(default=20, ge=1, le=100)
    recent_days: int | None = Field(default=3, ge=1, le=30)
    exclude_existing_kb: bool = True


class LlmReviewRunRequest(BaseModel):
    max_candidates: int | None = Field(default=20, ge=1, le=200)


class ImportReadyRequest(BaseModel):
    vector_mode: Literal["incremental", "skip", "rebuild"] = "incremental"
    build_vector: bool | None = None


def normalize_answer_payload(payload: dict[str, Any]) -> AskResponse:
    return AskResponse(**payload)


__all__ = [
    "AskRequest",
    "AskResponse",
    "ErrorResponse",
    "ImportReadyRequest",
    "LlmReviewRunRequest",
    "ManualActionRequest",
    "ManualActionResponse",
    "SourceSyncRequest",
    "SourceResponse",
    "normalize_answer_payload",
]

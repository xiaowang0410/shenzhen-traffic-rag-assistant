from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class Chunk:
    chunk_id: str
    document_id: str
    chunk_index: int
    title: str
    text: str
    category: str
    subcategory: str | None
    status: str
    tags: list[str]
    source_org: str
    source_url: str
    publish_date: str | None
    effective_date: str | None
    expire_date: str | None
    path: str
    section: str | None = None

    def to_json(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "chunk_index": self.chunk_index,
            "title": self.title,
            "text": self.text,
            "category": self.category,
            "subcategory": self.subcategory,
            "status": self.status,
            "tags": self.tags,
            "source_org": self.source_org,
            "source_url": self.source_url,
            "publish_date": self.publish_date,
            "effective_date": self.effective_date,
            "expire_date": self.expire_date,
            "path": self.path,
            "section": self.section,
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "Chunk":
        return cls(
            chunk_id=data["chunk_id"],
            document_id=data["document_id"],
            chunk_index=int(data["chunk_index"]),
            title=data["title"],
            text=data["text"],
            category=data.get("category") or "",
            subcategory=data.get("subcategory"),
            status=data.get("status") or "",
            tags=list(data.get("tags") or []),
            source_org=data.get("source_org") or "",
            source_url=data.get("source_url") or "",
            publish_date=data.get("publish_date"),
            effective_date=data.get("effective_date"),
            expire_date=data.get("expire_date"),
            path=data.get("path") or "",
            section=data.get("section"),
        )

    def chroma_metadata(self) -> dict[str, str | int | float | bool | None]:
        return {
            "document_id": self.document_id,
            "chunk_index": self.chunk_index,
            "title": self.title,
            "category": self.category,
            "subcategory": self.subcategory or "",
            "status": self.status,
            "tags": ",".join(self.tags),
            "source_org": self.source_org,
            "source_url": self.source_url,
            "publish_date": self.publish_date or "",
            "effective_date": self.effective_date or "",
            "expire_date": self.expire_date or "",
            "path": self.path,
            "section": self.section or "",
        }


@dataclass(slots=True)
class SearchHit:
    chunk: Chunk
    score: float
    source: str
    bm25_score: float | None = None
    vector_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None
    rule_score: float | None = None
    debug: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        data = self.chunk.to_json()
        data.update(
            {
                "score": self.score,
                "source": self.source,
                "bm25_score": self.bm25_score,
                "vector_score": self.vector_score,
                "rrf_score": self.rrf_score,
                "rerank_score": self.rerank_score,
                "rule_score": self.rule_score,
                "debug": self.debug,
            }
        )
        return data

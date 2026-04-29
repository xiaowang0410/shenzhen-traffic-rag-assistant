from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from RagService.chunking import resolve_document_dir
from RagService.config import ROOT
from KnowledgeBase.UpdatePipeline.rule_validator import parse_date


@dataclass(slots=True)
class StatusUpdateResult:
    scanned: int
    expired: int
    updated: int
    expired_documents: list[dict[str, Any]]

    def to_json(self) -> dict[str, Any]:
        return {
            "scanned": self.scanned,
            "expired": self.expired,
            "updated": self.updated,
            "expired_documents": self.expired_documents,
        }


def load_documents_index(index_path: str | Path = "data/kb/_indexes/documents.jsonl") -> list[dict[str, Any]]:
    path = Path(index_path)
    if not path.is_absolute():
        path = ROOT / path
    if not path.exists():
        return []

    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def mark_metadata_expired(document: dict[str, Any]) -> bool:
    raw_path = document.get("path")
    if not raw_path:
        return False
    metadata_path = resolve_document_dir(str(raw_path)) / "metadata.json"
    if not metadata_path.exists():
        return False

    data = json.loads(metadata_path.read_text(encoding="utf-8"))
    if data.get("status") == "失效":
        return False
    data["status"] = "失效"
    data.setdefault("status_note", "由 UpdatePipeline 根据 expire_date 自动标记为失效。")
    metadata_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return True


class StatusUpdater:
    def __init__(self, *, today: date | None = None):
        self.today = today or date.today()

    def update_expired_documents(
        self,
        *,
        apply: bool = False,
        index_path: str | Path = "data/kb/_indexes/documents.jsonl",
    ) -> StatusUpdateResult:
        documents = load_documents_index(index_path)
        expired_documents: list[dict[str, Any]] = []
        updated = 0

        for document in documents:
            expire_date = parse_date(document.get("expire_date"))
            if document.get("status") == "现行" and expire_date and expire_date < self.today:
                expired_documents.append(
                    {
                        "canonical_name": document.get("canonical_name"),
                        "title": document.get("title"),
                        "source_url": document.get("source_url"),
                        "expire_date": document.get("expire_date"),
                    }
                )
                if apply and mark_metadata_expired(document):
                    updated += 1

        return StatusUpdateResult(
            scanned=len(documents),
            expired=len(expired_documents),
            updated=updated,
            expired_documents=expired_documents,
        )


__all__ = ["StatusUpdateResult", "StatusUpdater", "load_documents_index"]

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Iterable

from RagService.config import ROOT
from RagService.schemas import Chunk


SECTION_MARKER = re.compile(
    r"^(#{1,4}\s+.+|第[一二三四五六七八九十百千万零〇\d]+条|[一二三四五六七八九十]+、|（[一二三四五六七八九十]+）|\d+[.、])"
)
SENTENCE_SPLIT = re.compile(r"(?<=[。！？；;])")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def load_chunks(path: Path) -> list[Chunk]:
    return [Chunk.from_json(row) for row in load_jsonl(path)]


def extract_main_text(content: str) -> str:
    if "## 正文" in content:
        content = content.split("## 正文", 1)[1]
    content = re.sub(r"\n{3,}", "\n\n", content)
    return content.strip()


def split_long_paragraph(text: str, max_chars: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    pieces = [p for p in SENTENCE_SPLIT.split(text) if p]
    chunks: list[str] = []
    current = ""
    for piece in pieces:
        if len(current) + len(piece) > max_chars and current:
            chunks.append(current.strip())
            current = piece
        else:
            current += piece
    if current.strip():
        chunks.append(current.strip())
    if not chunks:
        return [text[i : i + max_chars] for i in range(0, len(text), max_chars)]
    return chunks


def split_text(text: str, min_chars: int = 180, max_chars: int = 900, overlap_chars: int = 120) -> list[tuple[str | None, str]]:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    units: list[tuple[str | None, str]] = []
    current: list[str] = []
    section: str | None = None

    def flush() -> None:
        nonlocal current
        if current:
            units.append((section, "\n\n".join(current).strip()))
            current = []

    for paragraph in paragraphs:
        first_line = paragraph.splitlines()[0].strip()
        marker = SECTION_MARKER.match(first_line)
        if marker and current and sum(len(x) for x in current) >= min_chars:
            flush()
        if marker:
            section = first_line[:80]

        for part in split_long_paragraph(paragraph, max_chars):
            if current and sum(len(x) for x in current) + len(part) > max_chars:
                flush()
                if overlap_chars and units:
                    prev_text = units[-1][1]
                    tail = prev_text[-overlap_chars:].strip()
                    if tail:
                        current.append(tail)
            current.append(part)

    flush()

    merged: list[tuple[str | None, str]] = []
    for sec, unit in units:
        if merged and len(unit) < min_chars:
            prev_sec, prev_text = merged[-1]
            if len(prev_text) + len(unit) <= max_chars + overlap_chars:
                merged[-1] = (prev_sec or sec, f"{prev_text}\n\n{unit}".strip())
                continue
        merged.append((sec, unit))
    return merged


def chunk_id(document_id: str, chunk_index: int, text: str) -> str:
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]
    return f"{document_id}__chunk_{chunk_index:04d}_{digest}"


def resolve_document_dir(raw_path: str) -> Path:
    path = Path(raw_path)
    if path.exists():
        return path
    parts = path.parts
    if "data" in parts:
        data_index = parts.index("data")
        candidate = ROOT.joinpath(*parts[data_index:])
        if candidate.exists():
            return candidate
    return path


def chunks_from_document(record: dict[str, Any], min_chars: int, max_chars: int, overlap_chars: int) -> list[Chunk]:
    document_dir = resolve_document_dir(record["path"])
    content_path = document_dir / "content.md"
    content = content_path.read_text(encoding="utf-8", errors="ignore")
    text = extract_main_text(content)
    document_id = record["canonical_name"]
    chunks: list[Chunk] = []
    for index, (section, chunk_text) in enumerate(split_text(text, min_chars, max_chars, overlap_chars), start=1):
        chunks.append(
            Chunk(
                chunk_id=chunk_id(document_id, index, chunk_text),
                document_id=document_id,
                chunk_index=index,
                title=record.get("title") or document_id,
                text=chunk_text,
                category=record.get("category") or "",
                subcategory=record.get("subcategory"),
                status=record.get("status") or "",
                tags=list(record.get("tags") or []),
                source_org=record.get("source_org") or "",
                source_url=record.get("source_url") or "",
                publish_date=record.get("publish_date"),
                effective_date=record.get("effective_date"),
                expire_date=record.get("expire_date"),
                path=str(document_dir),
                section=section,
            )
        )
    return chunks


def build_chunks(documents_index: Path, output_path: Path, min_chars: int, max_chars: int, overlap_chars: int) -> int:
    records = load_jsonl(documents_index)
    chunks: list[Chunk] = []
    for record in records:
        if record.get("status") != "现行":
            continue
        chunks.extend(chunks_from_document(record, min_chars, max_chars, overlap_chars))
    return write_jsonl(output_path, (chunk.to_json() for chunk in chunks))

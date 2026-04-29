from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any


DATE_WITH_YEAR = r"\d{4}\s*(?:年|[-/])\s*\d{1,2}\s*(?:月|[-/])\s*\d{1,2}\s*日?"
DATE_WITHOUT_YEAR = r"\d{1,2}\s*月\s*\d{1,2}\s*日?"
DATE_TOKEN = rf"(?:{DATE_WITH_YEAR}|{DATE_WITHOUT_YEAR})"
DATE_PART_RE = re.compile(
    r"(?:(?P<year>\d{4})\s*(?:年|[-/])\s*)?"
    r"(?P<month>\d{1,2})\s*(?:月|[-/])\s*"
    r"(?P<day>\d{1,2})\s*日?"
)
RANGE_RE = re.compile(
    rf"(?P<start>{DATE_TOKEN})\s*(?:起|开始)?\s*"
    rf"(?:至|到|—|－|~|～)\s*"
    rf"(?P<end>{DATE_TOKEN})\s*(?:止|期间|为止|结束)?"
)
EXPIRE_RE = re.compile(
    rf"(?:有效期|期限|施行期限|通告有效期|本通告有效期)"
    rf"[^。；;\n]{{0,24}}?(?:至|到|截止至|截止到)\s*(?P<end>{DATE_TOKEN})"
)
EFFECTIVE_RE = re.compile(rf"(?:自|从)\s*(?P<start>{DATE_TOKEN})\s*(?:起|开始|施行|实施|生效)")


@dataclass(slots=True)
class ExtractedDates:
    effective_date: str | None = None
    expire_date: str | None = None
    matched_text: str = ""
    method: str = "none"
    warnings: list[str] = field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        return {
            "effective_date": self.effective_date,
            "expire_date": self.expire_date,
            "matched_text": self.matched_text,
            "method": self.method,
            "warnings": self.warnings,
        }


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _parse_iso_date(value: Any) -> date | None:
    if not value:
        return None
    try:
        return datetime.strptime(str(value)[:10], "%Y-%m-%d").date()
    except ValueError:
        return None


def _parse_date_token(value: str, default_year: int | None = None) -> tuple[date | None, bool]:
    match = DATE_PART_RE.search(value.strip())
    if not match:
        return None, False

    raw_year = match.group("year")
    if raw_year:
        year = int(raw_year)
        has_year = True
    elif default_year:
        year = default_year
        has_year = False
    else:
        return None, False

    try:
        return date(year, int(match.group("month")), int(match.group("day"))), has_year
    except ValueError:
        return None, bool(raw_year)


def _format(value: date | None) -> str | None:
    return value.isoformat() if value else None


def _extract_range(text: str, *, default_year: int | None) -> ExtractedDates | None:
    for match in RANGE_RE.finditer(text):
        start, start_has_year = _parse_date_token(match.group("start"), default_year)
        end_default_year = start.year if start else default_year
        end, end_has_year = _parse_date_token(match.group("end"), end_default_year)
        if not start or not end:
            continue
        if end < start and not end_has_year:
            try:
                end = date(start.year + 1, end.month, end.day)
            except ValueError:
                continue
        if end < start:
            continue
        warnings: list[str] = []
        if not start_has_year or not end_has_year:
            warnings.append("year_inferred_from_context")
        return ExtractedDates(
            effective_date=_format(start),
            expire_date=_format(end),
            matched_text=match.group(0).strip(),
            method="range",
            warnings=warnings,
        )
    return None


def _extract_single_dates(text: str, *, default_year: int | None) -> ExtractedDates:
    effective: date | None = None
    expire: date | None = None
    matched_parts: list[str] = []
    warnings: list[str] = []

    effective_match = EFFECTIVE_RE.search(text)
    if effective_match:
        effective, has_year = _parse_date_token(effective_match.group("start"), default_year)
        matched_parts.append(effective_match.group(0).strip())
        if effective and not has_year:
            warnings.append("effective_year_inferred_from_context")

    expire_match = EXPIRE_RE.search(text)
    if expire_match:
        expire_default_year = effective.year if effective else default_year
        expire, has_year = _parse_date_token(expire_match.group("end"), expire_default_year)
        matched_parts.append(expire_match.group(0).strip())
        if expire and not has_year:
            warnings.append("expire_year_inferred_from_context")

    method = "none"
    if effective and expire:
        method = "effective_and_expire"
    elif effective:
        method = "effective_only"
    elif expire:
        method = "expire_only"

    return ExtractedDates(
        effective_date=_format(effective),
        expire_date=_format(expire),
        matched_text="；".join(matched_parts),
        method=method,
        warnings=warnings,
    )


def extract_validity_dates(text: str, candidate: dict[str, Any] | None = None) -> ExtractedDates:
    candidate = candidate or {}
    normalized = _normalize_text(text)
    publish_date = _parse_iso_date(candidate.get("publish_date"))
    default_year = publish_date.year if publish_date else None

    range_result = _extract_range(normalized, default_year=default_year)
    if range_result:
        return range_result

    return _extract_single_dates(normalized, default_year=default_year)


def apply_extracted_dates(candidate: dict[str, Any], text: str) -> tuple[dict[str, Any], ExtractedDates]:
    updated = dict(candidate)
    extracted = extract_validity_dates(text, updated)
    if extracted.effective_date and not updated.get("effective_date"):
        updated["effective_date"] = extracted.effective_date
    if extracted.expire_date and not updated.get("expire_date"):
        updated["expire_date"] = extracted.expire_date
    return updated, extracted


__all__ = ["ExtractedDates", "apply_extracted_dates", "extract_validity_dates"]

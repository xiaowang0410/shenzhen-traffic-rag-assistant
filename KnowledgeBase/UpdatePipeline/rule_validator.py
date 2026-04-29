from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from RagService.config import ROOT


OFFICIAL_DOMAINS = {
    "ga.sz.gov.cn",
    "szjj.sz.gov.cn",
    "sf.sz.gov.cn",
    "www.gov.cn",
    "flk.npc.gov.cn",
}
REJECT_TITLE_PATTERNS = re.compile(
    r"征求意见|草案|拟调整|征集|采购|招标|招聘|作废|注销|停止使用|施工期间|外国人|居留"
)
TRAFFIC_TERMS = (
    "交通",
    "道路",
    "机动车",
    "非机动车",
    "电动自行车",
    "驾驶证",
    "车管",
    "限行",
    "通行",
    "事故",
    "处罚",
    "货车",
    "公交专用",
    "停车",
    "违法",
)


@dataclass(slots=True)
class RuleValidationResult:
    passed: bool
    reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "reasons": self.reasons,
            "warnings": self.warnings,
            "flags": self.flags,
        }


def load_existing_source_urls(index_path: str | Path = "data/kb/_indexes/documents.jsonl") -> set[str]:
    path = Path(index_path)
    if not path.is_absolute():
        path = ROOT / path
    if not path.exists():
        return set()

    urls: set[str] = set()
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            source_url = row.get("source_url")
            if source_url:
                urls.add(str(source_url).strip())
    return urls


def parse_date(value: Any) -> date | None:
    if not value:
        return None
    text = str(value).strip()
    match = re.match(r"^(\d{4})-(\d{1,2})-(\d{1,2})", text)
    if not match:
        return None
    year, month, day = (int(part) for part in match.groups())
    try:
        return date(year, month, day)
    except ValueError:
        return None


class RuleValidator:
    def __init__(
        self,
        existing_source_urls: set[str] | None = None,
        *,
        today: date | None = None,
    ):
        self.existing_source_urls = existing_source_urls if existing_source_urls is not None else load_existing_source_urls()
        self.today = today or date.today()

    def validate(self, candidate: dict[str, Any]) -> RuleValidationResult:
        reasons: list[str] = []
        warnings: list[str] = []
        flags: list[str] = []

        title = str(candidate.get("title") or "").strip()
        source_url = str(candidate.get("source_url") or "").strip()
        source_org = str(candidate.get("source_org") or "").strip()
        status = str(candidate.get("status") or "").strip()
        expire_date = parse_date(candidate.get("expire_date"))
        haystack = " ".join(
            str(candidate.get(key) or "")
            for key in ("title", "category", "subcategory", "source_org", "source_url")
        )

        if not title:
            reasons.append("missing_title")
        if not source_url:
            reasons.append("missing_source_url")
        if not source_org:
            warnings.append("missing_source_org")

        domain = urlparse(source_url).netloc.lower()
        if domain.startswith("www."):
            domain = domain[4:]
        if source_url and domain not in OFFICIAL_DOMAINS:
            reasons.append(f"non_official_domain:{domain}")

        if source_url in self.existing_source_urls:
            reasons.append("duplicate_source_url")

        if title and REJECT_TITLE_PATTERNS.search(title):
            reasons.append("rejected_title_pattern")

        if not any(term in haystack for term in TRAFFIC_TERMS):
            warnings.append("weak_traffic_relevance")

        if expire_date and expire_date < self.today:
            reasons.append("expired_candidate")

        if status and status not in {"现行", "失效", "历史", "待核验"}:
            warnings.append(f"unknown_status:{status}")

        if "案例" in str(candidate.get("category") or ""):
            flags.append("case_material")
        if "政策解读" in title or "解读" in str(candidate.get("category") or ""):
            flags.append("policy_interpretation")

        return RuleValidationResult(
            passed=not reasons,
            reasons=reasons,
            warnings=warnings,
            flags=flags,
        )


__all__ = ["RuleValidationResult", "RuleValidator", "load_existing_source_urls", "parse_date"]

from __future__ import annotations

import hashlib
import html
import json
import re
import shutil
import subprocess
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse
from zoneinfo import ZoneInfo

import requests

from RagService.config import ROOT


DEFAULT_CANDIDATES_PATH = ROOT / "data" / "review" / "待核验" / "import_candidates_seed.json"
SOURCE_INDEX_DIR = ROOT / "data" / "source" / "source_indexes"
DOCUMENTS_INDEX = ROOT / "data" / "kb" / "_indexes" / "documents.jsonl"
DEFAULT_RECENT_DAYS = 3
USER_AGENT = "Mozilla/5.0 ShenzhenTrafficAssistant/0.1"
POST_LINK_RE = re.compile(r"<a\b(?P<attrs>[^>]*)>(?P<body>.*?)</a>", re.I | re.S)
HREF_RE = re.compile(r"""href\s*=\s*["'](?P<href>[^"']+)["']""", re.I)
TITLE_RE = re.compile(r"""title\s*=\s*["'](?P<title>[^"']+)["']""", re.I)
CHINESE_DATE_RE = re.compile(r"(?P<year>\d{4})[年/-](?P<month>\d{1,2})[月/-](?P<day>\d{1,2})日?")
SZJJ_DAY_RE = re.compile(r"""class=["']date["'][^>]*>\s*(?P<day>\d{1,2})\s*<""", re.I)
SZJJ_MONTH_RE = re.compile(r"""class=["']yearMoth["'][^>]*>\s*(?P<year>\d{4})-(?P<month>\d{1,2})\s*<""", re.I)


def candidate_id(candidate: dict[str, Any]) -> str:
    source_url = str(candidate.get("source_url") or "")
    title = str(candidate.get("title") or "")
    raw = source_url or title
    digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]
    source_code = str(candidate.get("source_code") or "unknown")
    return f"{source_code}_{digest}"


def load_candidates(path: str | Path = DEFAULT_CANDIDATES_PATH) -> list[dict[str, Any]]:
    candidate_path = Path(path)
    if not candidate_path.is_absolute():
        candidate_path = ROOT / candidate_path
    if not candidate_path.exists():
        return []

    data = json.loads(candidate_path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        rows = data.get("documents") or data.get("candidates") or []
    elif isinstance(data, list):
        rows = data
    else:
        rows = []

    candidates: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        item = dict(row)
        item["candidate_id"] = item.get("candidate_id") or candidate_id(item)
        item["candidate_source_path"] = str(candidate_path)
        candidates.append(item)
    return candidates


def write_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> int:
    output_path = Path(path)
    if not output_path.is_absolute():
        output_path = ROOT / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(rows)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def _normalize_url(url: str) -> str:
    parsed = urlparse(url.strip())
    return parsed._replace(fragment="", query="").geturl().rstrip("/")


def _existing_kb_urls(documents_index: Path = DOCUMENTS_INDEX) -> set[str]:
    urls: set[str] = set()
    for row in _read_jsonl(documents_index):
        source_url = row.get("source_url")
        if source_url:
            urls.add(_normalize_url(str(source_url)))
    return urls


def _parse_publish_date(value: Any) -> date | None:
    if not value:
        return None
    text = str(value).strip()
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%Y年%m月%d日"):
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    match = CHINESE_DATE_RE.search(text)
    if not match:
        return None
    return date(int(match.group("year")), int(match.group("month")), int(match.group("day")))


def _today() -> date:
    return datetime.now(ZoneInfo("Asia/Shanghai")).date()


def _decode_response_body(content: bytes, encoding: str | None = None) -> str:
    encodings = [encoding, "utf-8-sig", "utf-8", "gb18030"]
    for item in encodings:
        if not item:
            continue
        try:
            return content.decode(item)
        except UnicodeDecodeError:
            continue
    return content.decode("utf-8", errors="replace")


def _fetch_with_requests(url: str, timeout: int) -> str:
    response = requests.get(
        url,
        timeout=timeout,
        headers={"User-Agent": USER_AGENT},
    )
    response.raise_for_status()
    if not response.encoding or response.encoding.lower() == "iso-8859-1":
        response.encoding = response.apparent_encoding or "utf-8"
    return response.text


def _fetch_with_curl(url: str, timeout: int) -> str:
    curl_path = shutil.which("curl.exe") or shutil.which("curl")
    if not curl_path:
        raise RuntimeError("curl.exe is not available for HTTPS fallback.")
    result = subprocess.run(
        [
            curl_path,
            "--location",
            "--silent",
            "--show-error",
            "--max-time",
            str(timeout),
            "--user-agent",
            USER_AGENT,
            url,
        ],
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        stderr = _decode_response_body(result.stderr).strip()
        raise RuntimeError(stderr or f"curl exited with code {result.returncode}")
    return _decode_response_body(result.stdout)


def fetch_url_text(url: str, timeout: int = 30) -> tuple[str, str]:
    try:
        return _fetch_with_requests(url, timeout), "requests"
    except Exception as requests_error:
        try:
            return _fetch_with_curl(url, timeout), "curl"
        except Exception as curl_error:
            raise RuntimeError(f"requests failed: {requests_error}; curl failed: {curl_error}") from curl_error


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _strip_tags(raw: str) -> str:
    text = re.sub(r"<[^>]+>", "", raw)
    text = html.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


def _normalize_date(year: str, month: str, day: str) -> str:
    return f"{int(year):04d}-{int(month):02d}-{int(day):02d}"


def _extract_publish_date(snippet: str) -> str | None:
    match = CHINESE_DATE_RE.search(snippet)
    if match:
        return _normalize_date(match.group("year"), match.group("month"), match.group("day"))

    day_match = SZJJ_DAY_RE.search(snippet)
    month_match = SZJJ_MONTH_RE.search(snippet)
    if day_match and month_match:
        return _normalize_date(month_match.group("year"), month_match.group("month"), day_match.group("day"))
    return None


def parse_official_index_items(
    html_text: str,
    *,
    base_url: str,
    source_id: str,
    source_name: str,
    source_org: str,
    max_items: int | None = None,
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    seen_urls: set[str] = set()
    for match in POST_LINK_RE.finditer(html_text):
        attrs = match.group("attrs")
        href_match = HREF_RE.search(attrs)
        if not href_match:
            continue

        href = html.unescape(href_match.group("href"))
        if "post_" not in href or not href.endswith(".html"):
            continue

        url = urljoin(base_url, href)
        if url in seen_urls:
            continue

        title_match = TITLE_RE.search(attrs)
        title = html.unescape(title_match.group("title")).strip() if title_match else _strip_tags(match.group("body"))
        if not title:
            continue

        snippet = html_text[max(0, match.start() - 360) : match.end() + 620]
        publish_date = _extract_publish_date(snippet)
        fingerprint = hashlib.sha1(f"{url}|{title}|{publish_date or ''}".encode("utf-8")).hexdigest()[:16]
        items.append(
            {
                "title": title,
                "url": url,
                "publish_date": publish_date,
                "summary": None,
                "fingerprint": fingerprint,
                "source_id": source_id,
                "source_name": source_name,
                "source_org": source_org,
            }
        )
        seen_urls.add(url)
        if max_items and len(items) >= max_items:
            break
    return items


def refresh_source_indexes(
    index_dir: Path = SOURCE_INDEX_DIR,
    *,
    max_sources: int | None = None,
    max_items_per_source: int | None = 30,
    timeout: int = 30,
) -> dict[str, Any]:
    source_results: list[dict[str, Any]] = []
    refreshed = 0
    errors = 0

    for path in sorted(index_dir.glob("*/index.json")):
        if max_sources and refreshed >= max_sources:
            break
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            errors += 1
            source_results.append({"source_id": path.parent.name, "ok": False, "error": str(exc)})
            continue

        index_url = str(data.get("index_url") or "")
        source_id = str(data.get("source_id") or path.parent.name)
        source_name = str(data.get("source_name") or "")
        source_org = str(data.get("source_org") or "")
        if not index_url:
            continue

        old_urls = {str(item.get("url") or "") for item in data.get("items") or []}
        try:
            html_text, fetch_method = fetch_url_text(index_url, timeout=timeout)
            items = parse_official_index_items(
                html_text,
                base_url=index_url,
                source_id=source_id,
                source_name=source_name,
                source_org=source_org,
                max_items=max_items_per_source,
            )
            new_urls = {str(item.get("url") or "") for item in items}
            output = dict(data)
            output.update(
                {
                    "fetched_at": datetime.now().isoformat(),
                    "page_hash": _sha256(html_text),
                    "fetch_method": fetch_method,
                    "item_count": len(items),
                    "new_item_count": len(new_urls - old_urls),
                    "dropped_from_snapshot_count": len(old_urls - new_urls),
                    "items": items,
                }
            )
            (path.parent / "index.html").write_text(html_text, encoding="utf-8")
            path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
            refreshed += 1
            source_results.append(
                {
                    "source_id": source_id,
                    "ok": True,
                    "fetch_method": fetch_method,
                    "item_count": len(items),
                    "new_item_count": len(new_urls - old_urls),
                    "dropped_from_snapshot_count": len(old_urls - new_urls),
                }
            )
        except Exception as exc:
            errors += 1
            source_results.append({"source_id": source_id, "ok": False, "error": str(exc)})

    return {
        "source_count": len(source_results),
        "refreshed_count": refreshed,
        "error_count": errors,
        "sources": source_results,
    }


def source_code_from_url(url: str) -> str:
    domain = urlparse(url).netloc.lower()
    if "szjj" in domain:
        return "szjj"
    if "ga.sz.gov.cn" in domain:
        return "szga"
    if "gov.cn" in domain:
        return "govcn"
    if "flk.npc" in domain:
        return "flk"
    return "official"


def infer_candidate_fields(item: dict[str, Any]) -> dict[str, Any]:
    source_id = str(item.get("source_id") or "")
    title = str(item.get("title") or "")
    url = str(item.get("url") or item.get("source_url") or "")
    category = "时效性更新库"
    subcategory = "现行更新"
    tags = ["法规", "交通管理", "正式文件"]

    if "cases" in source_id or "案例" in title:
        category = "典型事故案例"
        subcategory = "违法诱因事故"
        tags = ["典型案例", "事故案例", "风险解释"]
    elif "accident" in source_id or "事故" in title:
        category = "交通事故核心"
        subcategory = "事故问答"
        tags = ["交通事故", "官方FAQ"]
    elif "violation" in source_id or "处罚" in title or "违法" in title:
        category = "交通违法判定与处罚"
        subcategory = "常见违法行为"
        tags = ["交通违法", "处罚", "官方FAQ"]
    elif "permit" in source_id or "通行证" in title or "限行" in title:
        category = "通行规则细则"
        subcategory = "通行证与预约通行"
        tags = ["通行规则", "限行", "官方FAQ"]
    elif "vehicle" in source_id or "driver" in source_id or "驾驶证" in title or "号牌" in title:
        category = "车辆与驾驶人管理"
        subcategory = "机动车登记年检报废"
        tags = ["车驾管", "官方FAQ"]
    elif "consultation" in source_id or "征求" in title:
        category = "时效性更新库"
        subcategory = "拟调整规则"
        tags = ["征求意见", "拟调整规则"]

    return {
        "category": category,
        "subcategory": subcategory,
        "tags": tags,
        "source_code": source_code_from_url(url),
    }


def load_source_index_items(index_dir: Path = SOURCE_INDEX_DIR) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for path in sorted(index_dir.glob("*/index.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        source_id = data.get("source_id") or path.parent.name
        source_name = data.get("source_name") or ""
        source_org = data.get("source_org") or ""
        for item in data.get("items") or []:
            if not isinstance(item, dict):
                continue
            row = dict(item)
            row["source_id"] = row.get("source_id") or source_id
            row["source_name"] = row.get("source_name") or source_name
            row["source_org"] = row.get("source_org") or source_org
            items.append(row)
    return items


def build_candidate_batch_from_source_indexes(
    max_items: int | None = None,
    *,
    recent_days: int | None = DEFAULT_RECENT_DAYS,
    exclude_existing_kb: bool = True,
    today: date | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    seen_urls: set[str] = set()
    existing_urls = _existing_kb_urls() if exclude_existing_kb else set()
    candidates: list[dict[str, Any]] = []
    today = today or _today()
    window_start = today - timedelta(days=max(1, recent_days or 1) - 1) if recent_days else None
    stats: dict[str, Any] = {
        "scanned_count": 0,
        "candidate_count": 0,
        "recent_days": recent_days,
        "window_start": window_start.isoformat() if window_start else None,
        "window_end": today.isoformat() if recent_days else None,
        "exclude_existing_kb": exclude_existing_kb,
        "skipped_missing_required": 0,
        "skipped_duplicate_in_batch": 0,
        "skipped_existing_kb": 0,
        "skipped_missing_publish_date": 0,
        "skipped_out_of_recent_window": 0,
    }
    for item in load_source_index_items():
        stats["scanned_count"] += 1
        url = str(item.get("url") or item.get("source_url") or "").strip()
        title = str(item.get("title") or "").strip()
        if not url or not title:
            stats["skipped_missing_required"] += 1
            continue
        normalized_url = _normalize_url(url)
        if normalized_url in seen_urls:
            stats["skipped_duplicate_in_batch"] += 1
            continue
        seen_urls.add(normalized_url)
        if exclude_existing_kb and normalized_url in existing_urls:
            stats["skipped_existing_kb"] += 1
            continue
        publish_date = _parse_publish_date(item.get("publish_date"))
        if recent_days:
            if publish_date is None:
                stats["skipped_missing_publish_date"] += 1
                continue
            assert window_start is not None
            if publish_date < window_start or publish_date > today:
                stats["skipped_out_of_recent_window"] += 1
                continue
        inferred = infer_candidate_fields(item)
        candidate = {
            "title": title,
            "source_code": inferred["source_code"],
            "source_org": item.get("source_org") or "",
            "source_url": url,
            "publish_date": publish_date.isoformat() if publish_date else item.get("publish_date"),
            "effective_date": None,
            "expire_date": None,
            "status": "现行",
            "category": inferred["category"],
            "subcategory": inferred["subcategory"],
            "tags": inferred["tags"],
            "summary": item.get("summary"),
            "source_index_id": item.get("source_id"),
        }
        candidate["candidate_id"] = candidate_id(candidate)
        candidates.append(candidate)
        if max_items and len(candidates) >= max_items:
            break
    stats["candidate_count"] = len(candidates)
    return candidates, stats


def build_candidates_from_source_indexes(
    max_items: int | None = None,
    *,
    recent_days: int | None = DEFAULT_RECENT_DAYS,
    exclude_existing_kb: bool = True,
) -> list[dict[str, Any]]:
    candidates, _ = build_candidate_batch_from_source_indexes(
        max_items=max_items,
        recent_days=recent_days,
        exclude_existing_kb=exclude_existing_kb,
    )
    return candidates


def sync_candidates_from_source_indexes(
    output_path: str | Path = DEFAULT_CANDIDATES_PATH,
    *,
    refresh_indexes: bool = False,
    max_items: int | None = None,
    max_sources: int | None = None,
    max_items_per_source: int | None = 30,
    recent_days: int | None = DEFAULT_RECENT_DAYS,
    exclude_existing_kb: bool = True,
) -> dict[str, Any]:
    refresh_result = None
    if refresh_indexes:
        refresh_result = refresh_source_indexes(
            max_sources=max_sources,
            max_items_per_source=max_items_per_source,
        )
    candidates, filter_stats = build_candidate_batch_from_source_indexes(
        max_items=max_items,
        recent_days=recent_days,
        exclude_existing_kb=exclude_existing_kb,
    )
    path = Path(output_path)
    if not path.is_absolute():
        path = ROOT / path
    payload = {
        "batch_name": "synced_from_official_source_indexes",
        "generated_at": datetime.now().isoformat(),
        "candidate_count": len(candidates),
        "filters": filter_stats,
        "documents": candidates,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "candidate_count": len(candidates),
        "output_path": str(path),
        "refresh": refresh_result,
        "filters": filter_stats,
    }


__all__ = [
    "DEFAULT_CANDIDATES_PATH",
    "DEFAULT_RECENT_DAYS",
    "DOCUMENTS_INDEX",
    "SOURCE_INDEX_DIR",
    "build_candidate_batch_from_source_indexes",
    "build_candidates_from_source_indexes",
    "candidate_id",
    "fetch_url_text",
    "load_candidates",
    "parse_official_index_items",
    "refresh_source_indexes",
    "sync_candidates_from_source_indexes",
    "write_jsonl",
]

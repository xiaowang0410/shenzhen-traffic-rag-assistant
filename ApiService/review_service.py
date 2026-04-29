from __future__ import annotations

import json
import re
from dataclasses import dataclass
from html.parser import HTMLParser
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

from KnowledgeBase.build_vector_index import validate_vector_store_reset_target
from KnowledgeBase.create_knowledge_base import create_knowledge_base
from KnowledgeBase.UpdatePipeline.date_extractor import apply_extracted_dates
from KnowledgeBase.UpdatePipeline.import_decider import AUTO_ACCEPT, AUTO_REJECT, QUARANTINE
from KnowledgeBase.UpdatePipeline.source_sync import DEFAULT_CANDIDATES_PATH, fetch_url_text, load_candidates, write_jsonl
from RagService.config import ROOT


REVIEW_DIR = ROOT / "data" / "review"
REVIEW_LOGS_DIR = REVIEW_DIR / "review_logs"
LLM_PASSED_DIR = REVIEW_DIR / "llm_passed"
QUARANTINE_DIR = REVIEW_DIR / "quarantine"
MANUAL_ACTIONS_DIR = REVIEW_DIR / "manual_actions"
IMPORTED_DIR = REVIEW_DIR / "imported_to_kb"
PIPELINE_RUNS_PATH = REVIEW_DIR / "pipeline_runs.jsonl"
DOCUMENTS_INDEX = ROOT / "data" / "kb" / "_indexes" / "documents.jsonl"
SOURCE_PAGE_DIR = ROOT / "data" / "source" / "official_pages"
KB_AUTHORITATIVE_DIR = ROOT / "data" / "kb" / "authoritative"
PIPELINE_COOLDOWN_DAYS = 3
PIPELINE_ACTION_LABELS = {
    "sync_sources": "搜索官网资料",
    "llm_review": "LLM 审核",
}


@dataclass(slots=True)
class ManualActionResult:
    candidate_id: str
    action: str
    path: str


@dataclass(slots=True)
class ImportReadyResult:
    ready_count: int
    imported_count: int
    skipped_count: int
    vector_mode: str
    kb_result: dict[str, Any]
    output_path: str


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


def _now() -> datetime:
    return datetime.now(ZoneInfo("Asia/Shanghai"))


def _parse_datetime(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        text = str(value).replace("Z", "+00:00")
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=ZoneInfo("Asia/Shanghai"))
    return parsed.astimezone(ZoneInfo("Asia/Shanghai"))


def _format_datetime(value: datetime | None) -> str | None:
    if value is None:
        return None
    return value.astimezone(ZoneInfo("Asia/Shanghai")).strftime("%Y-%m-%d %H:%M")


def _format_remaining(seconds: int) -> str:
    seconds = max(0, seconds)
    days, remainder = divmod(seconds, 86400)
    hours, remainder = divmod(remainder, 3600)
    minutes = max(1, remainder // 60) if seconds else 0
    parts: list[str] = []
    if days:
        parts.append(f"{days}天")
    if hours:
        parts.append(f"{hours}小时")
    if not parts and minutes:
        parts.append(f"{minutes}分钟")
    return "".join(parts) or "不到1分钟"


def _append_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _latest_logged_pipeline_run(action: str) -> dict[str, Any] | None:
    rows = [row for row in _read_jsonl(PIPELINE_RUNS_PATH) if row.get("action") == action and row.get("success")]
    return rows[-1] if rows else None


def _candidate_seed_generated_at() -> datetime | None:
    if not DEFAULT_CANDIDATES_PATH.exists():
        return None
    try:
        data = json.loads(DEFAULT_CANDIDATES_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    documents = data.get("documents") or data.get("candidates") or []
    candidate_count = int(data.get("candidate_count") or len(documents))
    if candidate_count <= 0:
        return None
    generated_at = _parse_datetime(data.get("generated_at"))
    if generated_at:
        return generated_at
    return datetime.fromtimestamp(DEFAULT_CANDIDATES_PATH.stat().st_mtime, tz=ZoneInfo("Asia/Shanghai"))


def _latest_real_llm_review_at() -> datetime | None:
    latest: datetime | None = None
    for path in sorted(REVIEW_LOGS_DIR.glob("*.jsonl")):
        for row in _read_jsonl(path):
            if not _has_real_llm_review(row):
                continue
            reviewed_at = _parse_datetime(row.get("reviewed_at"))
            if reviewed_at and (latest is None or reviewed_at > latest):
                latest = reviewed_at
    return latest


def _last_pipeline_run_at(action: str) -> datetime | None:
    logged = _latest_logged_pipeline_run(action)
    if logged:
        logged_at = _parse_datetime(logged.get("finished_at"))
        if logged_at:
            return logged_at
    if action == "sync_sources":
        return _candidate_seed_generated_at()
    if action == "llm_review":
        return _latest_real_llm_review_at()
    return None


def get_pipeline_action_status(action: str) -> dict[str, Any]:
    label = PIPELINE_ACTION_LABELS.get(action, action)
    last_run_at = _last_pipeline_run_at(action)
    cooldown = timedelta(days=PIPELINE_COOLDOWN_DAYS)
    if last_run_at is None:
        return {
            "action": action,
            "label": label,
            "can_run": True,
            "last_run_at": None,
            "next_available_at": None,
            "remaining_seconds": 0,
            "remaining_text": "",
            "message": f"{label}可以执行。",
        }

    next_available_at = last_run_at + cooldown
    remaining_seconds = int((next_available_at - _now()).total_seconds())
    can_run = remaining_seconds <= 0
    message = (
        f"{label}可以执行。"
        if can_run
        else f"{label}三天内只能执行一次，请在 {_format_datetime(next_available_at)} 后再试，约还需 {_format_remaining(remaining_seconds)}。"
    )
    return {
        "action": action,
        "label": label,
        "can_run": can_run,
        "last_run_at": _format_datetime(last_run_at),
        "next_available_at": _format_datetime(next_available_at),
        "remaining_seconds": max(0, remaining_seconds),
        "remaining_text": "" if can_run else _format_remaining(remaining_seconds),
        "message": message,
    }


def get_pipeline_status() -> dict[str, Any]:
    return {
        "cooldown_days": PIPELINE_COOLDOWN_DAYS,
        "actions": {
            action: get_pipeline_action_status(action)
            for action in ("sync_sources", "llm_review")
        },
    }


def record_pipeline_run(action: str, result: dict[str, Any]) -> None:
    payload = {
        "action": action,
        "success": True,
        "finished_at": _now().isoformat(),
        "result": result,
    }
    _append_jsonl(PIPELINE_RUNS_PATH, [payload])


class HTMLTextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style", "noscript"}:
            self._skip_depth += 1
        if tag in {"p", "br", "div", "li", "tr", "h1", "h2", "h3", "h4"}:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style", "noscript"} and self._skip_depth:
            self._skip_depth -= 1
        if tag in {"p", "li", "tr", "h1", "h2", "h3", "h4"}:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip_depth and data.strip():
            self.parts.append(data.strip())

    def text(self) -> str:
        raw = "\n".join(self.parts)
        raw = re.sub(r"[ \t\r\f\v]+", " ", raw)
        raw = re.sub(r"\n{3,}", "\n\n", raw)
        return raw.strip()


def _latest_action_by_candidate() -> dict[str, dict[str, Any]]:
    actions: dict[str, dict[str, Any]] = {}
    for path in sorted(MANUAL_ACTIONS_DIR.glob("*.jsonl")):
        for row in _read_jsonl(path):
            candidate_id = str(row.get("candidate_id") or "")
            if candidate_id:
                actions[candidate_id] = row
    return actions


def _latest_imported_ids() -> set[str]:
    imported: set[str] = set()
    for path in sorted(IMPORTED_DIR.glob("*.jsonl")):
        for row in _read_jsonl(path):
            candidate_id = str(row.get("candidate_id") or "")
            if candidate_id:
                imported.add(candidate_id)
    return imported


def _existing_source_urls() -> set[str]:
    urls: set[str] = set()
    for row in _read_jsonl(DOCUMENTS_INDEX):
        url = row.get("source_url")
        if url:
            urls.add(_normalize_url(str(url)))
    return urls


def _normalize_url(url: str) -> str:
    parsed = urlparse(url.strip())
    return parsed._replace(fragment="", query="").geturl().rstrip("/")


def _record_id(record: dict[str, Any]) -> str:
    candidate = record.get("candidate") or {}
    return str(record.get("candidate_id") or candidate.get("candidate_id") or "")


def _normalize_review_record(record: dict[str, Any], *, status: str = "pending") -> dict[str, Any]:
    candidate = record.get("candidate") or {}
    decision = record.get("decision") or {}
    rule_validation = record.get("rule_validation") or {}
    llm_review = record.get("llm_review") or {}
    risk_review = record.get("risk_review") or {}
    consistency = record.get("consistency") or {}
    candidate_id = _record_id(record)
    confidence = float(llm_review.get("confidence") or 0.0)
    should_import = llm_review.get("should_import")
    risk_level = str(risk_review.get("risk_level") or "")
    llm_reviewed = _has_real_llm_review(record)
    if not llm_reviewed:
        suggestion_label = "未进行 LLM 审核"
    elif should_import is True:
        suggestion_label = "建议入库"
    elif should_import is False:
        suggestion_label = "不建议入库"
    else:
        suggestion_label = "未给出建议"
    status_labels = {
        "pending": "待人工审核",
        "pending_llm": "待 LLM 审核",
        "llm_approved": "LLM 默认通过",
        "llm_rejected": "LLM 未通过",
        "rule_rejected": "规则拦截",
        "approve": "人工通过",
        "reject": "人工拒绝",
        "quarantine": "人工隔离",
    }
    return {
        "candidate_id": candidate_id,
        "status": status,
        "status_label": status_labels.get(status, status),
        "title": candidate.get("title") or "",
        "source_org": candidate.get("source_org") or "",
        "source_url": candidate.get("source_url") or "",
        "publish_date": candidate.get("publish_date"),
        "effective_date": candidate.get("effective_date"),
        "expire_date": candidate.get("expire_date"),
        "category": candidate.get("category") or "",
        "subcategory": candidate.get("subcategory") or "",
        "tags": candidate.get("tags") or [],
        "decision": decision.get("decision") or "",
        "decision_reasons": decision.get("reasons") or [],
        "confidence": confidence,
        "confidence_label": f"{confidence * 100:.0f}%" if llm_reviewed else "未审核",
        "llm_reviewed": llm_reviewed,
        "llm_should_import": should_import,
        "llm_suggestion_label": suggestion_label,
        "risk_level": risk_level,
        "risk_level_label": risk_level or "未评估",
        "rule_validation": rule_validation,
        "llm_review": llm_review,
        "risk_review": risk_review,
        "consistency": consistency,
        "candidate": candidate,
        "reviewed_at": record.get("reviewed_at"),
    }


def _is_ready_for_kb(record: dict[str, Any], action: dict[str, Any] | None) -> bool:
    if action:
        action_name = str(action.get("action") or "")
        if action_name == "approve":
            return True
        if action_name in {"reject", "quarantine"}:
            return False
    return _has_real_llm_review(record) and _decision_name(record) == AUTO_ACCEPT


def _decision_name(record: dict[str, Any]) -> str:
    decision = record.get("decision") or {}
    return str(decision.get("decision") or "")


def _default_status_for_record(record: dict[str, Any], fallback: str) -> str:
    decision = _decision_name(record)
    if decision == AUTO_ACCEPT:
        return "llm_approved"
    if decision == AUTO_REJECT:
        return "llm_rejected" if _has_real_llm_review(record) else "rule_rejected"
    if decision == QUARANTINE:
        return "pending"
    return fallback


def _has_real_llm_review(record: dict[str, Any]) -> bool:
    llm_review = record.get("llm_review") or {}
    if not llm_review:
        return False
    if llm_review.get("document_type") == "not_reviewed":
        return False
    if str(llm_review.get("reason") or "").startswith("LLM review not run"):
        return False
    return "should_import" in llm_review or "confidence" in llm_review


def _load_latest_records_from(directory: Path) -> dict[str, dict[str, Any]]:
    records_by_id: dict[str, dict[str, Any]] = {}
    for path in sorted(directory.glob("*.jsonl"), reverse=True):
        for record in _read_jsonl(path):
            candidate_id = _record_id(record)
            if candidate_id and candidate_id not in records_by_id:
                records_by_id[candidate_id] = record
    return records_by_id


def _load_source_candidate_records() -> dict[str, dict[str, Any]]:
    records_by_id: dict[str, dict[str, Any]] = {}
    for candidate in load_candidates():
        candidate_id = str(candidate.get("candidate_id") or "")
        if not candidate_id:
            continue
        records_by_id[candidate_id] = {
            "candidate_id": candidate_id,
            "reviewed_at": None,
            "candidate": candidate,
            "rule_validation": {},
            "llm_review": {},
            "risk_review": {},
            "consistency": {},
            "decision": {"decision": "source_candidate", "reasons": []},
        }
    return records_by_id


def _records_with_actions(
    records_by_id: dict[str, dict[str, Any]],
    *,
    include_processed: bool,
    default_status: str = "pending",
) -> list[dict[str, Any]]:
    actions = _latest_action_by_candidate()
    items: list[dict[str, Any]] = []
    for candidate_id, record in records_by_id.items():
        action = actions.get(candidate_id)
        if action and not include_processed:
            continue
        status = str(action.get("action")) if action else _default_status_for_record(record, default_status)
        if not action and _is_ready_for_kb(record, None):
            status = "llm_approved"
        item = _normalize_review_record(record, status=status)
        item["manual_action"] = action
        items.append(item)
    return items


def list_manual_review_candidates(*, include_processed: bool = False) -> list[dict[str, Any]]:
    records_by_id = {
        candidate_id: record
        for candidate_id, record in _load_latest_records_from(QUARANTINE_DIR).items()
        if _decision_name(record) == QUARANTINE
    }
    return _records_with_actions(records_by_id, include_processed=include_processed)


def list_review_candidates(*, view: str = "manual", include_processed: bool = False) -> list[dict[str, Any]]:
    if view == "source":
        reviewed_ids = set(_load_latest_records_from(REVIEW_LOGS_DIR))
        records_by_id = {
            candidate_id: record
            for candidate_id, record in _load_source_candidate_records().items()
            if include_processed or candidate_id not in reviewed_ids
        }
        return _records_with_actions(records_by_id, include_processed=include_processed, default_status="pending_llm")

    if view == "manual":
        return list_manual_review_candidates(include_processed=include_processed)

    records_by_id = _load_latest_records_from(REVIEW_LOGS_DIR)
    actions = _latest_action_by_candidate()
    if view == "llm":
        records_by_id = {
            candidate_id: record
            for candidate_id, record in records_by_id.items()
            if _has_real_llm_review(record)
        }
    elif view == "llm_passed":
        records_by_id = {
            candidate_id: record
            for candidate_id, record in records_by_id.items()
            if _has_real_llm_review(record) and _decision_name(record) == AUTO_ACCEPT
        }
    elif view == "llm_failed":
        records_by_id = {
            candidate_id: record
            for candidate_id, record in records_by_id.items()
            if _has_real_llm_review(record) and _decision_name(record) == AUTO_REJECT
        }
    elif view == "rule_rejected":
        records_by_id = {
            candidate_id: record
            for candidate_id, record in records_by_id.items()
            if not _has_real_llm_review(record) and _decision_name(record) == AUTO_REJECT
        }
    elif view == "ready":
        include_processed = True
        source_records_by_id = _load_source_candidate_records()
        for candidate_id, record in source_records_by_id.items():
            if candidate_id not in records_by_id and actions.get(candidate_id, {}).get("action") == "approve":
                records_by_id[candidate_id] = record
        imported_ids = _latest_imported_ids()
        existing_urls = _existing_source_urls()
        records_by_id = {
            candidate_id: record
            for candidate_id, record in records_by_id.items()
            if candidate_id not in imported_ids
            and _normalize_url(str((record.get("candidate") or {}).get("source_url") or "")) not in existing_urls
            and _is_ready_for_kb(record, actions.get(candidate_id))
        }
    elif view == "all":
        pass
    else:
        records_by_id = _load_latest_records_from(QUARANTINE_DIR)

    default_status = "llm_rejected" if view == "llm_failed" else "pending"
    return _records_with_actions(records_by_id, include_processed=include_processed, default_status=default_status)


def review_summary() -> dict[str, int]:
    all_records = list_review_candidates(view="all", include_processed=True)
    manual_records = list_review_candidates(view="manual", include_processed=True)
    ready_records = list_review_candidates(view="ready", include_processed=True)
    source_records = list_review_candidates(view="source", include_processed=False)
    total_ids = {
        str(item.get("candidate_id") or "")
        for item in [*all_records, *manual_records, *source_records]
        if item.get("candidate_id")
    }
    actions = _latest_action_by_candidate().values()
    return {
        "total": len(total_ids),
        "source_candidates": len(source_records),
        "pending": sum(1 for item in manual_records if item["status"] == "pending"),
        "llm_reviewed": sum(1 for item in all_records if item.get("llm_reviewed")),
        "llm_passed": sum(1 for item in all_records if item.get("decision") == AUTO_ACCEPT),
        "llm_failed": sum(
            1
            for item in all_records
            if item.get("decision") == AUTO_REJECT and item.get("llm_reviewed")
        ),
        "rule_rejected": sum(
            1
            for item in all_records
            if item.get("decision") == AUTO_REJECT and not item.get("llm_reviewed")
        ),
        "ready": len(ready_records),
        "approved": sum(1 for action in actions if action.get("action") == "approve"),
        "rejected": sum(1 for action in actions if action.get("action") == "reject"),
        "quarantined": sum(1 for action in actions if action.get("action") == "quarantine"),
    }


def get_manual_review_candidate(candidate_id: str) -> dict[str, Any] | None:
    for item in list_review_candidates(view="all", include_processed=True):
        if item["candidate_id"] == candidate_id:
            return item
    for item in list_review_candidates(view="source", include_processed=True):
        if item["candidate_id"] == candidate_id:
            return item
    for item in list_manual_review_candidates(include_processed=True):
        if item["candidate_id"] == candidate_id:
            return item
    return None


def save_manual_action(candidate_id: str, action: str, reviewer: str = "local_user", note: str = "") -> ManualActionResult:
    candidate = get_manual_review_candidate(candidate_id)
    if candidate is None:
        raise KeyError(candidate_id)
    MANUAL_ACTIONS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S")
    payload = {
        "candidate_id": candidate_id,
        "action": action,
        "reviewer": reviewer,
        "note": note,
        "acted_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "candidate": candidate["candidate"],
        "previous_decision": candidate["decision"],
        "previous_reasons": candidate["decision_reasons"],
    }
    path = MANUAL_ACTIONS_DIR / f"{stamp}_{action}_{candidate_id}.jsonl"
    write_jsonl(path, [payload])
    return ManualActionResult(candidate_id=candidate_id, action=action, path=str(path))


def _safe_part(value: str, max_length: int = 80) -> str:
    value = re.sub(r'[<>:"/\\|?*\s]+', "_", value.strip())
    value = re.sub(r"_+", "_", value).strip("._ ")
    return (value or "untitled")[:max_length]


def _candidate_canonical_name(candidate: dict[str, Any]) -> str:
    url = str(candidate.get("source_url") or "")
    match = re.search(r"post[_/-](\d+)|content/(\d+)", url)
    post_id = next((item for item in (match.groups() if match else []) if item), None) or "unknown"
    publish_date = str(candidate.get("publish_date") or datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y-%m-%d"))
    source_code = str(candidate.get("source_code") or "official")
    title = _safe_part(str(candidate.get("title") or "未命名资料"))
    return f"{publish_date}__{source_code}__{post_id}__{title}"


def _fetch_page_text(url: str) -> tuple[str, str]:
    html, _ = fetch_url_text(url, timeout=30)
    parser = HTMLTextExtractor()
    parser.feed(html)
    return html, parser.text()


def _content_markdown(candidate: dict[str, Any], body: str) -> str:
    tags = "、".join(str(item) for item in candidate.get("tags") or [])
    summary = str(candidate.get("summary") or "")
    if not body.strip():
        body = summary or str(candidate.get("title") or "")
    return "\n".join(
        [
            f"# {candidate.get('title') or ''}",
            "",
            f"- 来源部门：{candidate.get('source_org') or ''}",
            f"- 来源链接：{candidate.get('source_url') or ''}",
            f"- 发布日期：{candidate.get('publish_date') or '未标注'}",
            f"- 生效日期：{candidate.get('effective_date') or '未标注'}",
            f"- 失效日期：{candidate.get('expire_date') or '未标注'}",
            f"- 状态：{candidate.get('status') or '现行'}",
            f"- 标签：{tags}",
            "",
            "## 摘要",
            summary or "无",
            "",
            "## 正文",
            body.strip(),
            "",
            "## 附件说明",
            "本条由更新审核流程导入，未发现本地附件。",
            "",
        ]
    )


def _candidate_for_import(item: dict[str, Any]) -> dict[str, Any]:
    candidate = dict(item["candidate"])
    llm_review = item.get("llm_review") or {}
    for key in ("category", "subcategory", "status"):
        value = llm_review.get(key)
        if value:
            candidate[key] = value
    if llm_review.get("tags"):
        candidate["tags"] = llm_review["tags"]
    return candidate


def _normalize_vector_mode(vector_mode: str) -> str:
    if vector_mode not in {"incremental", "skip", "rebuild"}:
        raise ValueError(f"Unsupported vector_mode: {vector_mode}")
    return vector_mode


def import_ready_candidates_to_kb(*, vector_mode: str = "incremental") -> ImportReadyResult:
    vector_mode = _normalize_vector_mode(vector_mode)
    if vector_mode == "rebuild":
        validate_vector_store_reset_target()
    ready_items = list_review_candidates(view="ready", include_processed=True)
    existing_urls = _existing_source_urls()
    imported_records: list[dict[str, Any]] = []
    imported_log_rows: list[dict[str, Any]] = []
    skipped = 0

    for item in ready_items:
        candidate = _candidate_for_import(item)
        source_url = str(candidate.get("source_url") or "")
        if not source_url or _normalize_url(source_url) in existing_urls:
            skipped += 1
            continue

        canonical_name = _candidate_canonical_name(candidate)
        category = _safe_part(str(candidate.get("category") or "时效性更新库"))
        subcategory = _safe_part(str(candidate.get("subcategory") or "现行更新"))
        document_dir = KB_AUTHORITATIVE_DIR / category / subcategory / canonical_name
        page_dir = SOURCE_PAGE_DIR / canonical_name
        document_dir.mkdir(parents=True, exist_ok=True)
        page_dir.mkdir(parents=True, exist_ok=True)

        try:
            html, body = _fetch_page_text(source_url)
        except Exception:
            html = ""
            body = str(candidate.get("summary") or candidate.get("title") or "")
        candidate, date_extraction = apply_extracted_dates(candidate, body)
        (page_dir / "page.html").write_text(html, encoding="utf-8", errors="ignore")
        (document_dir / "content.md").write_text(_content_markdown(candidate, body), encoding="utf-8")

        metadata = {
            "title": candidate.get("title") or canonical_name,
            "source": {"org": candidate.get("source_org") or "", "url": source_url},
            "dates": {
                "publish": candidate.get("publish_date"),
                "effective": candidate.get("effective_date"),
                "expire": candidate.get("expire_date"),
            },
            "status": candidate.get("status") or "现行",
            "tags": candidate.get("tags") or [],
            "summary": candidate.get("summary") or "",
            "date_extraction": date_extraction.to_json(),
        }
        (document_dir / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

        record = {
            "canonical_name": canonical_name,
            "title": candidate.get("title") or canonical_name,
            "category": candidate.get("category") or "时效性更新库",
            "subcategory": candidate.get("subcategory") or "现行更新",
            "status": candidate.get("status") or "现行",
            "tags": candidate.get("tags") or [],
            "source_org": candidate.get("source_org") or "",
            "source_url": source_url,
            "publish_date": candidate.get("publish_date"),
            "effective_date": candidate.get("effective_date"),
            "expire_date": candidate.get("expire_date"),
            "path": str(document_dir),
            "page_path": str(page_dir / "page.html"),
            "attachment_paths": [],
            "date_extraction": date_extraction.to_json(),
        }
        imported_records.append(record)
        imported_log_rows.append(
            {
                "candidate_id": item["candidate_id"],
                "canonical_name": canonical_name,
                "source_url": source_url,
                "imported_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
                "candidate": candidate,
                "date_extraction": date_extraction.to_json(),
            }
        )
        existing_urls.add(_normalize_url(source_url))

    if imported_records:
        _append_jsonl(DOCUMENTS_INDEX, imported_records)

    if imported_records:
        if vector_mode == "skip":
            kb_result = create_knowledge_base(build_vector=False).to_json()
        elif vector_mode == "incremental":
            kb_result = create_knowledge_base(build_vector=True, reset_vector=False).to_json()
        else:
            kb_result = create_knowledge_base(build_vector=True, reset_vector=True).to_json()
    else:
        kb_result = {"skipped_reason": "no_new_ready_candidates"}
    IMPORTED_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S")
    output_path = IMPORTED_DIR / f"{stamp}_imported_to_kb.jsonl"
    write_jsonl(output_path, imported_log_rows)
    return ImportReadyResult(
        ready_count=len(ready_items),
        imported_count=len(imported_records),
        skipped_count=skipped,
        vector_mode=vector_mode,
        kb_result=kb_result,
        output_path=str(output_path),
    )


__all__ = [
    "ManualActionResult",
    "ImportReadyResult",
    "get_manual_review_candidate",
    "get_pipeline_action_status",
    "get_pipeline_status",
    "import_ready_candidates_to_kb",
    "list_manual_review_candidates",
    "list_review_candidates",
    "record_pipeline_run",
    "review_summary",
    "save_manual_action",
]

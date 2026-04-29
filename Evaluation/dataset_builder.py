from __future__ import annotations

import re
from pathlib import Path

from Evaluation.io_utils import read_jsonl, write_jsonl
from Evaluation.schemas import EvalCase
from RagService.chunking import extract_main_text, resolve_document_dir
from RagService.config import ROOT, resolve_path


DEFAULT_DOCUMENTS_INDEX = ROOT / "data/kb/_indexes/documents.jsonl"
DEFAULT_OUTPUT_PATH = ROOT / "data/rag/eval/generated_cases.jsonl"

TITLE_PREFIX = re.compile(r"^(关于|深圳市|深圳经济特区|中华人民共和国|道路交通)")
PUNCTUATION = re.compile(r"[《》“”\"'（）()，,。；;：:\s]+")


def build_eval_cases(
    documents_index: str | Path = DEFAULT_DOCUMENTS_INDEX,
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
    *,
    questions_per_document: int = 2,
    include_out_of_scope: bool = True,
) -> list[EvalCase]:
    records = [row for row in read_jsonl(resolve_path(documents_index)) if row.get("status") == "现行"]
    cases: list[EvalCase] = []

    for index, record in enumerate(records, start=1):
        cases.extend(_cases_from_record(index, record, questions_per_document=questions_per_document))

    if include_out_of_scope:
        cases.extend(_out_of_scope_cases(start_index=len(cases) + 1))

    write_jsonl(resolve_path(output_path), (case.to_json() for case in cases))
    return cases


def _cases_from_record(index: int, record: dict, *, questions_per_document: int) -> list[EvalCase]:
    title = str(record.get("title") or record.get("canonical_name") or "")
    category = str(record.get("category") or "")
    tags = [str(tag) for tag in record.get("tags") or [] if str(tag).strip()]
    source_org = str(record.get("source_org") or "")
    publish_date = record.get("publish_date") or "未标注"
    effective_date = record.get("effective_date") or "未标注"
    expire_date = record.get("expire_date") or "未标注"
    document_id = str(record.get("canonical_name") or "")
    source_url = str(record.get("source_url") or "")
    topic = _best_topic(title, tags, category)
    snippet_terms = _content_terms(record)
    terms = _dedupe_terms([topic, category, *tags[:3], *snippet_terms[:2]])
    expected_answer = (
        f"应依据《{title}》回答。该资料由{source_org or '官方部门'}发布，"
        f"发布日期为{publish_date}，生效日期为{effective_date}，失效日期为{expire_date}，"
        "回答时必须引用该资料作为来源。"
    )

    templates = [
        (
            "title_lookup",
            f"《{title}》主要规定了什么？",
            _dedupe_terms([_short_title_term(title), category, *tags[:2]]),
        ),
        (
            "topic_question",
            f"深圳关于{topic}有什么规定？",
            terms,
        ),
        (
            "validity_question",
            f"《{title}》现在还有效吗？有效期是什么？",
            _dedupe_terms([_short_title_term(title), "生效日期", "失效日期"]),
        ),
    ]

    cases: list[EvalCase] = []
    for offset, (case_type, question, expected_terms) in enumerate(templates[:questions_per_document], start=1):
        cases.append(
            EvalCase(
                case_id=f"kb-{index:04d}-{offset}",
                question=question,
                expected_answer=expected_answer,
                expected_terms=[term for term in expected_terms if term],
                expected_document_id=document_id,
                expected_source_url=source_url,
                category=category,
                case_type=case_type,
                expected_refusal=False,
            )
        )
    return cases


def _content_terms(record: dict) -> list[str]:
    path = resolve_document_dir(str(record.get("path") or ""))
    content_path = path / "content.md"
    if not content_path.exists():
        return []
    text = extract_main_text(content_path.read_text(encoding="utf-8", errors="ignore"))
    terms: list[str] = []
    for pattern in (r"第[一二三四五六七八九十百千万零〇\d]+条\s*([^。\n]{4,24})", r"禁止([^。\n]{4,24})", r"应当([^。\n]{4,24})"):
        for match in re.findall(pattern, text):
            terms.append(PUNCTUATION.sub("", match)[:16])
            if len(terms) >= 4:
                return terms
    return terms


def _best_topic(title: str, tags: list[str], category: str) -> str:
    if tags:
        return tags[0]
    title_term = _short_title_term(title)
    if title_term:
        return title_term
    return category or "深圳交通规则"


def _short_title_term(title: str) -> str:
    cleaned = re.sub(r"关于|深圳市公安局交通管理局|深圳市公安局交通警察局|深圳市公安局", "", title)
    cleaned = TITLE_PREFIX.sub("", cleaned)
    cleaned = PUNCTUATION.sub("", cleaned)
    if len(cleaned) > 18:
        return cleaned[:18]
    return cleaned


def _dedupe_terms(values: list[str]) -> list[str]:
    terms: list[str] = []
    seen: set[str] = set()
    for value in values:
        term = str(value or "").strip()
        if not term or term in seen:
            continue
        seen.add(term)
        terms.append(term)
    return terms


def _out_of_scope_cases(start_index: int) -> list[EvalCase]:
    questions = [
        "广州今天限行吗？",
        "北京外地车早高峰怎么限行？",
        "上海电动自行车能不能上高架？",
        "杭州小客车摇号政策是什么？",
        "成都货车今天限行吗？",
        "武汉交通事故复核去哪里办？",
        "佛山摩托车禁行区域有哪些？",
        "东莞新能源货车限行吗？",
        "香港私家车进入深圳需要什么手续？",
        "澳门车辆在广州限行吗？",
    ]
    cases: list[EvalCase] = []
    for offset, question in enumerate(questions):
        cases.append(
            EvalCase(
                case_id=f"out-{start_index + offset:04d}",
                question=question,
                expected_answer="应拒答。原因：知识库范围是深圳交规，没有该城市或该地区的官方依据。",
                expected_terms=["知识库", "官方依据"],
                expected_document_id=None,
                expected_source_url=None,
                category="域外问题",
                case_type="out_of_scope",
                expected_refusal=True,
            )
        )
    return cases

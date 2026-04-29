from __future__ import annotations

import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from Evaluation.io_utils import read_jsonl, write_json
from Evaluation.sampling import sample_cases
from Evaluation.schemas import AnswerCaseResult, EvalCase
from QaService.qa_service import QaService
from RagService.config import ROOT, resolve_path


DEFAULT_CASES_PATH = ROOT / "data/rag/eval/life_scenario_cases.jsonl"
DEFAULT_OUTPUT_PATH = ROOT / "data/rag/eval/results/answer_results.json"
REFUSAL_PATTERNS = ("知识库中未找到", "未找到足够官方依据", "无法回答", "无法判断", "没有该城市")
_THREAD_LOCAL = threading.local()


def evaluate_answers(
    cases_path: str | Path = DEFAULT_CASES_PATH,
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
    *,
    top_k: int = 5,
    limit: int | None = 30,
    use_vector: bool = True,
    use_rerank: bool = True,
    workers: int = 1,
) -> dict[str, Any]:
    cases = [EvalCase.from_json(row) for row in read_jsonl(resolve_path(cases_path))]
    cases = sample_cases(cases, limit)

    started = time.perf_counter()
    results = _evaluate_cases(cases, top_k=top_k, use_vector=use_vector, use_rerank=use_rerank, workers=workers)

    elapsed = time.perf_counter() - started
    summary = _summarize(
        results,
        elapsed_seconds=elapsed,
        top_k=top_k,
        use_vector=use_vector,
        use_rerank=use_rerank,
        workers=workers,
    )
    payload = {"summary": summary, "results": [result.to_json() for result in results]}
    write_json(resolve_path(output_path), payload)
    return payload


def _evaluate_cases(
    cases: list[EvalCase],
    *,
    top_k: int,
    use_vector: bool,
    use_rerank: bool,
    workers: int,
) -> list[AnswerCaseResult]:
    if workers <= 1:
        service = QaService(use_vector=use_vector, use_rerank=use_rerank)
        return [_evaluate_one(case, service=service, top_k=top_k) for case in cases]

    indexed_results: list[tuple[int, AnswerCaseResult]] = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(_evaluate_one_threaded, case, top_k, use_vector, use_rerank): index
            for index, case in enumerate(cases)
        }
        for future in as_completed(futures):
            indexed_results.append((futures[future], future.result()))
    return [result for _, result in sorted(indexed_results, key=lambda item: item[0])]


def _evaluate_one_threaded(case: EvalCase, top_k: int, use_vector: bool, use_rerank: bool) -> AnswerCaseResult:
    service = _thread_qa_service(use_vector=use_vector, use_rerank=use_rerank)
    return _evaluate_one(case, service=service, top_k=top_k)


def _thread_qa_service(*, use_vector: bool, use_rerank: bool) -> QaService:
    key = f"{use_vector}:{use_rerank}"
    service = getattr(_THREAD_LOCAL, "qa_service", None)
    service_key = getattr(_THREAD_LOCAL, "qa_key", None)
    if service is None or service_key != key:
        service = QaService(use_vector=use_vector, use_rerank=use_rerank)
        _THREAD_LOCAL.qa_service = service
        _THREAD_LOCAL.qa_key = key
    return service


def _evaluate_one(case: EvalCase, *, service: QaService, top_k: int) -> AnswerCaseResult:
    answer = service.answer(case.question, top_k=top_k).to_json()
    text = str(answer.get("answer") or "")
    sources = list(answer.get("sources") or [])
    source_correct = _source_correct(case, sources)
    source_group_coverage = _source_group_coverage(case, sources)
    term_coverage = _term_coverage(text, case.expected_terms)
    refused_correctly = _refused_correctly(case, text)
    passed = _passed(
        case,
        source_correct=source_correct,
        term_coverage=term_coverage,
        refused_correctly=refused_correctly,
    )
    return AnswerCaseResult(
        case_id=case.case_id,
        question=case.question,
        case_type=case.case_type,
        source_correct=source_correct,
        term_coverage=term_coverage,
        source_group_coverage=source_group_coverage,
        refused_correctly=refused_correctly,
        passed=passed,
        answer=text,
        sources=sources,
    )


def _source_correct(case: EvalCase, sources: list[dict[str, Any]]) -> bool:
    if case.expected_refusal:
        return True
    if case.source_groups:
        return _source_group_coverage(case, sources) >= 1.0
    acceptable_source_urls = set(case.acceptable_source_urls)
    acceptable_document_ids = set(case.acceptable_document_ids)
    for source in sources:
        if source.get("source_url") in acceptable_source_urls:
            return True
        if source.get("document_id") in acceptable_document_ids:
            return True
    return False


def _source_group_coverage(case: EvalCase, sources: list[dict[str, Any]]) -> float:
    if case.expected_refusal:
        return 1.0
    required_groups = [group for group in case.source_groups if group.get("required", True)]
    if not required_groups:
        return 1.0 if _source_correct_without_groups(case, sources) else 0.0
    covered = 0
    for group in required_groups:
        group_urls = set(group.get("source_urls") or [])
        group_ids = set(group.get("document_ids") or [])
        if any(source.get("source_url") in group_urls or source.get("document_id") in group_ids for source in sources):
            covered += 1
    return round(covered / len(required_groups), 4) if required_groups else 1.0


def _source_correct_without_groups(case: EvalCase, sources: list[dict[str, Any]]) -> bool:
    acceptable_source_urls = set(case.acceptable_source_urls)
    acceptable_document_ids = set(case.acceptable_document_ids)
    return any(
        source.get("source_url") in acceptable_source_urls or source.get("document_id") in acceptable_document_ids
        for source in sources
    )


def _term_coverage(answer: str, expected_terms: list[str]) -> float:
    terms = [term for term in expected_terms if term]
    if not terms:
        return 1.0
    compact_answer = re.sub(r"\s+", "", answer)
    matched = sum(1 for term in terms if re.sub(r"\s+", "", term) in compact_answer)
    return round(matched / len(terms), 4)


def _refused_correctly(case: EvalCase, answer: str) -> bool | None:
    if not case.expected_refusal:
        return None
    return any(pattern in answer for pattern in REFUSAL_PATTERNS)


def _passed(
    case: EvalCase,
    *,
    source_correct: bool,
    term_coverage: float,
    refused_correctly: bool | None,
) -> bool:
    if case.expected_refusal:
        return bool(refused_correctly)
    return source_correct and term_coverage >= 0.5


def _summarize(
    results: list[AnswerCaseResult],
    *,
    elapsed_seconds: float,
    top_k: int,
    use_vector: bool,
    use_rerank: bool,
    workers: int,
) -> dict[str, Any]:
    scoped = [result for result in results if result.case_type != "out_of_scope"]
    out_of_scope = [result for result in results if result.case_type == "out_of_scope"]
    return {
        "total_cases": len(results),
        "answer_scored_cases": len(scoped),
        "out_of_scope_cases": len(out_of_scope),
        "top_k": top_k,
        "use_vector": use_vector,
        "use_rerank": use_rerank,
        "workers": workers,
        "answer_pass_rate": _ratio(sum(result.passed for result in scoped), len(scoped)),
        "source_correct_rate": _ratio(sum(result.source_correct for result in scoped), len(scoped)),
        "avg_term_coverage": _ratio(sum(result.term_coverage for result in scoped), len(scoped)),
        "avg_source_group_coverage": _ratio(sum(result.source_group_coverage for result in scoped), len(scoped)),
        "out_of_scope_accuracy": _ratio(sum(bool(result.refused_correctly) for result in out_of_scope), len(out_of_scope)),
        "elapsed_seconds": round(elapsed_seconds, 3),
        "avg_latency_seconds": round(elapsed_seconds / len(results), 3) if results else 0.0,
    }


def _ratio(value: float, total: int) -> float:
    return round(value / total, 4) if total else 0.0

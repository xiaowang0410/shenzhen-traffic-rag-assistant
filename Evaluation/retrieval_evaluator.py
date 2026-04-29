from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from Evaluation.io_utils import read_jsonl, write_json
from Evaluation.sampling import sample_cases
from Evaluation.schemas import EvalCase, RetrievalCaseResult
from RagService.config import ROOT, resolve_path
from RetrieveService.retriever_service import RetrieverService


DEFAULT_CASES_PATH = ROOT / "data/rag/eval/life_scenario_cases.jsonl"
DEFAULT_OUTPUT_PATH = ROOT / "data/rag/eval/results/retrieval_results.json"
_THREAD_LOCAL = threading.local()


def evaluate_retrieval(
    cases_path: str | Path = DEFAULT_CASES_PATH,
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
    *,
    top_k: int = 5,
    limit: int | None = None,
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
) -> list[RetrievalCaseResult]:
    if workers <= 1:
        service = RetrieverService(use_vector=use_vector, use_rerank=use_rerank)
        return [_evaluate_one(case, service=service, top_k=top_k) for case in cases]

    indexed_results: list[tuple[int, RetrievalCaseResult]] = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(_evaluate_one_threaded, case, top_k, use_vector, use_rerank): index
            for index, case in enumerate(cases)
        }
        for future in as_completed(futures):
            indexed_results.append((futures[future], future.result()))
    return [result for _, result in sorted(indexed_results, key=lambda item: item[0])]


def _evaluate_one_threaded(case: EvalCase, top_k: int, use_vector: bool, use_rerank: bool) -> RetrievalCaseResult:
    service = _thread_retriever(use_vector=use_vector, use_rerank=use_rerank)
    return _evaluate_one(case, service=service, top_k=top_k)


def _thread_retriever(*, use_vector: bool, use_rerank: bool) -> RetrieverService:
    key = f"{use_vector}:{use_rerank}"
    service = getattr(_THREAD_LOCAL, "retriever_service", None)
    service_key = getattr(_THREAD_LOCAL, "retriever_key", None)
    if service is None or service_key != key:
        service = RetrieverService(use_vector=use_vector, use_rerank=use_rerank)
        _THREAD_LOCAL.retriever_service = service
        _THREAD_LOCAL.retriever_key = key
    return service


def _evaluate_one(case: EvalCase, *, service: RetrieverService, top_k: int) -> RetrievalCaseResult:
    hits = service.retrieve(case.question, top_k=top_k)
    rank = _hit_rank(case, hits)
    covered_groups, required_groups, group_coverage = _source_group_coverage(case, hits)
    return RetrievalCaseResult(
        case_id=case.case_id,
        question=case.question,
        case_type=case.case_type,
        expected_document_id=case.expected_document_id,
        expected_source_url=case.expected_source_url,
        hit_rank=rank,
        hit_at_1=rank == 1,
        hit_at_3=rank is not None and rank <= 3,
        hit_at_5=rank is not None and rank <= 5,
        reciprocal_rank=(1.0 / rank) if rank else 0.0,
        source_group_coverage=group_coverage,
        covered_source_groups=covered_groups,
        required_source_groups=required_groups,
        top_sources=[
            {
                "rank": index,
                "title": hit.chunk.title,
                "document_id": hit.chunk.document_id,
                "source_url": hit.chunk.source_url,
                "score": round(float(hit.score), 6),
            }
            for index, hit in enumerate(hits, start=1)
        ],
    )


def _hit_rank(case: EvalCase, hits: list) -> int | None:
    if case.expected_refusal:
        return None
    acceptable_document_ids = set(case.acceptable_document_ids)
    acceptable_source_urls = set(case.acceptable_source_urls)
    for index, hit in enumerate(hits, start=1):
        if hit.chunk.document_id in acceptable_document_ids:
            return index
        if hit.chunk.source_url in acceptable_source_urls:
            return index
    return None


def _source_group_coverage(case: EvalCase, hits: list) -> tuple[int, int, float]:
    if case.expected_refusal:
        return 0, 0, 1.0
    required_groups = [group for group in case.source_groups if group.get("required", True)]
    if not required_groups:
        rank = _hit_rank(case, hits)
        return (1 if rank else 0), 1, (1.0 if rank else 0.0)

    covered = 0
    for group in required_groups:
        group_ids = set(group.get("document_ids") or [])
        group_urls = set(group.get("source_urls") or [])
        if any(hit.chunk.document_id in group_ids or hit.chunk.source_url in group_urls for hit in hits):
            covered += 1
    total = len(required_groups)
    return covered, total, round(covered / total, 4) if total else 1.0


def _summarize(
    results: list[RetrievalCaseResult],
    *,
    elapsed_seconds: float,
    top_k: int,
    use_vector: bool,
    use_rerank: bool,
    workers: int,
) -> dict[str, Any]:
    scoped = [result for result in results if result.case_type != "out_of_scope"]
    total = len(scoped)
    return {
        "total_cases": len(results),
        "scored_cases": total,
        "out_of_scope_cases": len(results) - total,
        "top_k": top_k,
        "use_vector": use_vector,
        "use_rerank": use_rerank,
        "workers": workers,
        "recall_at_1": _ratio(sum(result.hit_at_1 for result in scoped), total),
        "recall_at_3": _ratio(sum(result.hit_at_3 for result in scoped), total),
        "recall_at_5": _ratio(sum(result.hit_at_5 for result in scoped), total),
        "mrr": _ratio(sum(result.reciprocal_rank for result in scoped), total),
        "avg_source_group_coverage": _ratio(sum(result.source_group_coverage for result in scoped), total),
        "full_source_group_hit_rate": _ratio(
            sum(
                result.required_source_groups == 0
                or result.covered_source_groups >= result.required_source_groups
                for result in scoped
            ),
            total,
        ),
        "miss_count": sum(result.hit_rank is None for result in scoped),
        "elapsed_seconds": round(elapsed_seconds, 3),
        "avg_latency_seconds": round(elapsed_seconds / len(results), 3) if results else 0.0,
    }


def _ratio(value: float, total: int) -> float:
    return round(value / total, 4) if total else 0.0

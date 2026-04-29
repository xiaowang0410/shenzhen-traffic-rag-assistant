from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from Evaluation.answer_evaluator import _summarize as summarize_answer_results
from Evaluation.answer_evaluator import evaluate_answers
from Evaluation.io_utils import read_jsonl, write_json, write_jsonl
from Evaluation.life_scenario_dataset import DEFAULT_OUTPUT_PATH as LIFE_CASES_PATH
from Evaluation.life_scenario_dataset import build_life_scenario_cases
from Evaluation.report import write_evaluation_report
from Evaluation.retrieval_evaluator import _summarize as summarize_retrieval_results
from Evaluation.retrieval_evaluator import evaluate_retrieval
from RagService.config import ROOT, resolve_path


DEFAULT_BATCH_DIR = ROOT / "data/rag/eval/results/batches"
DEFAULT_RETRIEVAL_OUTPUT = ROOT / "data/rag/eval/results/retrieval_results.json"
DEFAULT_ANSWER_OUTPUT = ROOT / "data/rag/eval/results/answer_results.json"


def run_batched_evaluation(
    *,
    target_count: int = 500,
    batch_size: int = 25,
    top_k: int = 5,
    retrieval_workers: int = 25,
    answer_workers: int = 25,
    run_answers: bool = True,
    resume: bool = True,
) -> dict[str, Any]:
    cases = build_life_scenario_cases(target_count=target_count)
    batches = list(_chunks(cases, batch_size))
    batch_dir = resolve_path(DEFAULT_BATCH_DIR)
    batch_dir.mkdir(parents=True, exist_ok=True)

    retrieval_payloads: list[dict[str, Any]] = []
    answer_payloads: list[dict[str, Any]] = []

    for index, batch in enumerate(batches, start=1):
        batch_id = f"batch_{index:03d}"
        case_path = batch_dir / f"{batch_id}_cases.jsonl"
        retrieval_path = batch_dir / f"{batch_id}_retrieval.json"
        answer_path = batch_dir / f"{batch_id}_answer.json"
        write_jsonl(case_path, (case.to_json() for case in batch))

        retrieval_payload = _load_or_run(
            retrieval_path,
            resume=resume,
            runner=lambda: evaluate_retrieval(
                cases_path=case_path,
                output_path=retrieval_path,
                top_k=top_k,
                use_vector=True,
                use_rerank=True,
                workers=retrieval_workers,
            ),
        )
        retrieval_payloads.append(retrieval_payload)
        print(
            f"{batch_id} retrieval done: "
            f"recall@5={retrieval_payload['summary'].get('recall_at_5')} "
            f"cases={retrieval_payload['summary'].get('total_cases')}",
            flush=True,
        )

        if run_answers:
            answer_payload = _load_or_run(
                answer_path,
                resume=resume,
                runner=lambda: evaluate_answers(
                    cases_path=case_path,
                    output_path=answer_path,
                    top_k=top_k,
                    limit=None,
                    use_vector=True,
                    use_rerank=True,
                    workers=answer_workers,
                ),
            )
            answer_payloads.append(answer_payload)
            print(
                f"{batch_id} answer done: "
                f"pass={answer_payload['summary'].get('answer_pass_rate')} "
                f"cases={answer_payload['summary'].get('total_cases')}",
                flush=True,
            )

    retrieval_merged = _merge_retrieval_payloads(retrieval_payloads, top_k=top_k, workers=retrieval_workers)
    write_json(DEFAULT_RETRIEVAL_OUTPUT, retrieval_merged)

    answer_merged = None
    if run_answers:
        answer_merged = _merge_answer_payloads(answer_payloads, top_k=top_k, workers=answer_workers)
        write_json(DEFAULT_ANSWER_OUTPUT, answer_merged)

    report_path = write_evaluation_report(retrieval_merged, answer_merged, cases_path=LIFE_CASES_PATH)
    return {
        "case_count": len(cases),
        "batch_count": len(batches),
        "batch_size": batch_size,
        "retrieval": retrieval_merged["summary"],
        "answer": answer_merged["summary"] if answer_merged else None,
        "report_path": str(report_path),
    }


def _load_or_run(path: Path, *, resume: bool, runner) -> dict[str, Any]:
    if resume and path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return runner()


def _chunks(items: list, size: int):
    if size <= 0:
        raise ValueError("batch_size must be greater than 0")
    for start in range(0, len(items), size):
        yield items[start : start + size]


def _merge_retrieval_payloads(payloads: list[dict[str, Any]], *, top_k: int, workers: int) -> dict[str, Any]:
    results = [result for payload in payloads for result in payload.get("results", [])]
    elapsed = sum(float((payload.get("summary") or {}).get("elapsed_seconds") or 0.0) for payload in payloads)
    summary = summarize_retrieval_results(
        [result for result in _retrieval_results_from_json(results)],
        elapsed_seconds=elapsed,
        top_k=top_k,
        use_vector=True,
        use_rerank=True,
        workers=workers,
    )
    summary["batch_count"] = len(payloads)
    return {"summary": summary, "results": results}


def _merge_answer_payloads(payloads: list[dict[str, Any]], *, top_k: int, workers: int) -> dict[str, Any]:
    results = [result for payload in payloads for result in payload.get("results", [])]
    elapsed = sum(float((payload.get("summary") or {}).get("elapsed_seconds") or 0.0) for payload in payloads)
    summary = summarize_answer_results(
        [result for result in _answer_results_from_json(results)],
        elapsed_seconds=elapsed,
        top_k=top_k,
        use_vector=True,
        use_rerank=True,
        workers=workers,
    )
    summary["batch_count"] = len(payloads)
    return {"summary": summary, "results": results}


def _retrieval_results_from_json(rows: list[dict[str, Any]]):
    from Evaluation.schemas import RetrievalCaseResult

    for row in rows:
        yield RetrievalCaseResult(
            case_id=row["case_id"],
            question=row["question"],
            case_type=row["case_type"],
            expected_document_id=row.get("expected_document_id"),
            expected_source_url=row.get("expected_source_url"),
            hit_rank=row.get("hit_rank"),
            hit_at_1=bool(row.get("hit_at_1")),
            hit_at_3=bool(row.get("hit_at_3")),
            hit_at_5=bool(row.get("hit_at_5")),
            reciprocal_rank=float(row.get("reciprocal_rank") or 0.0),
            source_group_coverage=float(row.get("source_group_coverage") or 0.0),
            covered_source_groups=int(row.get("covered_source_groups") or 0),
            required_source_groups=int(row.get("required_source_groups") or 0),
            top_sources=list(row.get("top_sources") or []),
        )


def _answer_results_from_json(rows: list[dict[str, Any]]):
    from Evaluation.schemas import AnswerCaseResult

    for row in rows:
        yield AnswerCaseResult(
            case_id=row["case_id"],
            question=row["question"],
            case_type=row["case_type"],
            source_correct=bool(row.get("source_correct")),
            term_coverage=float(row.get("term_coverage") or 0.0),
            source_group_coverage=float(row.get("source_group_coverage") or 0.0),
            refused_correctly=row.get("refused_correctly"),
            passed=bool(row.get("passed")),
            answer=str(row.get("answer") or ""),
            sources=list(row.get("sources") or []),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run batched Shenzhen traffic RAG evaluation.")
    parser.add_argument("--target-count", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=25)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--retrieval-workers", type=int, default=25)
    parser.add_argument("--answer-workers", type=int, default=25)
    parser.add_argument("--skip-answers", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()
    result = run_batched_evaluation(
        target_count=args.target_count,
        batch_size=args.batch_size,
        top_k=args.top_k,
        retrieval_workers=args.retrieval_workers,
        answer_workers=args.answer_workers,
        run_answers=not args.skip_answers,
        resume=not args.no_resume,
    )
    print(result)


if __name__ == "__main__":
    main()

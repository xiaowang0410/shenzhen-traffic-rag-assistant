from __future__ import annotations

import argparse

from Evaluation.answer_evaluator import evaluate_answers
from Evaluation.dataset_builder import DEFAULT_OUTPUT_PATH as DOCUMENT_CASES_PATH
from Evaluation.dataset_builder import build_eval_cases
from Evaluation.life_scenario_dataset import DEFAULT_OUTPUT_PATH as LIFE_CASES_PATH
from Evaluation.life_scenario_dataset import build_life_scenario_cases
from Evaluation.report import write_evaluation_report
from Evaluation.retrieval_evaluator import evaluate_retrieval


def run_evaluation(
    *,
    questions_per_document: int = 2,
    retrieval_limit: int | None = None,
    answer_limit: int | None = 30,
    top_k: int = 5,
    use_vector: bool = True,
    use_rerank: bool = True,
    run_answers: bool = True,
    dataset: str = "life",
    target_count: int | None = 500,
    retrieval_workers: int = 1,
    answer_workers: int = 1,
) -> dict:
    if dataset == "documents":
        cases = build_eval_cases(questions_per_document=questions_per_document)
        cases_path = DOCUMENT_CASES_PATH
    else:
        cases = build_life_scenario_cases(target_count=target_count)
        cases_path = LIFE_CASES_PATH
    retrieval_payload = evaluate_retrieval(
        cases_path=cases_path,
        top_k=top_k,
        limit=retrieval_limit,
        use_vector=use_vector,
        use_rerank=use_rerank,
        workers=retrieval_workers,
    )
    answer_payload = None
    if run_answers:
        answer_payload = evaluate_answers(
            cases_path=cases_path,
            top_k=top_k,
            limit=answer_limit,
            use_vector=use_vector,
            use_rerank=use_rerank,
            workers=answer_workers,
        )
    report_path = write_evaluation_report(retrieval_payload, answer_payload, cases_path=cases_path)
    return {
        "case_count": len(cases),
        "retrieval": retrieval_payload["summary"],
        "answer": answer_payload["summary"] if answer_payload else None,
        "report_path": str(report_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Shenzhen traffic RAG evaluation.")
    parser.add_argument("--dataset", choices=["life", "documents"], default="life")
    parser.add_argument("--target-count", type=int, default=500)
    parser.add_argument("--questions-per-document", type=int, default=2)
    parser.add_argument("--retrieval-limit", type=int, default=None)
    parser.add_argument("--answer-limit", type=int, default=30)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--no-vector", action="store_true")
    parser.add_argument("--no-rerank", action="store_true")
    parser.add_argument("--skip-answers", action="store_true")
    parser.add_argument("--retrieval-workers", type=int, default=1)
    parser.add_argument("--answer-workers", type=int, default=1)
    args = parser.parse_args()
    result = run_evaluation(
        questions_per_document=args.questions_per_document,
        retrieval_limit=args.retrieval_limit,
        answer_limit=args.answer_limit,
        top_k=args.top_k,
        use_vector=not args.no_vector,
        use_rerank=not args.no_rerank,
        run_answers=not args.skip_answers,
        dataset=args.dataset,
        target_count=args.target_count,
        retrieval_workers=args.retrieval_workers,
        answer_workers=args.answer_workers,
    )
    print(result)


if __name__ == "__main__":
    main()

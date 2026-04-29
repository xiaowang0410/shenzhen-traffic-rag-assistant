from __future__ import annotations

from Evaluation.answer_evaluator import _term_coverage
from Evaluation.dataset_builder import build_eval_cases
from Evaluation.life_scenario_dataset import build_life_scenario_cases
from Evaluation.retrieval_evaluator import _summarize
from Evaluation.schemas import RetrievalCaseResult


def run_self_check() -> None:
    cases = build_eval_cases(questions_per_document=2, include_out_of_scope=True)
    assert cases, "evaluation cases should not be empty"
    assert any(case.expected_refusal for case in cases), "out-of-scope cases should exist"
    life_cases = build_life_scenario_cases(include_out_of_scope=True)
    assert len(life_cases) >= 500, "life scenario evaluation should contain broad user-like coverage"
    assert any(case.source_groups for case in life_cases if not case.expected_refusal), "source groups should exist"
    assert _term_coverage("深圳电动自行车不能走快速路", ["电动自行车", "快速路"]) == 1.0
    summary = _summarize(
        [
            RetrievalCaseResult(
                case_id="a",
                question="q",
                case_type="title_lookup",
                expected_document_id="doc",
                expected_source_url="url",
                hit_rank=1,
                hit_at_1=True,
                hit_at_3=True,
                hit_at_5=True,
                reciprocal_rank=1.0,
                source_group_coverage=1.0,
                covered_source_groups=1,
                required_source_groups=1,
                top_sources=[],
            )
        ],
        elapsed_seconds=1.0,
        top_k=5,
        use_vector=False,
        use_rerank=False,
        workers=1,
    )
    assert summary["recall_at_1"] == 1.0


if __name__ == "__main__":
    run_self_check()
    print("evaluation self check passed")

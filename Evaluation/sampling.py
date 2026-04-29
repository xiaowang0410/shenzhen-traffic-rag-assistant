from __future__ import annotations

from collections import defaultdict, deque

from Evaluation.schemas import EvalCase


def sample_cases(cases: list[EvalCase], limit: int | None) -> list[EvalCase]:
    if limit is None or limit >= len(cases):
        return cases
    if limit <= 0:
        return []

    out_of_scope = [case for case in cases if case.expected_refusal]
    regular = [case for case in cases if not case.expected_refusal]
    out_limit = min(len(out_of_scope), max(1, min(5, limit // 5))) if out_of_scope and limit >= 5 else 0
    regular_limit = max(0, limit - out_limit)

    buckets: dict[str, deque[EvalCase]] = defaultdict(deque)
    for case in regular:
        buckets[case.category].append(case)

    selected: list[EvalCase] = []
    while len(selected) < regular_limit and buckets:
        for category in list(buckets.keys()):
            if len(selected) >= regular_limit:
                break
            bucket = buckets[category]
            if bucket:
                selected.append(bucket.popleft())
            if not bucket:
                buckets.pop(category, None)

    selected.extend(out_of_scope[:out_limit])
    return selected

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from KnowledgeBase.create_knowledge_base import create_knowledge_base
from KnowledgeBase.UpdatePipeline.import_decider import AUTO_ACCEPT, AUTO_REJECT, QUARANTINE, ImportDecider
from KnowledgeBase.UpdatePipeline.llm_consistency_checker import LlmConsistencyChecker
from KnowledgeBase.UpdatePipeline.llm_reviewer import LlmReviewer
from KnowledgeBase.UpdatePipeline.llm_risk_reviewer import LlmRiskReviewer
from KnowledgeBase.UpdatePipeline.rule_validator import RuleValidator
from KnowledgeBase.UpdatePipeline.source_sync import DEFAULT_CANDIDATES_PATH, load_candidates, write_jsonl
from KnowledgeBase.UpdatePipeline.status_updater import StatusUpdater
from RagService.config import ROOT, load_env_file


REVIEW_DIR = ROOT / "data" / "review"
AUTO_ACCEPTED_DIR = REVIEW_DIR / "auto_accepted"
AUTO_REJECTED_DIR = REVIEW_DIR / "auto_rejected"
LLM_PASSED_DIR = REVIEW_DIR / "llm_passed"
QUARANTINE_DIR = REVIEW_DIR / "quarantine"
REVIEW_LOGS_DIR = REVIEW_DIR / "review_logs"


@dataclass(slots=True)
class UpdatePipelineResult:
    mode: str
    candidates: int
    auto_accepted: int
    auto_rejected: int
    llm_passed: int
    quarantined: int
    expired_documents: int
    rebuilt: bool
    output_files: dict[str, str]

    def to_json(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "candidates": self.candidates,
            "auto_accepted": self.auto_accepted,
            "auto_rejected": self.auto_rejected,
            "llm_passed": self.llm_passed,
            "quarantined": self.quarantined,
            "expired_documents": self.expired_documents,
            "rebuilt": self.rebuilt,
            "output_files": self.output_files,
        }


def timestamp() -> str:
    return datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S")


def ensure_review_dirs() -> None:
    for path in (AUTO_ACCEPTED_DIR, AUTO_REJECTED_DIR, LLM_PASSED_DIR, QUARANTINE_DIR, REVIEW_LOGS_DIR):
        path.mkdir(parents=True, exist_ok=True)


def build_stub_llm_review(candidate: dict[str, Any], rule_result: dict[str, Any]) -> dict[str, Any] | None:
    if not rule_result.get("passed"):
        return None
    return {
        "should_import": False,
        "confidence": 0.0,
        "document_type": "not_reviewed",
        "category": candidate.get("category") or "",
        "subcategory": candidate.get("subcategory") or "",
        "status": candidate.get("status") or "待核验",
        "tags": candidate.get("tags") or [],
        "reason": "LLM review not run; candidate kept out of authoritative KB.",
    }


class UpdatePipeline:
    def __init__(
        self,
        *,
        candidates_path: str | Path = DEFAULT_CANDIDATES_PATH,
        use_llm: bool = True,
        max_candidates: int | None = None,
    ):
        load_env_file()
        self.candidates_path = candidates_path
        self.use_llm = use_llm
        self.max_candidates = max_candidates
        self.rule_validator = RuleValidator()
        self.import_decider = ImportDecider()
        self.status_updater = StatusUpdater()
        self.llm_reviewer = LlmReviewer() if use_llm else None
        self.risk_reviewer = LlmRiskReviewer() if use_llm else None
        self.consistency_checker = LlmConsistencyChecker() if use_llm else None

    def run(
        self,
        *,
        mode: str = "daily",
        update_status: bool = True,
        rebuild: bool = False,
        build_vector: bool = False,
    ) -> UpdatePipelineResult:
        ensure_review_dirs()
        candidates = load_candidates(self.candidates_path)
        if self.max_candidates is not None:
            candidates = candidates[: self.max_candidates]

        records: list[dict[str, Any]] = []
        llm_passed: list[dict[str, Any]] = []
        accepted: list[dict[str, Any]] = []
        rejected: list[dict[str, Any]] = []
        quarantined: list[dict[str, Any]] = []

        for candidate in candidates:
            record = self._review_candidate(candidate)
            records.append(record)
            decision = record["decision"]["decision"]
            if decision == AUTO_ACCEPT:
                llm_passed.append(record)
                accepted.append(record)
            elif decision == AUTO_REJECT:
                rejected.append(record)
            elif decision == QUARANTINE:
                quarantined.append(record)

        expired_result = self.status_updater.update_expired_documents(apply=update_status)
        build_result = None
        if rebuild:
            build_result = create_knowledge_base(build_vector=build_vector, reset_vector=build_vector)

        stamp = timestamp()
        output_files = {
            "review_log": str(REVIEW_LOGS_DIR / f"{stamp}_{mode}_review_log.jsonl"),
            "llm_passed": str(LLM_PASSED_DIR / f"{stamp}_{mode}_llm_passed.jsonl"),
            "auto_accepted": str(AUTO_ACCEPTED_DIR / f"{stamp}_{mode}_accepted.jsonl"),
            "auto_rejected": str(AUTO_REJECTED_DIR / f"{stamp}_{mode}_rejected.jsonl"),
            "quarantine": str(QUARANTINE_DIR / f"{stamp}_{mode}_quarantine.jsonl"),
            "status": str(REVIEW_LOGS_DIR / f"{stamp}_{mode}_status.json"),
        }
        write_jsonl(output_files["review_log"], records)
        write_jsonl(output_files["llm_passed"], llm_passed)
        write_jsonl(output_files["auto_accepted"], accepted)
        write_jsonl(output_files["auto_rejected"], rejected)
        write_jsonl(output_files["quarantine"], quarantined)
        status_payload = {
            "expired_status_update": expired_result.to_json(),
            "knowledge_base_build": build_result.to_json() if build_result else None,
        }
        Path(output_files["status"]).write_text(json.dumps(status_payload, ensure_ascii=False, indent=2), encoding="utf-8")

        return UpdatePipelineResult(
            mode=mode,
            candidates=len(candidates),
            auto_accepted=len(accepted),
            auto_rejected=len(rejected),
            llm_passed=len(llm_passed),
            quarantined=len(quarantined),
            expired_documents=expired_result.expired,
            rebuilt=build_result is not None,
            output_files=output_files,
        )

    def _review_candidate(self, candidate: dict[str, Any]) -> dict[str, Any]:
        rule_result = self.rule_validator.validate(candidate).to_json()
        llm_review = None
        risk_review = None
        consistency = None

        if self.use_llm and rule_result["passed"]:
            assert self.llm_reviewer is not None
            assert self.risk_reviewer is not None
            assert self.consistency_checker is not None
            llm_review = self.llm_reviewer.review(candidate, rule_result).to_json()
            risk_review = self.risk_reviewer.review(candidate, rule_result, llm_review).to_json()
            consistency = self.consistency_checker.check(candidate, rule_result, llm_review, risk_review).to_json()
        elif not self.use_llm:
            llm_review = build_stub_llm_review(candidate, rule_result)

        decision = self.import_decider.decide(
            rule_result=rule_result,
            llm_review=llm_review,
            risk_review=risk_review,
            consistency=consistency,
        ).to_json()

        return {
            "candidate_id": candidate.get("candidate_id"),
            "reviewed_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
            "candidate": candidate,
            "rule_validation": rule_result,
            "llm_review": llm_review,
            "risk_review": risk_review,
            "consistency": consistency,
            "decision": decision,
        }


def run_daily_update(
    *,
    use_llm: bool = True,
    max_candidates: int | None = None,
) -> UpdatePipelineResult:
    pipeline = UpdatePipeline(use_llm=use_llm, max_candidates=max_candidates)
    return pipeline.run(mode="daily", update_status=True, rebuild=False, build_vector=False)


def run_weekly_update(
    *,
    use_llm: bool = True,
    max_candidates: int | None = None,
    build_vector: bool = False,
) -> UpdatePipelineResult:
    pipeline = UpdatePipeline(use_llm=use_llm, max_candidates=max_candidates)
    return pipeline.run(mode="weekly", update_status=True, rebuild=True, build_vector=build_vector)


def run_monthly_audit(
    *,
    use_llm: bool = False,
    max_candidates: int | None = None,
) -> UpdatePipelineResult:
    pipeline = UpdatePipeline(use_llm=use_llm, max_candidates=max_candidates)
    return pipeline.run(mode="monthly", update_status=True, rebuild=False, build_vector=False)


__all__ = [
    "UpdatePipeline",
    "UpdatePipelineResult",
    "run_daily_update",
    "run_monthly_audit",
    "run_weekly_update",
]

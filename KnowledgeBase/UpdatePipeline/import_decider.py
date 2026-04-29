from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


AUTO_ACCEPT = "auto_accept"
AUTO_REJECT = "auto_reject"
QUARANTINE = "quarantine"


@dataclass(slots=True)
class ImportDecision:
    decision: str
    reasons: list[str] = field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        return {
            "decision": self.decision,
            "reasons": self.reasons,
        }


class ImportDecider:
    def __init__(
        self,
        *,
        accept_confidence: float = 0.9,
        quarantine_confidence: float = 0.75,
    ):
        self.accept_confidence = accept_confidence
        self.quarantine_confidence = quarantine_confidence

    def decide(
        self,
        rule_result: dict[str, Any],
        llm_review: dict[str, Any] | None = None,
        risk_review: dict[str, Any] | None = None,
        consistency: dict[str, Any] | None = None,
    ) -> ImportDecision:
        reasons: list[str] = []

        if not rule_result.get("passed"):
            reasons.extend(str(item) for item in rule_result.get("reasons") or [])
            return ImportDecision(decision=AUTO_REJECT, reasons=reasons or ["rule_validation_failed"])

        if llm_review is None or risk_review is None or consistency is None:
            warnings = [str(item) for item in rule_result.get("warnings") or []]
            flags = [str(item) for item in rule_result.get("flags") or []]
            if "weak_traffic_relevance" in warnings:
                return ImportDecision(decision=QUARANTINE, reasons=["rule_warning:weak_traffic_relevance"])
            if "case_material" in flags:
                return ImportDecision(decision=QUARANTINE, reasons=["case_material_requires_extra_caution"])
            return ImportDecision(decision=QUARANTINE, reasons=["llm_review_not_run"])

        confidence = float(llm_review.get("confidence") or 0.0)
        should_import = bool(llm_review.get("should_import"))
        risk_level = str(risk_review.get("risk_level") or "high").lower()
        can_auto_import = bool(risk_review.get("can_auto_import"))
        consistent = bool(consistency.get("consistent"))

        if not should_import:
            return ImportDecision(decision=AUTO_REJECT, reasons=["llm_reviewer_rejected"])

        if confidence < self.quarantine_confidence:
            return ImportDecision(decision=AUTO_REJECT, reasons=[f"low_confidence:{confidence:.2f}"])

        if risk_level == "high":
            return ImportDecision(decision=AUTO_REJECT, reasons=["high_risk", *risk_review.get("risk_flags", [])])

        if not consistent:
            return ImportDecision(decision=QUARANTINE, reasons=["review_conflict", *consistency.get("conflicts", [])])

        if confidence >= self.accept_confidence and risk_level == "low" and can_auto_import:
            return ImportDecision(decision=AUTO_ACCEPT, reasons=["high_confidence_low_risk"])

        return ImportDecision(decision=QUARANTINE, reasons=[f"medium_confidence:{confidence:.2f}", f"risk:{risk_level}"])


__all__ = ["AUTO_ACCEPT", "AUTO_REJECT", "QUARANTINE", "ImportDecision", "ImportDecider"]

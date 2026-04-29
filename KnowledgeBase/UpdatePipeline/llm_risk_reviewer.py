from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from LlmService.clients import ChatMessage, DeepSeekChatClient
from KnowledgeBase.UpdatePipeline.llm_reviewer import extract_json_object


@dataclass(slots=True)
class LlmRiskReviewResult:
    risk_level: str
    can_auto_import: bool
    risk_flags: list[str] = field(default_factory=list)
    reason: str = ""

    def to_json(self) -> dict[str, Any]:
        return {
            "risk_level": self.risk_level,
            "can_auto_import": self.can_auto_import,
            "risk_flags": self.risk_flags,
            "reason": self.reason,
        }


class LlmRiskReviewer:
    def __init__(self, client: DeepSeekChatClient | None = None):
        self.client = client or DeepSeekChatClient()

    def review(
        self,
        candidate: dict[str, Any],
        rule_result: dict[str, Any],
        llm_review: dict[str, Any],
    ) -> LlmRiskReviewResult:
        prompt = "\n".join(
            [
                "你是深圳交通法规知识库的风险复核员。你的任务不是推荐入库，而是专门挑错。",
                "请判断候选资料是否存在污染正式法规知识库的风险。",
                "重点检查：过期、征求意见稿、草案、政策解读冒充正式通告、普通新闻宣传、非交通内容、来源不权威、与旧政策冲突。",
                "请返回 JSON，不要输出 Markdown。",
                "",
                "候选资料：",
                json.dumps(candidate, ensure_ascii=False, indent=2),
                "",
                "规则校验结果：",
                json.dumps(rule_result, ensure_ascii=False, indent=2),
                "",
                "第一轮 LLM 审核：",
                json.dumps(llm_review, ensure_ascii=False, indent=2),
                "",
                "JSON 格式：",
                json.dumps(
                    {
                        "risk_level": "low/medium/high",
                        "can_auto_import": True,
                        "risk_flags": ["风险标记"],
                        "reason": "一句话风险说明",
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
            ]
        )
        content = self.client.complete(
            [
                ChatMessage(role="system", content="你只输出合法 JSON。"),
                ChatMessage(role="user", content=prompt),
            ]
        )
        data = extract_json_object(content)
        return LlmRiskReviewResult(
            risk_level=str(data.get("risk_level") or "high"),
            can_auto_import=bool(data.get("can_auto_import")),
            risk_flags=[str(item) for item in data.get("risk_flags") or []],
            reason=str(data.get("reason") or ""),
        )


__all__ = ["LlmRiskReviewResult", "LlmRiskReviewer"]

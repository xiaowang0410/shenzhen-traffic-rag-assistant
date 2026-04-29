from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from LlmService.clients import ChatMessage, DeepSeekChatClient
from KnowledgeBase.UpdatePipeline.llm_reviewer import extract_json_object


@dataclass(slots=True)
class LlmConsistencyResult:
    consistent: bool
    conflicts: list[str] = field(default_factory=list)
    reason: str = ""

    def to_json(self) -> dict[str, Any]:
        return {
            "consistent": self.consistent,
            "conflicts": self.conflicts,
            "reason": self.reason,
        }


class LlmConsistencyChecker:
    def __init__(self, client: DeepSeekChatClient | None = None):
        self.client = client or DeepSeekChatClient()

    def check(
        self,
        candidate: dict[str, Any],
        rule_result: dict[str, Any],
        llm_review: dict[str, Any],
        risk_review: dict[str, Any],
    ) -> LlmConsistencyResult:
        prompt = "\n".join(
            [
                "你是深圳交通法规知识库的审核一致性检查员。",
                "请检查规则校验、第一轮 LLM 审核、风险审核之间是否存在矛盾。",
                "常见矛盾包括：规则失败但 LLM 建议入库；LLM 标现行但风险审核认为过期；标题是政策解读但类型标正式通告。",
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
                "风险审核：",
                json.dumps(risk_review, ensure_ascii=False, indent=2),
                "",
                "JSON 格式：",
                json.dumps(
                    {
                        "consistent": True,
                        "conflicts": ["冲突点"],
                        "reason": "一句话说明",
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
        return LlmConsistencyResult(
            consistent=bool(data.get("consistent")),
            conflicts=[str(item) for item in data.get("conflicts") or []],
            reason=str(data.get("reason") or ""),
        )


__all__ = ["LlmConsistencyChecker", "LlmConsistencyResult"]

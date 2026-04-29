from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from LlmService.clients import ChatMessage, DeepSeekChatClient


@dataclass(slots=True)
class LlmReviewResult:
    should_import: bool
    confidence: float
    document_type: str
    category: str
    subcategory: str
    status: str
    tags: list[str] = field(default_factory=list)
    reason: str = ""

    def to_json(self) -> dict[str, Any]:
        return {
            "should_import": self.should_import,
            "confidence": self.confidence,
            "document_type": self.document_type,
            "category": self.category,
            "subcategory": self.subcategory,
            "status": self.status,
            "tags": self.tags,
            "reason": self.reason,
        }


def extract_json_object(text: str) -> dict[str, Any]:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", stripped, flags=re.S)
        if not match:
            raise
        return json.loads(match.group(0))


class LlmReviewer:
    def __init__(self, client: DeepSeekChatClient | None = None):
        self.client = client or DeepSeekChatClient()

    def review(self, candidate: dict[str, Any], rule_result: dict[str, Any]) -> LlmReviewResult:
        prompt = "\n".join(
            [
                "你是深圳交通法规知识库的自动入库审核员。",
                "请只基于候选资料的标题、来源、链接、日期、分类和规则校验结果判断是否适合进入正式知识库。",
                "正式知识库只能收录官方、交通相关、可追溯、适合作为回答依据或风险解释的资料。",
                "征求意见稿、草案、普通宣传新闻、招聘采购、过期政策不能进入正式库。",
                "请返回 JSON，不要输出 Markdown。",
                "",
                "候选资料：",
                json.dumps(candidate, ensure_ascii=False, indent=2),
                "",
                "规则校验结果：",
                json.dumps(rule_result, ensure_ascii=False, indent=2),
                "",
                "JSON 格式：",
                json.dumps(
                    {
                        "should_import": True,
                        "confidence": 0.0,
                        "document_type": "正式通告/政策解读/FAQ/案例/法规/其他",
                        "category": "分类",
                        "subcategory": "子分类",
                        "status": "现行/失效/待核验",
                        "tags": ["标签"],
                        "reason": "一句话理由",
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
        return LlmReviewResult(
            should_import=bool(data.get("should_import")),
            confidence=float(data.get("confidence") or 0.0),
            document_type=str(data.get("document_type") or "其他"),
            category=str(data.get("category") or candidate.get("category") or ""),
            subcategory=str(data.get("subcategory") or candidate.get("subcategory") or ""),
            status=str(data.get("status") or candidate.get("status") or "待核验"),
            tags=[str(item) for item in data.get("tags") or []],
            reason=str(data.get("reason") or ""),
        )


__all__ = ["LlmReviewResult", "LlmReviewer", "extract_json_object"]

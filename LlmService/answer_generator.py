from __future__ import annotations

import re
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from LlmService.clients import ChatMessage, OpenAICompatibleChatClient
from RagService.schemas import SearchHit


WEEKDAYS_CN = ("星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日")


@dataclass(slots=True)
class SourceCitation:
    index: int
    title: str
    source_org: str
    source_url: str
    publish_date: str | None
    effective_date: str | None
    expire_date: str | None
    status: str
    category: str
    score: float

    def to_json(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "title": self.title,
            "source_org": self.source_org,
            "source_url": self.source_url,
            "publish_date": self.publish_date,
            "effective_date": self.effective_date,
            "expire_date": self.expire_date,
            "status": self.status,
            "category": self.category,
            "score": self.score,
        }


@dataclass(slots=True)
class RAGAnswer:
    question: str
    answer: str
    sources: list[SourceCitation]

    def to_json(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "answer": self.answer,
            "sources": [source.to_json() for source in self.sources],
        }


class AnswerGenerator:
    def __init__(
        self,
        client: OpenAICompatibleChatClient,
        prompt_path: Path,
        timezone_name: str = "Asia/Shanghai",
    ):
        self.client = client
        self.prompt_template = prompt_path.read_text(encoding="utf-8")
        self.timezone_name = timezone_name

    def generate(self, question: str, hits: list[SearchHit]) -> RAGAnswer:
        if not hits:
            return RAGAnswer(question=question, answer="知识库中未找到足够官方依据。", sources=[])
        hits = self._merge_hits_by_document(hits)
        contexts = self._format_contexts(hits)
        prompt = self.prompt_template.format(
            question=question,
            contexts=contexts,
            runtime_context=self._format_runtime_context(),
        )
        answer = self.client.complete(
            [
                ChatMessage(
                    role="system",
                    content="你是严谨的深圳道路交通法规与事故处理 RAG 助手，只能基于用户提供的官方依据回答。",
                ),
                ChatMessage(role="user", content=prompt),
            ]
        )
        invalid_citations = self._invalid_citations(answer, max_index=len(hits))
        if invalid_citations:
            answer = self._repair_citations(
                question=question,
                contexts=contexts,
                answer=answer,
                max_index=len(hits),
                invalid_citations=invalid_citations,
            )
            answer = self._drop_invalid_citations(answer, max_index=len(hits))
        sources = self._build_sources(hits)
        sources = self._filter_cited_sources(answer, sources)
        return RAGAnswer(question=question, answer=answer, sources=sources)

    def _merge_hits_by_document(self, hits: list[SearchHit]) -> list[SearchHit]:
        grouped: dict[str, list[SearchHit]] = {}
        order: list[str] = []
        for hit in hits:
            key = hit.chunk.document_id or f"{hit.chunk.source_url}::{hit.chunk.title}"
            if key not in grouped:
                grouped[key] = []
                order.append(key)
            grouped[key].append(hit)

        merged_hits: list[SearchHit] = []
        for key in order:
            group = sorted(grouped[key], key=lambda item: item.score, reverse=True)
            best = group[0]
            snippets: list[str] = []
            seen: set[str] = set()
            for item in group:
                text = item.chunk.text.strip()
                if not text or text in seen:
                    continue
                seen.add(text)
                snippets.append(text)
            merged_text = "\n\n".join(f"片段{i}: {text}" for i, text in enumerate(snippets, start=1))
            merged_hits.append(
                SearchHit(
                    chunk=replace(best.chunk, text=merged_text),
                    score=best.score,
                    source=best.source,
                    bm25_score=best.bm25_score,
                    vector_score=best.vector_score,
                    rrf_score=best.rrf_score,
                    rerank_score=best.rerank_score,
                    rule_score=best.rule_score,
                    debug=best.debug,
                )
            )
        return merged_hits

    def _format_contexts(self, hits: list[SearchHit]) -> str:
        blocks: list[str] = []
        for index, hit in enumerate(hits, start=1):
            chunk = hit.chunk
            dates = (
                f"发布日期：{chunk.publish_date or '未标注'}；"
                f"生效日期：{chunk.effective_date or '未标注'}；"
                f"失效日期：{chunk.expire_date or '未标注'}"
            )
            category = f"{chunk.category}/{chunk.subcategory}" if chunk.subcategory else chunk.category
            blocks.append(
                "\n".join(
                    [
                        f"[{index}] {chunk.title}",
                        f"来源部门：{chunk.source_org or '未标注'}",
                        f"来源链接：{chunk.source_url}",
                        f"资料类型：{category}",
                        f"状态：{chunk.status or '未标注'}",
                        dates,
                        f"检索分数：{hit.score:.4f}",
                        "正文摘录：",
                        chunk.text.strip(),
                    ]
                )
            )
        return "\n\n---\n\n".join(blocks)

    def _format_runtime_context(self) -> str:
        try:
            now = datetime.now(ZoneInfo(self.timezone_name))
        except Exception:
            now = datetime.now(timezone(timedelta(hours=8)))
        weekday = WEEKDAYS_CN[now.weekday()]
        day_type = "周一至周五" if now.weekday() < 5 else "周末"
        return "\n".join(
            [
                f"当前日期：{now:%Y-%m-%d}",
                f"当前时间：{now:%H:%M:%S}",
                f"当前时区：{self.timezone_name}",
                f"当前星期：{weekday}",
                f"星期属性：{day_type}",
                "说明：星期属性只按自然周判断，不自动识别国家法定节假日和调休；若问题涉及节假日/调休，应提示需结合官方节假日安排确认。",
            ]
        )

    def _build_sources(self, hits: list[SearchHit]) -> list[SourceCitation]:
        sources: list[SourceCitation] = []
        for index, hit in enumerate(hits, start=1):
            chunk = hit.chunk
            category = f"{chunk.category}/{chunk.subcategory}" if chunk.subcategory else chunk.category
            sources.append(
                SourceCitation(
                    index=index,
                    title=chunk.title,
                    source_org=chunk.source_org,
                    source_url=chunk.source_url,
                    publish_date=chunk.publish_date,
                    effective_date=chunk.effective_date,
                    expire_date=chunk.expire_date,
                    status=chunk.status,
                    category=category,
                    score=hit.score,
                )
            )
        return sources

    def _invalid_citations(self, answer: str, max_index: int) -> list[int]:
        citations = [int(value) for value in re.findall(r"\[(\d+)\]", answer)]
        return sorted({value for value in citations if value < 1 or value > max_index})

    def _drop_invalid_citations(self, answer: str, max_index: int) -> str:
        def replace(match: re.Match[str]) -> str:
            value = int(match.group(1))
            return match.group(0) if 1 <= value <= max_index else ""

        return re.sub(r"\[(\d+)\]", replace, answer)

    def _filter_cited_sources(self, answer: str, sources: list[SourceCitation]) -> list[SourceCitation]:
        cited = {int(value) for value in re.findall(r"\[(\d+)\]", answer)}
        if not cited:
            return sources
        return [source for source in sources if source.index in cited]

    def _repair_citations(
        self,
        question: str,
        contexts: str,
        answer: str,
        max_index: int,
        invalid_citations: list[int],
    ) -> str:
        repair_prompt = "\n".join(
            [
                "下面回答中出现了不存在的引用编号。",
                f"用户问题：{question}",
                f"可用引用编号只能是 [1] 到 [{max_index}]。",
                f"不存在的编号：{', '.join(f'[{item}]' for item in invalid_citations)}",
                "请在不增加新事实的前提下，重写回答，删除或替换不存在的引用编号。",
                "仍然只能基于以下官方依据回答：",
                contexts,
                "原回答：",
                answer,
            ]
        )
        return self.client.complete(
            [
                ChatMessage(
                    role="system",
                    content="你是引用校验器，只负责修正 RAG 答案中的引用编号，不添加新事实。",
                ),
                ChatMessage(role="user", content=repair_prompt),
            ]
        )

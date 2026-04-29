from __future__ import annotations

import os
import time
from typing import Any

import requests

from RagService.schemas import SearchHit


class DashScopeReranker:
    def __init__(
        self,
        api_key: str | None = None,
        model: str = "qwen3-rerank",
        endpoint: str = "https://dashscope.aliyuncs.com/compatible-api/v1/reranks",
        timeout: int = 60,
        max_retries: int = 2,
    ):
        self.api_key = api_key or os.getenv("DASHSCOPE_API_KEY")
        self.model = os.getenv("RERANK_MODEL", model)
        self.endpoint = endpoint
        self.timeout = timeout
        self.max_retries = max_retries

    @property
    def enabled(self) -> bool:
        return bool(self.api_key)

    def rerank(self, query: str, hits: list[SearchHit], top_n: int = 12) -> list[SearchHit]:
        if not hits or not self.api_key:
            return hits
        documents = [hit.chunk.text for hit in hits]
        payload: dict[str, Any] = {
            "model": self.model,
            "query": query,
            "documents": documents,
            "top_n": min(top_n, len(documents)),
            "instruct": "Given a traffic-law question, retrieve official passages that directly answer the question.",
        }
        for attempt in range(self.max_retries + 1):
            try:
                response = requests.post(
                    self.endpoint,
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                    timeout=self.timeout,
                )
                response.raise_for_status()
                data = response.json()
                break
            except Exception as exc:
                if attempt < self.max_retries:
                    time.sleep(0.8 * (attempt + 1))
                    continue
                print(f"rerank_skipped={type(exc).__name__}: {exc}")
                return hits
        results = data.get("output", {}).get("results") or data.get("results") or data.get("data") or []
        by_index: dict[int, float] = {}
        for item in results:
            index = item.get("index")
            score = item.get("relevance_score", item.get("score"))
            if index is not None and score is not None:
                by_index[int(index)] = float(score)
        reranked: list[SearchHit] = []
        for index, hit in enumerate(hits):
            score = by_index.get(index)
            if score is not None:
                hit.rerank_score = score
                hit.score = score
                reranked.append(hit)
        return sorted(reranked or hits, key=lambda hit: hit.score, reverse=True)

from __future__ import annotations

import os
import time
from typing import Any

import requests
from requests import RequestException


class DashScopeEmbeddingClient:
    def __init__(
        self,
        api_key: str | None = None,
        model: str = "text-embedding-v4",
        dimensions: int | None = 1024,
        base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1",
        timeout: int = 60,
        max_retries: int = 5,
    ):
        self.api_key = api_key or os.getenv("DASHSCOPE_API_KEY")
        self.model = os.getenv("EMBEDDING_MODEL", model)
        raw_dimensions = os.getenv("EMBEDDING_DIMENSIONS")
        self.dimensions = int(raw_dimensions) if raw_dimensions else dimensions
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries

    @property
    def enabled(self) -> bool:
        return bool(self.api_key)

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not self.api_key:
            raise RuntimeError("DASHSCOPE_API_KEY is not set.")
        payload: dict[str, Any] = {
            "model": self.model,
            "input": texts,
            "encoding_format": "float",
        }
        if self.dimensions:
            payload["dimensions"] = self.dimensions
        response = None
        last_error: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                response = requests.post(
                    f"{self.base_url}/embeddings",
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                    timeout=self.timeout,
                )
                response.raise_for_status()
                break
            except RequestException as exc:
                last_error = exc
                if attempt >= self.max_retries:
                    raise
                sleep_seconds = min(2**attempt, 20)
                print(f"embedding_retry={attempt}/{self.max_retries} wait={sleep_seconds}s error={type(exc).__name__}")
                time.sleep(sleep_seconds)
        if response is None:
            raise RuntimeError("Embedding request failed.") from last_error
        data = response.json()
        rows = sorted(data.get("data", []), key=lambda item: item.get("index", 0))
        return [row["embedding"] for row in rows]

    def embed_one(self, text: str) -> list[float]:
        return self.embed([text])[0]

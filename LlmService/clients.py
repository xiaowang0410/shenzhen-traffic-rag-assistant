from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any

import requests
from requests import RequestException


@dataclass(slots=True)
class ChatMessage:
    role: str
    content: str


class OpenAICompatibleChatClient:
    def __init__(
        self,
        api_key: str | None = None,
        api_key_env: str = "LLM_API_KEY",
        model: str = "deepseek-v4-pro",
        model_env: str | None = "DEEPSEEK_MODEL",
        base_url: str = "https://api.deepseek.com",
        base_url_env: str | None = "LLM_BASE_URL",
        temperature: float = 0.2,
        max_tokens: int = 1400,
        timeout: int = 120,
        max_retries: int = 3,
        extra_body: dict[str, Any] | None = None,
    ):
        self.api_key = api_key or os.getenv(api_key_env) or os.getenv("LLM_API_KEY")
        self.model = os.getenv(model_env, model) if model_env else model
        raw_base_url = os.getenv(base_url_env, base_url) if base_url_env else base_url
        self.base_url = raw_base_url.rstrip("/")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.max_retries = max_retries
        self.extra_body = extra_body or {}

    @property
    def enabled(self) -> bool:
        return bool(self.api_key)

    def complete(self, messages: list[ChatMessage]) -> str:
        if not self.api_key:
            raise RuntimeError("LLM API key is not set.")
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": item.role, "content": item.content} for item in messages],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        payload.update(self.extra_body)
        response = None
        last_error: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                response = requests.post(
                    f"{self.base_url}/chat/completions",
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
                sleep_seconds = min(2**attempt, 10)
                print(f"llm_retry={attempt}/{self.max_retries} wait={sleep_seconds}s error={type(exc).__name__}")
                time.sleep(sleep_seconds)
        if response is None:
            raise RuntimeError("LLM request failed.") from last_error
        data = response.json()
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(f"LLM response has no choices: {data}")
        content = choices[0].get("message", {}).get("content", "")
        if isinstance(content, list):
            return "".join(part.get("text", "") if isinstance(part, dict) else str(part) for part in content).strip()
        return str(content).strip()


class DeepSeekChatClient(OpenAICompatibleChatClient):
    def __init__(
        self,
        api_key: str | None = None,
        model: str = "deepseek-v4-pro",
        base_url: str = "https://api.deepseek.com",
        temperature: float = 0.2,
        max_tokens: int = 1400,
        timeout: int = 120,
        max_retries: int = 3,
        thinking: str | None = None,
        reasoning_effort: str | None = None,
    ):
        extra_body: dict[str, Any] = {}
        if thinking:
            extra_body["thinking"] = {"type": thinking}
        if reasoning_effort:
            extra_body["reasoning_effort"] = reasoning_effort
        super().__init__(
            api_key=api_key,
            api_key_env="DEEPSEEK_API_KEY",
            model=model,
            model_env="DEEPSEEK_MODEL",
            base_url=base_url,
            base_url_env="DEEPSEEK_BASE_URL",
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
            max_retries=max_retries,
            extra_body=extra_body,
        )

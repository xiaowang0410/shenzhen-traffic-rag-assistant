from __future__ import annotations

from LlmService.answer_generator import AnswerGenerator, RAGAnswer
from LlmService.clients import DeepSeekChatClient
from RagService.config import load_env_file, load_rag_config, resolve_path
from RetrieveService.retriever_service import RetrieverService


class QaService:
    def __init__(
        self,
        config_path: str = "config/rag.yaml",
        *,
        use_vector: bool = True,
        use_rerank: bool = True,
    ):
        load_env_file()
        self.config = load_rag_config(config_path)
        self.retriever = RetrieverService(
            config_path=config_path,
            config=self.config,
            use_vector=use_vector,
            use_rerank=use_rerank,
        )
        self.answer_generator = self._build_answer_generator()

    def answer(self, question: str, top_k: int = 5) -> RAGAnswer:
        hits = self.retriever.retrieve(question, top_k=top_k)
        return self.answer_generator.generate(question, hits)

    def _build_answer_generator(self) -> AnswerGenerator:
        llm = self.config["llm"]
        client = DeepSeekChatClient(
            model=llm.get("model", "deepseek-v4-pro"),
            base_url=llm.get("base_url", "https://api.deepseek.com"),
            temperature=float(llm.get("temperature", 0.2)),
            max_tokens=int(llm.get("max_tokens", 1400)),
            timeout=int(llm.get("timeout", 120)),
            thinking=llm.get("thinking"),
            reasoning_effort=llm.get("reasoning_effort"),
        )
        if not client.enabled:
            raise RuntimeError("DEEPSEEK_API_KEY is not set. Add it to .env or your environment.")
        return AnswerGenerator(client=client, prompt_path=resolve_path(llm["prompt"]))


__all__ = ["QaService"]

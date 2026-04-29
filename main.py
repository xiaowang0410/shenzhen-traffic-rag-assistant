from __future__ import annotations

from LlmService.answer_generator import RAGAnswer
from QaService.qa_service import QaService


def create_qa_service(
    config_path: str = "config/rag.yaml",
    *,
    use_vector: bool = True,
    use_rerank: bool = True,
) -> QaService:
    return QaService(
        config_path=config_path,
        use_vector=use_vector,
        use_rerank=use_rerank,
    )


def ask_answer(question: str, *, top_k: int = 5) -> RAGAnswer:
    service = create_qa_service()
    return service.answer(question, top_k=top_k)


def ask(question: str, *, top_k: int = 5) -> dict:
    result = ask_answer(question, top_k=top_k)
    return result.to_json()


__all__ = ["ask", "ask_answer", "create_qa_service", "QaService"]


if __name__ == "__main__":
    result = ask("广州今天限行吗", top_k=3)
    print(result["answer"])
    print("\n来源：")
    for source in result["sources"]:
        print(f"[{source['index']}] {source['title']} | {source['source_org']} | {source['source_url']}")

from __future__ import annotations

from dataclasses import dataclass

from KnowledgeBase.build_bm25_index import build_bm25_index_from_config
from KnowledgeBase.build_chunks import build_chunks_from_config
from KnowledgeBase.build_vector_index import build_vector_index_from_config


@dataclass(slots=True)
class KnowledgeBaseBuildResult:
    chunks: int
    bm25_documents: int
    vector_documents: int | None

    def to_json(self) -> dict[str, int | None]:
        return {
            "chunks": self.chunks,
            "bm25_documents": self.bm25_documents,
            "vector_documents": self.vector_documents,
        }


def create_knowledge_base(
    config_path: str = "config/rag.yaml",
    *,
    build_vector: bool = True,
    reset_vector: bool = False,
    vector_limit: int = 0,
) -> KnowledgeBaseBuildResult:
    chunks = build_chunks_from_config(config_path)
    bm25_index = build_bm25_index_from_config(config_path)
    vector_documents = None
    if build_vector:
        vector_documents = build_vector_index_from_config(
            config_path,
            reset=reset_vector,
            limit=vector_limit,
        )
    return KnowledgeBaseBuildResult(
        chunks=chunks,
        bm25_documents=int(bm25_index["doc_count"]),
        vector_documents=vector_documents,
    )


__all__ = ["KnowledgeBaseBuildResult", "create_knowledge_base"]

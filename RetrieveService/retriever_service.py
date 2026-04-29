from __future__ import annotations

from RagService.config import load_env_file, load_rag_config, resolve_path
from RagService.embeddings import DashScopeEmbeddingClient
from RagService.reranker import DashScopeReranker
from RagService.schemas import SearchHit
from RetrieveService.hybrid_retriever import HybridRetriever


class RetrieverService:
    def __init__(
        self,
        config_path: str = "config/rag.yaml",
        *,
        config: dict | None = None,
        use_vector: bool = True,
        use_rerank: bool = True,
    ):
        load_env_file()
        self.config = config or load_rag_config(config_path)
        self.use_vector = use_vector
        self.use_rerank = use_rerank
        self.retriever = self._build_retriever()

    def retrieve(self, question: str, top_k: int | None = None) -> list[SearchHit]:
        bm25 = self.config["bm25"]
        vector = self.config["vector"]
        hybrid = self.config["hybrid"]
        rerank = self.config["rerank"]
        return self.retriever.search(
            question,
            bm25_top_k=int(bm25["top_k"]),
            vector_top_k=int(vector["top_k"]),
            final_top_k=top_k or int(hybrid["final_top_k"]),
            use_vector=self.use_vector,
            use_rerank=self.use_rerank and bool(rerank.get("enabled", True)),
            bm25_weight=float(hybrid["bm25_weight"]),
            vector_weight=float(hybrid["vector_weight"]),
            rrf_k=int(hybrid["rrf_k"]),
        )

    def _build_retriever(self) -> HybridRetriever:
        paths = self.config["paths"]
        embedding = self.config["embedding"]
        vector = self.config["vector"]
        rerank = self.config["rerank"]
        return HybridRetriever(
            chunks_path=resolve_path(paths["chunks"]),
            bm25_index_path=resolve_path(paths["bm25_index"]),
            chroma_dir=resolve_path(paths["chroma_dir"]),
            collection_name=vector["collection"],
            embedder=DashScopeEmbeddingClient(
                model=embedding["model"],
                dimensions=int(embedding["dimensions"]) if embedding.get("dimensions") else None,
                base_url=embedding["base_url"],
            ),
            reranker=DashScopeReranker(model=rerank["model"], endpoint=rerank["endpoint"]),
        )


__all__ = ["RetrieverService"]

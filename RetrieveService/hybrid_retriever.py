from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from threading import Lock

from RagService.bm25 import BM25Index
from RagService.chunking import load_chunks
from RagService.embeddings import DashScopeEmbeddingClient
from RagService.ranking_rules import apply_legal_ranking_rules
from RagService.reranker import DashScopeReranker
from RagService.schemas import Chunk, SearchHit
from RagService.vector_store import ChromaVectorStore


_CHROMA_READ_LOCK = Lock()


def rrf_fuse(result_lists: list[list[SearchHit]], weights: list[float], rrf_k: int = 60) -> list[SearchHit]:
    scores: dict[str, float] = defaultdict(float)
    hit_map: dict[str, SearchHit] = {}
    debug_sources: dict[str, list[str]] = defaultdict(list)
    for results, weight in zip(result_lists, weights):
        raw_scores = [hit.score for hit in results]
        min_score = min(raw_scores) if raw_scores else 0.0
        max_score = max(raw_scores) if raw_scores else 0.0
        score_range = max(max_score - min_score, 1e-9)
        for rank, hit in enumerate(results, start=1):
            chunk_id = hit.chunk.chunk_id
            normalized_score = (hit.score - min_score) / score_range
            rrf_score = 1.0 / (rrf_k + rank)
            scores[chunk_id] += weight * (0.7 * normalized_score + 0.3 * rrf_score)
            debug_sources[chunk_id].append(hit.source)
            if chunk_id not in hit_map:
                hit_map[chunk_id] = hit
            else:
                existing = hit_map[chunk_id]
                existing.bm25_score = existing.bm25_score if existing.bm25_score is not None else hit.bm25_score
                existing.vector_score = existing.vector_score if existing.vector_score is not None else hit.vector_score
    fused: list[SearchHit] = []
    for chunk_id, score in scores.items():
        hit = hit_map[chunk_id]
        hit.score = score
        hit.rrf_score = score
        hit.source = "+".join(sorted(set(debug_sources[chunk_id])))
        fused.append(hit)
    return sorted(fused, key=lambda hit: hit.score, reverse=True)


class HybridRetriever:
    def __init__(
        self,
        chunks_path: Path,
        bm25_index_path: Path,
        chroma_dir: Path,
        collection_name: str = "shenzhen_traffic_law",
        embedder: DashScopeEmbeddingClient | None = None,
        reranker: DashScopeReranker | None = None,
    ):
        self.chunks = load_chunks(chunks_path)
        self.chunks_by_id: dict[str, Chunk] = {chunk.chunk_id: chunk for chunk in self.chunks}
        self.bm25 = BM25Index.load(chunks_path, bm25_index_path)
        self.chroma_dir = chroma_dir
        self.collection_name = collection_name
        self.embedder = embedder or DashScopeEmbeddingClient()
        self.reranker = reranker or DashScopeReranker()

    def vector_search(self, query: str, top_k: int) -> list[SearchHit]:
        if not self.embedder.enabled:
            raise RuntimeError("DASHSCOPE_API_KEY is not set. Chroma vector search requires text-embedding-v4.")
        if not self.chroma_dir.exists():
            raise RuntimeError("Chroma vector index does not exist. Run KnowledgeBase.create_knowledge_base first.")
        query_embedding = self.embedder.embed_one(query)
        # Chroma PersistentClient can fail when multiple threads open the same local
        # collection at once on Windows, so parallel evaluation serializes Chroma reads.
        with _CHROMA_READ_LOCK:
            store = ChromaVectorStore(self.chroma_dir, self.collection_name)
            # chunks.jsonl is already built from current authoritative documents only.
            # Avoid Chroma metadata filters here; local Chroma 1.5.x on Windows can fail
            # while loading HNSW when a unicode `where` filter is applied.
            try:
                return store.search(query_embedding, self.chunks_by_id, top_k=top_k, where=None)
            finally:
                store.close()

    def search(
        self,
        query: str,
        bm25_top_k: int = 30,
        vector_top_k: int = 30,
        final_top_k: int = 8,
        use_vector: bool = True,
        use_rerank: bool = True,
        bm25_weight: float = 0.45,
        vector_weight: float = 0.55,
        rrf_k: int = 60,
    ) -> list[SearchHit]:
        bm25_hits = self.bm25.search(query, top_k=bm25_top_k)
        result_lists = [bm25_hits]
        weights = [bm25_weight]
        vector_hits: list[SearchHit] = []
        if use_vector:
            vector_hits = self.vector_search(query, top_k=vector_top_k)
            if vector_hits:
                result_lists.append(vector_hits)
                weights.append(vector_weight)
        fused = rrf_fuse(result_lists, weights, rrf_k=rrf_k)
        if use_rerank and self.reranker.enabled:
            fused = self.reranker.rerank(query, fused[: max(final_top_k * 3, 20)], top_n=max(final_top_k * 2, 12))
        ranked = apply_legal_ranking_rules(query, fused)
        return ranked[:final_top_k]

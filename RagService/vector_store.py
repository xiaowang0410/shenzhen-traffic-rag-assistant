from __future__ import annotations

from pathlib import Path

from RagService.embeddings import DashScopeEmbeddingClient
from RagService.schemas import Chunk, SearchHit


class ChromaVectorStore:
    def __init__(self, persist_dir: Path, collection_name: str = "shenzhen_traffic_law"):
        import chromadb

        persist_dir = persist_dir.resolve()
        persist_dir.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(persist_dir))
        self.collection_name = collection_name
        try:
            self.collection = self.client.get_collection(name=collection_name)
            return
        except Exception:
            pass
        self.collection = self.client.create_collection(
            name=collection_name,
            configuration={
                "hnsw": {
                    "space": "cosine",
                    "ef_construction": 100,
                    "ef_search": 100,
                    "max_neighbors": 16,
                    "num_threads": 1,
                    "batch_size": 10,
                    "sync_threshold": 10,
                }
            },
        )

    def reset(self, collection_name: str = "shenzhen_traffic_law") -> None:
        try:
            self.client.delete_collection(collection_name)
        except Exception:
            pass
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            configuration={
                "hnsw": {
                    "space": "cosine",
                    "ef_construction": 100,
                    "ef_search": 100,
                    "max_neighbors": 16,
                    "num_threads": 1,
                    "batch_size": 10,
                    "sync_threshold": 10,
                }
            },
        )

    def close(self) -> None:
        close = getattr(self.client, "close", None)
        if close is not None:
            close()

    def add_chunks(
        self,
        chunks: list[Chunk],
        embedder: DashScopeEmbeddingClient,
        batch_size: int = 10,
        skip_existing: bool = True,
    ) -> int:
        if skip_existing and self.collection.count() > 0:
            existing = set(self.collection.get(include=[])["ids"])
            chunks = [chunk for chunk in chunks if chunk.chunk_id not in existing]
            print(f"skip_existing_vectors={len(existing)} remaining={len(chunks)}")
        count = 0
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            texts = [chunk.text for chunk in batch]
            embeddings = embedder.embed(texts)
            self.collection.upsert(
                ids=[chunk.chunk_id for chunk in batch],
                documents=texts,
                embeddings=embeddings,
                metadatas=[chunk.chroma_metadata() for chunk in batch],
            )
            count += len(batch)
            print(f"indexed_vectors={count}/{len(chunks)}")
        return count

    def search(
        self,
        query_embedding: list[float],
        chunks_by_id: dict[str, Chunk],
        top_k: int = 30,
        where: dict | None = None,
    ) -> list[SearchHit]:
        query_kwargs = {
            "query_embeddings": [query_embedding],
            "n_results": top_k,
            "include": ["distances", "documents", "metadatas"],
        }
        if where is not None:
            query_kwargs["where"] = where
        result = self.collection.query(**query_kwargs)
        ids = result.get("ids", [[]])[0]
        distances = result.get("distances", [[]])[0]
        hits: list[SearchHit] = []
        for chunk_id, distance in zip(ids, distances):
            chunk = chunks_by_id.get(chunk_id)
            if not chunk:
                continue
            score = 1.0 - float(distance)
            hits.append(SearchHit(chunk=chunk, score=score, vector_score=score, source="vector"))
        return hits

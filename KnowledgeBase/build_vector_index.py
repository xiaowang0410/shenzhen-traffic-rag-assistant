from __future__ import annotations

import shutil

from RagService.chunking import load_chunks
from RagService.config import ROOT, load_env_file, load_rag_config, resolve_path
from RagService.embeddings import DashScopeEmbeddingClient
from RagService.vector_store import ChromaVectorStore


def validate_vector_store_reset_target(config_path: str = "config/rag.yaml") -> None:
    config = load_rag_config(config_path)
    chroma_dir = resolve_path(config["paths"]["chroma_dir"])
    if not chroma_dir.exists():
        return

    reset_dir = chroma_dir.resolve()
    root_dir = ROOT.resolve()
    if not reset_dir.is_relative_to(root_dir):
        raise RuntimeError(f"Refusing to reset vector store outside project root: {reset_dir}")


def build_vector_index_from_config(
    config_path: str = "config/rag.yaml",
    *,
    reset: bool = False,
    limit: int = 0,
) -> int:
    load_env_file()
    config = load_rag_config(config_path)
    paths = config["paths"]
    embedding = config["embedding"]
    vector = config["vector"]

    chunks = load_chunks(resolve_path(paths["chunks"]))
    if limit:
        chunks = chunks[:limit]

    embedder = DashScopeEmbeddingClient(
        model=embedding["model"],
        dimensions=int(embedding["dimensions"]) if embedding.get("dimensions") else None,
        base_url=embedding["base_url"],
    )
    if not embedder.enabled:
        raise RuntimeError("DASHSCOPE_API_KEY is not set. Vector index builds require an embedding provider.")

    chroma_dir = resolve_path(paths["chroma_dir"])
    if reset and chroma_dir.exists():
        validate_vector_store_reset_target(config_path)
        shutil.rmtree(chroma_dir)
        chroma_dir.mkdir(parents=True, exist_ok=True)

    store = ChromaVectorStore(chroma_dir, vector["collection"])
    try:
        count = store.add_chunks(chunks, embedder, batch_size=int(embedding["batch_size"]))
        if chunks:
            warmup_embedding = embedder.embed_one(chunks[0].text)
            store.search(warmup_embedding, {chunk.chunk_id: chunk for chunk in chunks}, top_k=1, where=None)
    finally:
        store.close()
    return count


__all__ = ["build_vector_index_from_config", "validate_vector_store_reset_target"]

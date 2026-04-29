from __future__ import annotations

from RagService.chunking import build_chunks as build_rag_chunks
from RagService.config import load_rag_config, resolve_path


def build_chunks_from_config(config_path: str = "config/rag.yaml") -> int:
    config = load_rag_config(config_path)
    paths = config["paths"]
    chunking = config["chunking"]
    return build_rag_chunks(
        documents_index=resolve_path(paths["documents_index"]),
        output_path=resolve_path(paths["chunks"]),
        min_chars=int(chunking["min_chars"]),
        max_chars=int(chunking["max_chars"]),
        overlap_chars=int(chunking["overlap_chars"]),
    )


__all__ = ["build_chunks_from_config"]

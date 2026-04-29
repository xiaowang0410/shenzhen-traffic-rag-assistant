from __future__ import annotations

from typing import Any

from RagService.bm25 import build_bm25_index
from RagService.config import load_rag_config, resolve_path


def build_bm25_index_from_config(config_path: str = "config/rag.yaml") -> dict[str, Any]:
    config = load_rag_config(config_path)
    paths = config["paths"]
    bm25 = config["bm25"]
    return build_bm25_index(
        chunks_path=resolve_path(paths["chunks"]),
        output_path=resolve_path(paths["bm25_index"]),
        k1=float(bm25["k1"]),
        b=float(bm25["b"]),
    )


__all__ = ["build_bm25_index_from_config"]

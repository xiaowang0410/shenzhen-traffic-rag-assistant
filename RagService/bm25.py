from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

from RagService.chunking import load_chunks
from RagService.schemas import Chunk, SearchHit


WORD_PATTERN = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]")
QUERY_SYNONYMS = {
    "外地车": "非深圳号牌 载客汽车 小汽车 临时通行许可 免限行 早晚高峰",
    "外地牌": "非深圳号牌 载客汽车 小汽车 临时通行许可 免限行",
    "外牌": "非深圳号牌 载客汽车 小汽车 临时通行许可 免限行",
    "电动车": "电动自行车 非机动车",
    "电摩": "摩托车 电动摩托车 电动自行车",
    "认定书": "道路交通事故认定书 复核",
    "不服": "异议 复核",
    "申诉": "复核 行政复议 撤销",
    "快速路": "城市快速路 高速公路 快速路",
}


def tokenize(text: str) -> list[str]:
    raw = [m.group(0).lower() for m in WORD_PATTERN.finditer(text)]
    tokens: list[str] = []
    cjk_buffer: list[str] = []
    for token in raw:
        if len(token) == 1 and "\u4e00" <= token <= "\u9fff":
            cjk_buffer.append(token)
        else:
            if cjk_buffer:
                tokens.extend(cjk_buffer)
                tokens.extend("".join(cjk_buffer[i : i + 2]) for i in range(len(cjk_buffer) - 1))
                tokens.extend("".join(cjk_buffer[i : i + 3]) for i in range(len(cjk_buffer) - 2))
                cjk_buffer = []
            tokens.append(token)
    if cjk_buffer:
        tokens.extend(cjk_buffer)
        tokens.extend("".join(cjk_buffer[i : i + 2]) for i in range(len(cjk_buffer) - 1))
        tokens.extend("".join(cjk_buffer[i : i + 3]) for i in range(len(cjk_buffer) - 2))
    return [t for t in tokens if t.strip()]


def expand_query(query: str) -> str:
    additions = [value for key, value in QUERY_SYNONYMS.items() if key in query]
    if not additions:
        return query
    return query + " " + " ".join(additions)


def build_bm25_index(chunks_path: Path, output_path: Path, k1: float = 1.5, b: float = 0.75) -> dict[str, Any]:
    chunks = load_chunks(chunks_path)
    documents: list[dict[str, Any]] = []
    df: Counter[str] = Counter()
    total_length = 0

    for chunk in chunks:
        weighted_text = " ".join(
            [
                (chunk.title + " ") * 5,
                ((chunk.category or "") + " ") * 2,
                ((chunk.subcategory or "") + " ") * 3,
                (" ".join(chunk.tags) + " ") * 4,
                chunk.text,
            ]
        )
        tokens = tokenize(weighted_text)
        tf = Counter(tokens)
        total_length += len(tokens)
        df.update(tf.keys())
        documents.append({"chunk_id": chunk.chunk_id, "length": len(tokens), "term_freq": dict(tf)})

    doc_count = len(documents)
    avgdl = total_length / doc_count if doc_count else 0
    idf = {
        term: math.log(1 + (doc_count - freq + 0.5) / (freq + 0.5))
        for term, freq in df.items()
    }
    index = {
        "version": 1,
        "doc_count": doc_count,
        "avgdl": avgdl,
        "k1": k1,
        "b": b,
        "idf": idf,
        "documents": documents,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(index, ensure_ascii=False), encoding="utf-8")
    return index


class BM25Index:
    def __init__(self, chunks: list[Chunk], index: dict[str, Any]):
        self.chunks = {chunk.chunk_id: chunk for chunk in chunks}
        self.index = index
        self.documents = index["documents"]
        self.idf = index["idf"]
        self.avgdl = float(index.get("avgdl") or 1)
        self.k1 = float(index.get("k1") or 1.5)
        self.b = float(index.get("b") or 0.75)

    @classmethod
    def load(cls, chunks_path: Path, index_path: Path) -> "BM25Index":
        chunks = load_chunks(chunks_path)
        index = json.loads(index_path.read_text(encoding="utf-8"))
        return cls(chunks, index)

    def search(self, query: str, top_k: int = 30) -> list[SearchHit]:
        query_terms = tokenize(expand_query(query))
        if not query_terms:
            return []
        query_counts = Counter(query_terms)
        hits: list[SearchHit] = []
        for doc in self.documents:
            score = 0.0
            length = float(doc["length"]) or 1.0
            tf = doc["term_freq"]
            for term, qf in query_counts.items():
                freq = tf.get(term, 0)
                if not freq:
                    continue
                idf = float(self.idf.get(term) or 0.0)
                denom = freq + self.k1 * (1 - self.b + self.b * length / self.avgdl)
                score += idf * (freq * (self.k1 + 1) / denom) * qf
            if score > 0:
                chunk = self.chunks.get(doc["chunk_id"])
                if chunk:
                    hits.append(SearchHit(chunk=chunk, score=score, bm25_score=score, source="bm25"))
        return sorted(hits, key=lambda hit: hit.score, reverse=True)[:top_k]

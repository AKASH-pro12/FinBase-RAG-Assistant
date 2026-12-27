"""Safe JSON-persisted BM25 lexical index over the canonical corpus.

Design notes:
- Uses plain JSON instead of pickle so loading persisted indexes has zero code-execution risk.
- Tokenizer preserves exact identifiers, error codes, hyphenated policy codes, currency
  figures, and percentages (e.g., `fb-pol-pl-2026-v4`, `u69`, `₹5,00,000`, `7.50%`).
- Indexes `chunk.text` plus preserved metadata IDs (`clause_ids`, `faq_ids`, `merged_section_ids`)
  so queries referencing deduplicated/merged clause IDs match their canonical chunk at rank 1.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi

from src.schemas import ChunkRecord, RetrievedChunk

# Preserve hyphenated policy codes, decimals/percentages, currency numbers, and words
_TOKEN_RE = re.compile(
    r"(?:₹[\d,]+(?:\.\d+)?[lkm]?|[a-z0-9]+(?:-[a-z0-9]+)+|[a-z0-9]+(?:\.[0-9]+)?%?)",
    re.IGNORECASE,
)

# Minimal stopword list so short technical/financial terms like "no", "in", "2", "t" remain safe
_STOPWORDS = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "from", "your", "have",
        "are", "was", "were", "will", "would", "can", "could", "should",
        "what", "when", "where", "which", "who", "how", "does", "did",
        "has", "had", "been", "being", "about", "into", "over", "under",
        "than", "then", "also", "all", "any", "its", "our", "you", "they",
        "them", "their", "but", "not",
    }
)


def tokenize(text: str) -> list[str]:
    """Tokenize text preserving policy/error codes, percentages, and rupee figures."""
    raw_tokens = _TOKEN_RE.findall(text.lower())
    out: list[str] = []
    for tok in raw_tokens:
        if tok in _STOPWORDS:
            continue
        out.append(tok)
        # Also emit comma-stripped currency numbers (e.g. ₹1,00,000 -> 100000) for flexible matching
        if tok.startswith("₹"):
            digits = tok[1:].replace(",", "")
            if digits:
                out.append(digits)
        # Also split hyphenated codes so partial queries like "WLTH" or "PL-REG-047" both hit
        elif "-" in tok and len(tok) > 3:
            for part in tok.split("-"):
                if len(part) >= 2 and part not in _STOPWORDS:
                    out.append(part)
    return out


class BM25Store:
    """BM25Okapi index with safe JSON persistence."""

    def __init__(
        self,
        chunk_ids: list[str],
        texts: list[str],
        metadatas: list[dict[str, Any]],
        tokenized_corpus: list[list[str]],
    ) -> None:
        self.chunk_ids = chunk_ids
        self.texts = texts
        self.metadatas = metadatas
        self.tokenized_corpus = tokenized_corpus
        self._bm25 = BM25Okapi(tokenized_corpus) if tokenized_corpus else None

    @classmethod
    def from_chunks(cls, chunks: list[ChunkRecord]) -> "BM25Store":
        chunk_ids: list[str] = []
        texts: list[str] = []
        metadatas: list[dict[str, Any]] = []
        tokenized_corpus: list[list[str]] = []

        for c in chunks:
            meta = c.metadata
            # Include all preserved merged clause/FAQ/section IDs in the searchable lexical text
            extra_ids = " ".join(
                str(x)
                for key in ("clause_ids", "faq_ids", "merged_section_ids")
                for x in (meta.get(key) or [])
            )
            searchable = f"{c.text}\n{extra_ids}" if extra_ids else c.text
            chunk_ids.append(c.chunk_id)
            texts.append(c.text)
            metadatas.append(meta)
            tokenized_corpus.append(tokenize(searchable))

        return cls(chunk_ids, texts, metadatas, tokenized_corpus)

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "chunk_ids": self.chunk_ids,
            "texts": self.texts,
            "metadatas": self.metadatas,
            "tokenized_corpus": self.tokenized_corpus,
        }
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "BM25Store":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            chunk_ids=payload["chunk_ids"],
            texts=payload["texts"],
            metadatas=payload["metadatas"],
            tokenized_corpus=payload["tokenized_corpus"],
        )

    def count(self) -> int:
        return len(self.chunk_ids)

    def query(self, query_text: str, top_k: int = 10) -> list[RetrievedChunk]:
        if not self._bm25 or not self.chunk_ids:
            return []
        q_tokens = tokenize(query_text)
        if not q_tokens:
            return []
        scores = self._bm25.get_scores(q_tokens)
        ranked_idx = sorted(range(len(scores)), key=lambda i: float(scores[i]), reverse=True)

        results: list[RetrievedChunk] = []
        rank = 1
        for idx in ranked_idx:
            score = float(scores[idx])
            if score <= 0.0:
                continue
            results.append(
                RetrievedChunk(
                    chunk_id=self.chunk_ids[idx],
                    text=self.texts[idx],
                    metadata=dict(self.metadatas[idx]),
                    bm25_score=round(score, 6),
                    bm25_rank=rank,
                    retrieval_source="bm25",
                )
            )
            rank += 1
            if len(results) >= top_k:
                break
        return results

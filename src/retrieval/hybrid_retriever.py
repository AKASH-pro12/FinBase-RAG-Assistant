"""Hybrid retriever combining ChromaDB dense search + BM25 via Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any

from src.config import Settings, get_settings
from src.retrieval.bm25_store import BM25Store
from src.retrieval.embeddings import EmbeddingService
from src.retrieval.vector_store import ChromaVectorStore
from src.schemas import RetrievedChunk


def _content_fingerprint(text: str) -> str:
    """Fingerprint normalized chunk body to prevent near-exact duplicate flooding."""
    norm = re.sub(r"\s+", " ", text).strip().lower()
    return hashlib.sha256(norm[:600].encode("utf-8")).hexdigest()


@dataclass
class RetrievalResponse:
    """Structured output returned by HybridRetriever including relevance gate status."""

    query: str
    results: list[RetrievedChunk]
    is_relevant: bool
    top_dense_score: float
    top_bm25_score: float
    top_rrf_score: float
    gate_reason: str
    embed_latency_ms: float
    retrieval_latency_ms: float


class HybridRetriever:
    """Reciprocal Rank Fusion (RRF) over dense ChromaDB + sparse BM25 canonical indexes."""

    def __init__(
        self,
        embedding_service: EmbeddingService,
        vector_store: ChromaVectorStore,
        bm25_store: BM25Store,
        settings: Settings | None = None,
    ) -> None:
        self.embedder = embedding_service
        self.vector_store = vector_store
        self.bm25_store = bm25_store
        self.settings = settings or get_settings()

    def _fuse_rrf(
        self,
        dense_hits: list[RetrievedChunk],
        bm25_hits: list[RetrievedChunk],
        rrf_k: int,
        dense_weight: float,
        bm25_weight: float,
        query: str = "",
    ) -> list[RetrievedChunk]:
        """Combine dense & lexical candidate lists using weighted Reciprocal Rank Fusion."""
        fused: dict[str, RetrievedChunk] = {}

        for hit in dense_hits:
            assert hit.dense_rank is not None
            contrib = dense_weight / (rrf_k + hit.dense_rank)
            fused[hit.chunk_id] = RetrievedChunk(
                chunk_id=hit.chunk_id,
                text=hit.text,
                metadata=dict(hit.metadata),
                dense_score=hit.dense_score,
                bm25_score=None,
                rrf_score=contrib,
                dense_rank=hit.dense_rank,
                bm25_rank=None,
                retrieval_source="dense",
            )

        for hit in bm25_hits:
            assert hit.bm25_rank is not None
            contrib = bm25_weight / (rrf_k + hit.bm25_rank)
            if hit.chunk_id in fused:
                existing = fused[hit.chunk_id]
                existing.bm25_score = hit.bm25_score
                existing.bm25_rank = hit.bm25_rank
                existing.rrf_score += contrib
                existing.retrieval_source = "hybrid"
            else:
                fused[hit.chunk_id] = RetrievedChunk(
                    chunk_id=hit.chunk_id,
                    text=hit.text,
                    metadata=dict(hit.metadata),
                    dense_score=None,
                    bm25_score=hit.bm25_score,
                    rrf_score=contrib,
                    dense_rank=None,
                    bm25_rank=hit.bm25_rank,
                    retrieval_source="bm25",
                )

        # Extract any explicit hyphenated/alphanumeric codes from query for deterministic tie-breaking
        query_codes = {
            tok.upper()
            for tok in re.findall(r"\b[A-Za-z]{1,6}(?:-[A-Za-z0-9]{1,6})+\b|\bU\d{2}\b", query)
        }

        def _sort_key(r: RetrievedChunk) -> tuple[float, int, int, float]:
            code_hits = 0
            if query_codes:
                clause_set = {str(c).upper() for c in (r.metadata.get("clause_ids") or [])}
                txt_up = r.text.upper()
                code_hits = sum(1 for code in query_codes if code in clause_set or code in txt_up)
            is_both = 1 if r.retrieval_source == "hybrid" else 0
            return (round(r.rrf_score, 8), code_hits, is_both, r.dense_score or 0.0)

        ranked = sorted(fused.values(), key=_sort_key, reverse=True)
        for item in ranked:
            item.rrf_score = round(item.rrf_score, 6)
        return ranked

    def _deduplicate_top_k(
        self,
        candidates: list[RetrievedChunk],
        top_k: int,
    ) -> list[RetrievedChunk]:
        """Eliminate identical chunk bodies without artificially capping valid same-source sections."""
        selected: list[RetrievedChunk] = []
        seen_ids: set[str] = set()
        seen_fps: set[str] = set()

        for cand in candidates:
            if cand.chunk_id in seen_ids:
                continue
            fp = _content_fingerprint(cand.text)
            if fp in seen_fps:
                continue
            seen_ids.add(cand.chunk_id)
            seen_fps.add(fp)
            selected.append(cand)
            if len(selected) >= top_k:
                break
        return selected

    def _evaluate_relevance_gate(
        self,
        top_dense: float,
        top_bm25: float,
        min_dense: float,
        min_bm25: float,
    ) -> tuple[bool, str]:
        """Pass query if strong semantic OR strong exact-keyword match exists."""
        if top_dense >= min_dense:
            return True, f"dense_pass ({top_dense:.3f} >= {min_dense:.3f})"
        if top_bm25 >= min_bm25:
            return True, f"bm25_pass ({top_bm25:.3f} >= {min_bm25:.3f})"
        return (
            False,
            f"below_threshold (dense={top_dense:.3f} < {min_dense:.3f}, bm25={top_bm25:.3f} < {min_bm25:.3f})",
        )

    def retrieve(
        self,
        query: str,
        top_k_final: int | None = None,
        top_k_dense: int | None = None,
        top_k_bm25: int | None = None,
        rrf_k: int | None = None,
        dense_weight: float | None = None,
        bm25_weight: float | None = None,
        min_dense_similarity: float | None = None,
        min_bm25_score: float | None = None,
        where: dict[str, Any] | None = None,
    ) -> RetrievalResponse:
        """Execute dense + BM25 hybrid retrieval with RRF fusion and relevance gating."""
        import time

        s = self.settings
        k_final = top_k_final if top_k_final is not None else s.top_k_final
        k_dense = top_k_dense if top_k_dense is not None else s.top_k_dense
        k_bm25 = top_k_bm25 if top_k_bm25 is not None else s.top_k_bm25
        _rrf_k = rrf_k if rrf_k is not None else s.rrf_k
        w_dense = dense_weight if dense_weight is not None else s.rrf_dense_weight
        w_bm25 = bm25_weight if bm25_weight is not None else s.rrf_bm25_weight
        th_dense = min_dense_similarity if min_dense_similarity is not None else s.min_dense_similarity
        th_bm25 = min_bm25_score if min_bm25_score is not None else s.min_bm25_score

        t0 = time.perf_counter()
        q_vec, embed_s = self.embedder.embed_query(query)
        dense_hits = self.vector_store.query(q_vec, top_k=k_dense, where=where)
        bm25_hits = self.bm25_store.query(query, top_k=k_bm25)

        fused = self._fuse_rrf(dense_hits, bm25_hits, _rrf_k, w_dense, w_bm25, query=query)
        final = self._deduplicate_top_k(fused, top_k=k_final)
        total_ms = (time.perf_counter() - t0) * 1000.0

        top_dense = max((h.dense_score or 0.0 for h in dense_hits), default=0.0)
        top_bm25 = max((h.bm25_score or 0.0 for h in bm25_hits), default=0.0)
        top_rrf = final[0].rrf_score if final else 0.0
        is_rel, reason = self._evaluate_relevance_gate(top_dense, top_bm25, th_dense, th_bm25)

        return RetrievalResponse(
            query=query,
            results=final,
            is_relevant=is_rel,
            top_dense_score=round(top_dense, 6),
            top_bm25_score=round(top_bm25, 6),
            top_rrf_score=round(top_rrf, 6),
            gate_reason=reason,
            embed_latency_ms=round(embed_s * 1000.0, 2),
            retrieval_latency_ms=round(total_ms, 2),
        )

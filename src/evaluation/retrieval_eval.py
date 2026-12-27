"""Phase 2 retrieval benchmark: naive dense vs canonical dense vs canonical hybrid (RRF) + threshold tuning."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from src.config import get_settings
from src.retrieval.bm25_store import BM25Store
from src.retrieval.embeddings import EmbeddingService
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.vector_store import ChromaVectorStore
from src.schemas import RetrievedChunk


def _is_chunk_relevant(chunk: RetrievedChunk, case: dict[str, Any]) -> bool:
    """Fair apples-to-apples relevance check across naive & canonical chunks.

    Checks exact source PDF + every required term group inside chunk text OR
    preserved metadata IDs (`clause_ids`, `faq_ids`, `merged_section_ids`).
    """
    if chunk.metadata.get("source") != case["expected_source"]:
        return False
    extra_ids = " ".join(
        str(x)
        for key in ("clause_ids", "faq_ids", "merged_section_ids")
        for x in (chunk.metadata.get(key) or [])
    )
    haystack = f"{chunk.text}\n{extra_ids}".lower()
    for term_group in case["required_terms_all"]:
        if not any(term.lower() in haystack for term in term_group):
            return False
    return True


def _metrics_for_runs(
    per_query: list[dict[str, Any]],
    ks: tuple[int, ...] = (1, 3, 5),
) -> dict[str, Any]:
    n = len(per_query)
    if n == 0:
        return {}
    metrics: dict[str, Any] = {"query_count": n}
    for k in ks:
        hits = sum(1 for q in per_query if q["first_relevant_rank"] is not None and q["first_relevant_rank"] <= k)
        metrics[f"hit@{k}"] = round(hits / n, 4)
        # Binary-group Recall@K: since each benchmark case asks for one target policy fact/clause,
        # Recall@K equals fraction of queries with at least one relevant chunk within top-K
        metrics[f"recall@{k}"] = round(hits / n, 4)
    mrr = sum(
        (1.0 / q["first_relevant_rank"]) if q["first_relevant_rank"] is not None else 0.0
        for q in per_query
    ) / n
    metrics["mrr"] = round(mrr, 4)
    metrics["avg_latency_ms"] = round(sum(q["latency_ms"] for q in per_query) / n, 2)
    return metrics


def _tune_threshold(
    in_scope_scores: list[dict[str, float]],
    oos_scores: list[dict[str, float]],
) -> dict[str, Any]:
    """Sweep candidate dense-similarity thresholds to show real precision/recall trade-off."""
    candidates = [round(0.40 + 0.02 * i, 2) for i in range(21)]  # 0.40 .. 0.80
    sweep = []
    best = None
    for th in candidates:
        tp = sum(1 for s in in_scope_scores if s["top_dense"] >= th)
        fn = len(in_scope_scores) - tp
        tn = sum(1 for s in oos_scores if s["top_dense"] < th)
        fp = len(oos_scores) - tn
        tpr = tp / max(1, len(in_scope_scores))
        tnr = tn / max(1, len(oos_scores))
        balanced_acc = (tpr + tnr) / 2.0
        row = {
            "dense_threshold": th,
            "in_scope_pass": tp,
            "in_scope_blocked": fn,
            "oos_blocked": tn,
            "oos_leaked": fp,
            "tpr": round(tpr, 4),
            "tnr": round(tnr, 4),
            "balanced_accuracy": round(balanced_acc, 4),
        }
        sweep.append(row)
        if best is None or (row["balanced_accuracy"], row["tpr"]) > (best["balanced_accuracy"], best["tpr"]):
            best = row

    in_dense = [s["top_dense"] for s in in_scope_scores]
    oos_dense = [s["top_dense"] for s in oos_scores]
    in_bm25 = [s["top_bm25"] for s in in_scope_scores]
    oos_bm25 = [s["top_bm25"] for s in oos_scores]

    return {
        "in_scope_dense_min_max_avg": [round(min(in_dense), 4), round(max(in_dense), 4), round(sum(in_dense) / len(in_dense), 4)],
        "oos_dense_min_max_avg": [round(min(oos_dense), 4), round(max(oos_dense), 4), round(sum(oos_dense) / len(oos_dense), 4)],
        "in_scope_bm25_min_max_avg": [round(min(in_bm25), 4), round(max(in_bm25), 4), round(sum(in_bm25) / len(in_bm25), 4)],
        "oos_bm25_min_max_avg": [round(min(oos_bm25), 4), round(max(oos_bm25), 4), round(sum(oos_bm25) / len(oos_bm25), 4)],
        "recommended_dense_threshold": best["dense_threshold"] if best else 0.55,
        "recommended_point": best,
        "sweep": sweep,
    }


def run_retrieval_benchmark(top_k: int = 5) -> dict[str, Any]:
    """Run all three retrieval modes on the benchmark and save JSON report."""
    settings = get_settings()
    bench = json.loads(
        (settings.artifacts_dir.parent / "src" / "evaluation" / "retrieval_benchmark.json").read_text(encoding="utf-8")
    )
    in_scope = bench["in_scope"]
    out_of_scope = bench["out_of_scope"]

    embedder = EmbeddingService(settings.embedding_model)
    naive_store = ChromaVectorStore(settings.vector_store_dir, settings.chroma_collection_naive)
    canon_store = ChromaVectorStore(settings.vector_store_dir, settings.chroma_collection_canonical)
    bm25_store = BM25Store.load(settings.bm25_index_path)
    hybrid = HybridRetriever(embedder, canon_store, bm25_store, settings=settings)

    runs: dict[str, list[dict[str, Any]]] = {
        "naive_dense": [],
        "canonical_dense": [],
        "canonical_hybrid": [],
    }
    in_scope_score_log: list[dict[str, Any]] = []
    oos_score_log: list[dict[str, Any]] = []

    for case in in_scope:
        q = case["query"]
        # 1) naive dense
        t0 = time.perf_counter()
        q_vec, _ = embedder.embed_query(q)
        n_hits = naive_store.query(q_vec, top_k=top_k)
        n_ms = (time.perf_counter() - t0) * 1000.0
        n_rank = next((i for i, h in enumerate(n_hits, 1) if _is_chunk_relevant(h, case)), None)
        runs["naive_dense"].append(
            {
                "id": case["id"],
                "query_type": case["query_type"],
                "category": case["category"],
                "first_relevant_rank": n_rank,
                "top_chunk": n_hits[0].chunk_id if n_hits else None,
                "top_score": n_hits[0].dense_score if n_hits else 0.0,
                "latency_ms": round(n_ms, 2),
                "unique_sources_in_top_k": len({h.metadata["source"] for h in n_hits}),
            }
        )

        # 2) canonical dense
        t0 = time.perf_counter()
        c_hits = canon_store.query(q_vec, top_k=top_k)
        c_ms = (time.perf_counter() - t0) * 1000.0
        c_rank = next((i for i, h in enumerate(c_hits, 1) if _is_chunk_relevant(h, case)), None)
        runs["canonical_dense"].append(
            {
                "id": case["id"],
                "query_type": case["query_type"],
                "category": case["category"],
                "first_relevant_rank": c_rank,
                "top_chunk": c_hits[0].chunk_id if c_hits else None,
                "top_score": c_hits[0].dense_score if c_hits else 0.0,
                "latency_ms": round(c_ms, 2),
                "unique_sources_in_top_k": len({h.metadata["source"] for h in c_hits}),
            }
        )

        # 3) canonical hybrid (RRF)
        h_resp = hybrid.retrieve(q, top_k_final=top_k)
        h_rank = next((i for i, h in enumerate(h_resp.results, 1) if _is_chunk_relevant(h, case)), None)
        runs["canonical_hybrid"].append(
            {
                "id": case["id"],
                "query_type": case["query_type"],
                "category": case["category"],
                "first_relevant_rank": h_rank,
                "top_chunk": h_resp.results[0].chunk_id if h_resp.results else None,
                "top_dense_score": h_resp.top_dense_score,
                "top_bm25_score": h_resp.top_bm25_score,
                "top_rrf_score": h_resp.top_rrf_score,
                "latency_ms": h_resp.retrieval_latency_ms,
                "unique_sources_in_top_k": len({h.metadata["source"] for h in h_resp.results}),
            }
        )
        in_scope_score_log.append(
            {
                "id": case["id"],
                "query": q,
                "top_dense": h_resp.top_dense_score,
                "top_bm25": h_resp.top_bm25_score,
                "top_rrf": h_resp.top_rrf_score,
            }
        )

    for case in out_of_scope:
        h_resp = hybrid.retrieve(case["query"], top_k_final=top_k)
        oos_score_log.append(
            {
                "id": case["id"],
                "query": case["query"],
                "top_dense": h_resp.top_dense_score,
                "top_bm25": h_resp.top_bm25_score,
                "top_rrf": h_resp.top_rrf_score,
                "top_chunk": h_resp.results[0].chunk_id if h_resp.results else None,
            }
        )

    naive_store.close()
    canon_store.close()

    # Breakdown by query_type for canonical_hybrid vs naive_dense
    query_types = sorted({c["query_type"] for c in in_scope})
    by_type = {
        qt: {
            mode: _metrics_for_runs([r for r in rows if r["query_type"] == qt], ks=(1, 3, 5))
            for mode, rows in runs.items()
        }
        for qt in query_types
    }

    report = {
        "benchmark_size": {"in_scope": len(in_scope), "out_of_scope": len(out_of_scope)},
        "config": {
            "embedding_model": settings.embedding_model,
            "top_k_dense": settings.top_k_dense,
            "top_k_bm25": settings.top_k_bm25,
            "top_k_final": top_k,
            "rrf_k": settings.rrf_k,
            "rrf_dense_weight": settings.rrf_dense_weight,
            "rrf_bm25_weight": settings.rrf_bm25_weight,
        },
        "overall_metrics": {mode: _metrics_for_runs(rows, ks=(1, 3, 5)) for mode, rows in runs.items()},
        "by_query_type": by_type,
        "threshold_tuning": _tune_threshold(in_scope_score_log, oos_score_log),
        "in_scope_scores": in_scope_score_log,
        "out_of_scope_scores": oos_score_log,
        "failures": {
            mode: [r for r in rows if r["first_relevant_rank"] is None or r["first_relevant_rank"] > 3]
            for mode, rows in runs.items()
        },
        "per_query": runs,
    }

    out_path = settings.artifacts_dir / "retrieval_eval_phase2.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


if __name__ == "__main__":
    rep = run_retrieval_benchmark(top_k=5)
    print(json.dumps({
        "overall_metrics": rep["overall_metrics"],
        "recommended_dense_threshold": rep["threshold_tuning"]["recommended_dense_threshold"],
        "recommended_point": rep["threshold_tuning"]["recommended_point"],
        "in_scope_dense_min_max_avg": rep["threshold_tuning"]["in_scope_dense_min_max_avg"],
        "oos_dense_min_max_avg": rep["threshold_tuning"]["oos_dense_min_max_avg"],
        "in_scope_bm25_min_max_avg": rep["threshold_tuning"]["in_scope_bm25_min_max_avg"],
        "oos_bm25_min_max_avg": rep["threshold_tuning"]["oos_bm25_min_max_avg"],
    }, indent=2))

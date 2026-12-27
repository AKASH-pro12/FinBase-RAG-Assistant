"""Phase 2 tests: persistence, metadata round-trip, BM25, RRF fusion, and hybrid retrieval."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.config import get_settings
from src.retrieval.bm25_store import BM25Store, tokenize
from src.retrieval.embeddings import EmbeddingService
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.vector_store import ChromaVectorStore
from src.schemas import RetrievedChunk

ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"


def test_bm25_tokenizer_preserves_codes_and_currency() -> None:
    toks = tokenize("Check FB-POL-PL-2026-V4 error U69 limit ₹5,00,000 and 7.50% rate")
    assert "fb-pol-pl-2026-v4" in toks
    assert "u69" in toks
    assert "₹5,00,000" in toks
    assert "500000" in toks
    assert "7.50%" in toks


@pytest.mark.skipif(
    not (ARTIFACTS_DIR / "vector_store" / "chroma.sqlite3").exists(),
    reason="Local ChromaDB vector store is generated from private HF corpus, not committed to Git.",
)
def test_chromadb_and_bm25_persistence_reopen() -> None:
    settings = get_settings()

    # Open both collections, verify counts, close, then reopen fresh clients
    n1 = ChromaVectorStore(settings.vector_store_dir, settings.chroma_collection_naive)
    c1 = ChromaVectorStore(settings.vector_store_dir, settings.chroma_collection_canonical)
    n_count_1 = n1.count()
    c_count_1 = c1.count()
    n1.close()
    c1.close()

    n2 = ChromaVectorStore(settings.vector_store_dir, settings.chroma_collection_naive)
    c2 = ChromaVectorStore(settings.vector_store_dir, settings.chroma_collection_canonical)
    bm25 = BM25Store.load(settings.bm25_index_path)

    assert n_count_1 == 815 and n2.count() == 815
    assert c_count_1 == 103 and c2.count() == 103
    assert bm25.count() == 103

    n2.close()
    c2.close()


@pytest.mark.skipif(
    not (ARTIFACTS_DIR / "vector_store" / "chroma.sqlite3").exists(),
    reason="Local ChromaDB vector store is generated from private HF corpus, not committed to Git.",
)
def test_retrieved_result_preserves_complete_metadata() -> None:
    settings = get_settings()
    embedder = EmbeddingService(settings.embedding_model)
    c_store = ChromaVectorStore(settings.vector_store_dir, settings.chroma_collection_canonical)
    bm25 = BM25Store.load(settings.bm25_index_path)
    retriever = HybridRetriever(embedder, c_store, bm25, settings=settings)

    resp = retriever.retrieve("What is the foreclosure charge for personal loans?", top_k_final=5)
    assert len(resp.results) == 5
    required_keys = {
        "source",
        "document_code",
        "category",
        "section_id",
        "section_heading",
        "page_number",
        "content_type",
        "clause_ids",
    }
    for r in resp.results:
        assert required_keys.issubset(r.metadata.keys())
        assert isinstance(r.metadata["clause_ids"], list)
        assert isinstance(r.metadata["page_number"], int)
        assert r.rrf_score > 0
    c_store.close()


@pytest.mark.skipif(
    not (ARTIFACTS_DIR / "vector_store" / "chroma.sqlite3").exists(),
    reason="Local ChromaDB vector store is generated from private HF corpus, not committed to Git.",
)
def test_rrf_fusion_and_duplicate_filtering_without_source_capping() -> None:
    settings = get_settings()
    embedder = EmbeddingService(settings.embedding_model)
    c_store = ChromaVectorStore(settings.vector_store_dir, settings.chroma_collection_canonical)
    bm25 = BM25Store.load(settings.bm25_index_path)
    retriever = HybridRetriever(embedder, c_store, bm25, settings=settings)

    dense_hits = [
        RetrievedChunk("id_a", "Same text block alpha", {"source": "sample_5.pdf"}, dense_score=0.9, dense_rank=1),
        RetrievedChunk("id_dup", "Same text block alpha", {"source": "sample_5.pdf"}, dense_score=0.88, dense_rank=2),
        RetrievedChunk("id_b", "Different personal loan section beta", {"source": "sample_5.pdf"}, dense_score=0.85, dense_rank=3),
    ]
    bm25_hits = [
        RetrievedChunk("id_b", "Different personal loan section beta", {"source": "sample_5.pdf"}, bm25_score=9.5, bm25_rank=1),
        RetrievedChunk("id_c", "Third distinct personal loan table gamma", {"source": "sample_5.pdf"}, bm25_score=6.0, bm25_rank=2),
    ]
    fused = retriever._fuse_rrf(dense_hits, bm25_hits, rrf_k=60, dense_weight=1.0, bm25_weight=1.0)
    deduped = retriever._deduplicate_top_k(fused, top_k=5)

    ids = [r.chunk_id for r in deduped]
    assert "id_a" in ids and "id_dup" not in ids  # exact duplicate suppressed
    assert "id_b" in ids and "id_c" in ids  # multiple distinct chunks from SAME source allowed!
    assert deduped[0].chunk_id == "id_b"  # present in both lists -> highest RRF score!
    assert deduped[0].retrieval_source == "hybrid"
    c_store.close()


@pytest.mark.skipif(
    not (ARTIFACTS_DIR / "vector_store" / "chroma.sqlite3").exists(),
    reason="Local ChromaDB vector store is generated from private HF corpus, not committed to Git.",
)
def test_merged_clause_ids_retrievable_via_hybrid_search() -> None:
    settings = get_settings()
    embedder = EmbeddingService(settings.embedding_model)
    c_store = ChromaVectorStore(settings.vector_store_dir, settings.chroma_collection_canonical)
    bm25 = BM25Store.load(settings.bm25_index_path)
    retriever = HybridRetriever(embedder, c_store, bm25, settings=settings)

    for clause_id, expected_src in [
        ("FB-WLTH-015", "sample_1.pdf"),
        ("PAY-ERR-1804", "sample_2.pdf"),
        ("SAV-OPS-1203", "sample_4.pdf"),
        ("PL-REG-047", "sample_5.pdf"),
        ("SEC-POL-055", "sample_6.pdf"),
    ]:
        resp = retriever.retrieve(f"Details for {clause_id}", top_k_final=3)
        assert resp.results, f"No results for {clause_id}"
        assert resp.results[0].metadata["source"] == expected_src
        assert clause_id in resp.results[0].metadata["clause_ids"]
    c_store.close()


@pytest.mark.skipif(
    not (ARTIFACTS_DIR / "vector_store" / "chroma.sqlite3").exists(),
    reason="Local ChromaDB vector store is generated from private HF corpus, not committed to Git.",
)
def test_configurable_weights_and_relevance_threshold() -> None:
    settings = get_settings()
    embedder = EmbeddingService(settings.embedding_model)
    c_store = ChromaVectorStore(settings.vector_store_dir, settings.chroma_collection_canonical)
    bm25 = BM25Store.load(settings.bm25_index_path)
    retriever = HybridRetriever(embedder, c_store, bm25, settings=settings)

    # Very high threshold should block query
    blocked = retriever.retrieve(
        "What is the FD interest rate?",
        min_dense_similarity=0.99,
        min_bm25_score=999.0,
    )
    assert blocked.is_relevant is False
    assert "below_threshold" in blocked.gate_reason

    # Very low threshold should pass
    passed = retriever.retrieve(
        "What is the FD interest rate?",
        top_k_final=3,
        min_dense_similarity=0.1,
        min_bm25_score=0.1,
    )
    assert passed.is_relevant is True
    assert len(passed.results) == 3
    c_store.close()


def test_phase2_benchmark_report_generated() -> None:
    report = json.loads((ARTIFACTS_DIR / "retrieval_eval_phase2.json").read_text(encoding="utf-8"))
    assert report["benchmark_size"]["in_scope"] == 28
    assert report["benchmark_size"]["out_of_scope"] == 6
    for mode in ("naive_dense", "canonical_dense", "canonical_hybrid"):
        m = report["overall_metrics"][mode]
        for k in ("hit@1", "hit@3", "hit@5", "recall@5", "mrr"):
            assert 0.0 <= m[k] <= 1.0

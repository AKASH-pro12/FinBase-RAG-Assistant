"""Deterministic indexer building persistent ChromaDB collections + BM25 JSON index."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from src.config import get_settings
from src.retrieval.bm25_store import BM25Store
from src.retrieval.embeddings import EmbeddingService
from src.retrieval.vector_store import ChromaVectorStore
from src.schemas import ChunkRecord


def load_chunks_jsonl(path: Path) -> list[ChunkRecord]:
    """Load persisted ChunkRecord items from a JSONL file created in Phase 1."""
    records: list[ChunkRecord] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            records.append(
                ChunkRecord(
                    chunk_id=obj["chunk_id"],
                    text=obj["text"],
                    raw_text=obj["raw_text"],
                    metadata=obj["metadata"],
                )
            )
    return records


def _dir_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return round(total / (1024 * 1024), 2)


def build_canonical_indexes(
    canonical_chunks_path: Path | None = None,
    reset: bool = True,
) -> dict[str, Any]:
    """Build only the production canonical ChromaDB collection + BM25 JSON index.

    Used on fresh Streamlit Cloud deployments so `naive_chunks.jsonl` is not required at runtime.
    """
    settings = get_settings()
    canon_path = canonical_chunks_path or (settings.artifacts_dir / "canonical_chunks.jsonl")
    canon_chunks = load_chunks_jsonl(canon_path)

    embedder = EmbeddingService(settings.embedding_model)
    canon_vecs, canon_embed_s = embedder.embed_documents([c.text for c in canon_chunks])
    canon_store = ChromaVectorStore(settings.vector_store_dir, settings.chroma_collection_canonical)
    if reset:
        canon_store.reset_collection()
    canon_store.add_chunks(canon_chunks, canon_vecs)
    canon_count = canon_store.count()
    canon_store.close()

    bm25_store = BM25Store.from_chunks(canon_chunks)
    bm25_store.save(settings.bm25_index_path)

    return {
        "embedding_model": settings.embedding_model,
        "canonical_collection": settings.chroma_collection_canonical,
        "canonical_chunk_count": canon_count,
        "canonical_embed_seconds": round(canon_embed_s, 2),
        "bm25_count": bm25_store.count(),
    }


def build_all_indexes(reset: bool = True) -> dict[str, Any]:
    """Build separate naive & canonical ChromaDB collections plus canonical BM25 JSON index."""
    settings = get_settings()
    t_total = time.perf_counter()

    naive_path = settings.artifacts_dir / "naive_chunks.jsonl"
    canon_path = settings.artifacts_dir / "canonical_chunks.jsonl"
    naive_chunks = load_chunks_jsonl(naive_path)
    canon_chunks = load_chunks_jsonl(canon_path)

    # Load embedding model once
    t_model = time.perf_counter()
    embedder = EmbeddingService(settings.embedding_model)
    model_load_s = time.perf_counter() - t_model

    # 1) Embed & index naive baseline collection
    naive_vecs, naive_embed_s = embedder.embed_documents([c.text for c in naive_chunks])
    t_n_db = time.perf_counter()
    naive_store = ChromaVectorStore(settings.vector_store_dir, settings.chroma_collection_naive)
    if reset:
        naive_store.reset_collection()
    naive_store.add_chunks(naive_chunks, naive_vecs)
    naive_db_s = time.perf_counter() - t_n_db
    naive_count = naive_store.count()
    naive_store.close()

    # 2) Embed & index canonical collection
    canon_vecs, canon_embed_s = embedder.embed_documents([c.text for c in canon_chunks])
    t_c_db = time.perf_counter()
    canon_store = ChromaVectorStore(settings.vector_store_dir, settings.chroma_collection_canonical)
    if reset:
        canon_store.reset_collection()
    canon_store.add_chunks(canon_chunks, canon_vecs)
    canon_db_s = time.perf_counter() - t_c_db
    canon_count = canon_store.count()
    canon_store.close()

    # 3) Build & persist safe JSON BM25 index over canonical chunks
    t_bm25 = time.perf_counter()
    bm25_store = BM25Store.from_chunks(canon_chunks)
    bm25_store.save(settings.bm25_index_path)
    bm25_s = time.perf_counter() - t_bm25

    total_s = time.perf_counter() - t_total
    stats = {
        "embedding_model": settings.embedding_model,
        "embedding_dimension": embedder.dimension,
        "model_load_seconds": round(model_load_s, 2),
        "naive_collection": settings.chroma_collection_naive,
        "naive_chunk_count": naive_count,
        "naive_embed_seconds": round(naive_embed_s, 2),
        "naive_chunks_per_sec": round(len(naive_chunks) / max(naive_embed_s, 1e-6), 2),
        "naive_chroma_write_seconds": round(naive_db_s, 2),
        "canonical_collection": settings.chroma_collection_canonical,
        "canonical_chunk_count": canon_count,
        "canonical_embed_seconds": round(canon_embed_s, 2),
        "canonical_chunks_per_sec": round(len(canon_chunks) / max(canon_embed_s, 1e-6), 2),
        "canonical_chroma_write_seconds": round(canon_db_s, 2),
        "bm25_index_path": str(settings.bm25_index_path.relative_to(settings.artifacts_dir.parent)),
        "bm25_doc_count": bm25_store.count(),
        "bm25_build_seconds": round(bm25_s, 3),
        "bm25_file_size_kb": round(settings.bm25_index_path.stat().st_size / 1024, 1),
        "vector_store_size_mb": _dir_size_mb(settings.vector_store_dir),
        "total_indexing_seconds": round(total_s, 2),
    }

    report_path = settings.artifacts_dir / "indexing_stats.json"
    report_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


if __name__ == "__main__":
    print(json.dumps(build_all_indexes(reset=True), indent=2))

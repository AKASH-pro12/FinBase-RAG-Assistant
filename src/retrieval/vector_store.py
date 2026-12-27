"""Persistent ChromaDB vector store supporting separate naive and canonical collections."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings

from src.schemas import ChunkRecord, RetrievedChunk

_LIST_META_KEYS = (
    "clause_ids",
    "faq_ids",
    "anomaly_flags",
    "merged_section_ids",
    "merged_section_headings",
)


def _serialize_metadata(meta: dict[str, Any]) -> dict[str, str | int | float | bool]:
    """Convert chunk metadata to ChromaDB-compatible scalar types without losing list fields."""
    out: dict[str, str | int | float | bool] = {}
    for k, v in meta.items():
        if v is None:
            continue
        if isinstance(v, (list, dict)):
            out[k] = json.dumps(v, ensure_ascii=False)
        elif isinstance(v, (str, int, float, bool)):
            out[k] = v
        else:
            out[k] = str(v)
    return out


def _deserialize_metadata(meta: dict[str, Any]) -> dict[str, Any]:
    """Restore serialized JSON list fields back into Python lists."""
    out = dict(meta)
    for k in _LIST_META_KEYS:
        val = out.get(k)
        if isinstance(val, str):
            try:
                out[k] = json.loads(val)
            except json.JSONDecodeError:
                out[k] = [val] if val else []
    return out


class ChromaVectorStore:
    """Thin wrapper over a persistent local ChromaDB collection using cosine distance."""

    def __init__(self, persist_dir: Path, collection_name: str) -> None:
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self._client = chromadb.PersistentClient(
            path=str(self.persist_dir),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def reset_collection(self) -> None:
        """Delete and recreate this collection cleanly for deterministic re-indexing."""
        try:
            self._client.delete_collection(name=self.collection_name)
        except Exception:
            pass
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def count(self) -> int:
        return int(self._collection.count())

    def add_chunks(
        self,
        chunks: list[ChunkRecord],
        embeddings: list[list[float]],
        batch_size: int = 100,
    ) -> None:
        """Upsert chunks and precomputed normalized embeddings into ChromaDB."""
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings length mismatch")
        for start in range(0, len(chunks), batch_size):
            batch_c = chunks[start : start + batch_size]
            batch_e = embeddings[start : start + batch_size]
            self._collection.upsert(
                ids=[c.chunk_id for c in batch_c],
                documents=[c.text for c in batch_c],
                embeddings=batch_e,
                metadatas=[_serialize_metadata(c.metadata) for c in batch_c],
            )

    def query(
        self,
        query_embedding: list[float],
        top_k: int = 8,
        where: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        """Run cosine similarity search and return normalized similarity scores (1 - distance)."""
        if self.count() == 0:
            return []
        n_results = min(top_k, self.count())
        kwargs: dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": n_results,
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where
        res = self._collection.query(**kwargs)

        ids = res["ids"][0]
        docs = res["documents"][0]
        metas = res["metadatas"][0]
        dists = res["distances"][0]

        results: list[RetrievedChunk] = []
        for rank, (cid, doc_txt, meta, dist) in enumerate(zip(ids, docs, metas, dists), 1):
            # Chroma cosine distance is in [0, 2]; similarity = 1 - distance
            sim = float(1.0 - dist)
            results.append(
                RetrievedChunk(
                    chunk_id=cid,
                    text=doc_txt,
                    metadata=_deserialize_metadata(meta),
                    dense_score=round(sim, 6),
                    dense_rank=rank,
                    retrieval_source="dense",
                )
            )
        return results

    def close(self) -> None:
        """Drop references so SQLite handles can release cleanly (useful in persistence tests)."""
        self._collection = None  # type: ignore[assignment]
        self._client = None  # type: ignore[assignment]

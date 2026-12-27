"""Central configuration and document catalog for the FinBase RAG pipeline."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class DocumentMeta:
    """Static catalog metadata derived from inspecting the six supplied PDFs."""

    filename: str
    category: str
    short_label: str


DOCUMENT_CATALOG: dict[str, DocumentMeta] = {
    "sample_1.pdf": DocumentMeta(
        filename="sample_1.pdf",
        category="fixed_deposits_wealth",
        short_label="Fixed Deposits & Wealth Products",
    ),
    "sample_2.pdf": DocumentMeta(
        filename="sample_2.pdf",
        category="payments_upi",
        short_label="Payments, UPI & Refund Settlement",
    ),
    "sample_3.pdf": DocumentMeta(
        filename="sample_3.pdf",
        category="credit_cards",
        short_label="Credit Cards",
    ),
    "sample_4.pdf": DocumentMeta(
        filename="sample_4.pdf",
        category="savings_banking",
        short_label="Digital Savings Accounts & Banking",
    ),
    "sample_5.pdf": DocumentMeta(
        filename="sample_5.pdf",
        category="personal_loans",
        short_label="Personal Loans",
    ),
    "sample_6.pdf": DocumentMeta(
        filename="sample_6.pdf",
        category="kyc_security",
        short_label="KYC, Compliance & Security",
    ),
}


@dataclass(frozen=True)
class Settings:
    """Runtime settings loaded from environment variables with safe defaults."""

    raw_pdf_dir: Path = PROJECT_ROOT / os.getenv("RAW_PDF_DIR", "data/raw_pdfs")
    artifacts_dir: Path = PROJECT_ROOT / "artifacts"
    vector_store_dir: Path = PROJECT_ROOT / os.getenv("VECTOR_STORE_DIR", "artifacts/vector_store")
    bm25_index_path: Path = PROJECT_ROOT / os.getenv("BM25_INDEX_PATH", "artifacts/bm25_index.json")
    chroma_collection_naive: str = os.getenv("CHROMA_COLLECTION_NAIVE", "finbase_naive")
    chroma_collection_canonical: str = os.getenv("CHROMA_COLLECTION_CANONICAL", "finbase_canonical")

    embedding_model: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    )
    # BGE retrieval models recommend prepending this instruction to queries (not passages)
    bge_query_instruction: str = os.getenv(
        "BGE_QUERY_INSTRUCTION",
        "Represent this sentence for searching relevant passages: ",
    )

    groq_api_key: str = field(
        default_factory=lambda: os.getenv("GROQ_API_KEY", "").strip()
    )
    # Leave default empty only when user explicitly wants to resolve via API, or fall back cleanly
    groq_model: str = field(
        default_factory=lambda: (os.getenv("GROQ_MODEL") or "openai/gpt-oss-120b").strip()
    )
    groq_temperature: float = field(
        default_factory=lambda: float(os.getenv("GROQ_TEMPERATURE") or "0.0")
    )
    groq_max_tokens: int = field(
        default_factory=lambda: int(os.getenv("GROQ_MAX_TOKENS") or "1536")
    )

    # Configurable hybrid retrieval & RRF parameters
    top_k_dense: int = int(os.getenv("TOP_K_DENSE", "10"))
    top_k_bm25: int = int(os.getenv("TOP_K_BM25", "10"))
    top_k_final: int = int(os.getenv("TOP_K_FINAL", "5"))
    rrf_k: int = int(os.getenv("RRF_K", "60"))
    rrf_dense_weight: float = float(os.getenv("RRF_DENSE_WEIGHT", "1.0"))
    rrf_bm25_weight: float = float(os.getenv("RRF_BM25_WEIGHT", "1.0"))

    # Conservative pre-LLM relevance gate tuned from artifacts/retrieval_eval_phase2.json:
    # BGE in-scope dense range is [0.6507, 0.9102] vs FinTech OOS range [0.6399, 0.7547].
    # Because those bands overlap on hard numerical queries, keep this gate conservative
    # to block clearly off-topic queries while relying on the grounded LLM in Phase 3
    # for fine-grained abstention.
    min_dense_similarity: float = float(os.getenv("MIN_DENSE_SIMILARITY", "0.62"))
    min_bm25_score: float = float(os.getenv("MIN_BM25_SCORE", "8.0"))

    # Chunking parameters
    naive_chunk_size: int = 800
    naive_chunk_overlap: int = 150
    canonical_max_chars: int = 1400
    canonical_overlap: int = 150


def get_settings() -> Settings:
    """Return a fresh Settings instance."""
    return Settings()

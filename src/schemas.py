"""Typed schemas shared across ingestion, retrieval, generation, and evaluation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class AnomalyFlag:
    """Represents a detected data-quality or extraction anomaly without silently altering values."""

    code: str
    source: str
    page: int
    value: str
    description: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ExtractedTable:
    """A logical table extracted via pdfplumber (may span consecutive pages)."""

    source: str
    page_start: int
    page_end: int
    top_bbox: float
    bottom_bbox: float
    page_height: float
    headers: list[str]
    rows: list[list[str]]
    markdown: str
    raw_rows: list[list[str]]
    continued_from_prev_page: bool = False
    stitched_page_breaks: int = 0
    owning_section: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ExtractedPage:
    """Extraction output for a single PDF page, preserving untouched raw text."""

    source: str
    page_number: int
    raw_text: str  # Verbatim pymupdf page.get_text("text")
    structured_text: str  # Font-aware text with ZapfDingbats square glyph marked as ■ and tables interleaved
    page_height: float
    zapfdingbats_glyph_count: int = 0
    tables: list[ExtractedTable] = field(default_factory=list)
    table_count_raw: int = 0
    error: str | None = None


@dataclass
class ExtractedDocument:
    """Full extracted representation of one FinBase PDF."""

    source: str
    category: str
    short_label: str
    document_title: str
    document_code: str
    effective_date: str
    page_count: int
    toc_sections: list[str]
    pages: list[ExtractedPage]
    logical_tables: list[ExtractedTable]
    extraction_errors: list[str] = field(default_factory=list)


@dataclass
class ChunkRecord:
    """A single chunk ready for indexing (both naive and canonical modes use this schema)."""

    chunk_id: str
    text: str
    raw_text: str
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "text": self.text,
            "raw_text": self.raw_text,
            "metadata": self.metadata,
        }


@dataclass
class RetrievedChunk:
    """Single retrieved candidate with full source metadata and transparent scoring."""

    chunk_id: str
    text: str
    metadata: dict[str, Any]
    dense_score: float | None = None
    bm25_score: float | None = None
    rrf_score: float = 0.0
    dense_rank: int | None = None
    bm25_rank: int | None = None
    retrieval_source: str = "hybrid"  # "dense", "bm25", or "hybrid"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CitationRef:
    """Parsed inline citation from the generated answer with post-generation validity."""

    source: str
    section: str
    page_start: int
    page_end: int
    raw_tag: str
    valid: bool
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class VerificationReport:
    """Post-generation grounding checks for citations, numbers, conflicts, and anomalies."""

    citations: list[CitationRef] = field(default_factory=list)
    valid_citation_count: int = 0
    invalid_citation_count: int = 0
    verified_numbers: list[str] = field(default_factory=list)
    unverified_numbers: list[str] = field(default_factory=list)
    malformed_value_alerts: list[str] = field(default_factory=list)
    conflict_alerts: list[str] = field(default_factory=list)
    passed: bool = True
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RagResponse:
    """Complete structured output from the Phase 3 grounded RAG pipeline."""

    query: str
    rewritten_query: str
    answer: str
    status: str  # "answered" | "excluded" | "abstained" | "error"
    citations: list[CitationRef] = field(default_factory=list)
    retrieved_chunks: list[RetrievedChunk] = field(default_factory=list)
    verification: VerificationReport | None = None
    gate_reason: str = ""
    model_name: str = ""
    rewrite_latency_ms: float = 0.0
    embed_latency_ms: float = 0.0
    retrieval_latency_ms: float = 0.0
    llm_latency_ms: float = 0.0
    total_latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

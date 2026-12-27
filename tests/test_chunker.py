"""Integration & unit tests for Phase 1 chunk artifacts, table stitching, dedup, and audit JSON."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.ingestion.chunker import _normalize_faq_for_dedup

ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"
pytestmark = pytest.mark.skipif(
    not ((ARTIFACTS_DIR / "canonical_chunks.jsonl").exists() and (ARTIFACTS_DIR / "naive_chunks.jsonl").exists()),
    reason="Requires private corpus chunk JSONLs (hosted in private HF dataset, not public Git).",
)


def _load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def test_audit_report_counts_and_integrity() -> None:
    audit = json.loads((ARTIFACTS_DIR / "ingestion_audit.json").read_text(encoding="utf-8"))
    s = audit["summary"]
    assert s["total_pdfs"] == 6
    assert s["total_pages"] == 152
    assert s["extraction_failure_count"] == 0
    assert s["total_zapfdingbats_rupee_glyphs"] == 686
    assert s["total_normalized_rupees"] == 686
    assert s["total_remaining_square_glyphs"] == 0
    assert s["faq_total_parsed"] == 600
    assert s["faq_unique_canonical"] == 60
    assert s["cross_page_stitched_table_count"] == 9
    assert s["canonical_chunk_count"] < s["naive_chunk_count"]
    assert s["cross_section_conflict_count"] == 3


def test_both_chunk_artifacts_have_required_metadata_and_raw_text() -> None:
    required_keys = {
        "source",
        "document_code",
        "category",
        "page_number",
        "section_heading",
        "content_type",
        "clause_ids",
        "indexing_mode",
    }
    for fname, mode in [("naive_chunks.jsonl", "naive"), ("canonical_chunks.jsonl", "canonical")]:
        rows = _load_jsonl(ARTIFACTS_DIR / fname)
        assert len(rows) > 0
        for row in rows:
            assert row["text"].strip()
            assert row["raw_text"].strip()
            meta = row["metadata"]
            assert required_keys.issubset(meta.keys())
            assert meta["indexing_mode"] == mode
            assert meta["source"].startswith("sample_") and meta["source"].endswith(".pdf")
            assert isinstance(meta["page_number"], int) and meta["page_number"] >= 1
            assert isinstance(meta["clause_ids"], list)


def test_canonical_chunks_zero_residual_glyph_corruption() -> None:
    chunks = _load_jsonl(ARTIFACTS_DIR / "canonical_chunks.jsonl")
    assert not any("\u25a0" in c["text"] for c in chunks)


def test_operational_standards_deduplicated_with_all_clause_ids_preserved() -> None:
    chunks = _load_jsonl(ARTIFACTS_DIR / "canonical_chunks.jsonl")
    op_chunks = [c for c in chunks if c["metadata"]["content_type"] == "operational_standard"]
    assert len(op_chunks) == 6
    counts = {c["metadata"]["source"]: c["metadata"]["duplicate_count"] for c in op_chunks}
    assert counts == {
        "sample_1.pdf": 15,
        "sample_2.pdf": 17,
        "sample_3.pdf": 17,
        "sample_4.pdf": 17,
        "sample_5.pdf": 14,
        "sample_6.pdf": 14,
    }
    # Check 2FA > ₹2,000 rule preserved in sample_6 canonical operational standard
    s6_op = next(c for c in op_chunks if c["metadata"]["source"] == "sample_6.pdf")
    assert "₹2,000" in s6_op["text"]
    assert "FB-SEC-STD-007" in s6_op["metadata"]["clause_ids"]
    assert "FB-SEC-STD-020" in s6_op["metadata"]["clause_ids"]


def test_faq_deduplication_preserves_all_faq_ids_and_clause_ids() -> None:
    chunks = _load_jsonl(ARTIFACTS_DIR / "canonical_chunks.jsonl")
    faqs = [c for c in chunks if c["metadata"]["content_type"] == "faq_canonical"]
    assert len(faqs) == 60
    assert all(c["metadata"]["duplicate_count"] == 10 for c in faqs)
    assert all(len(c["metadata"]["faq_ids"]) == 10 for c in faqs)
    # Different core answers with identical question must NOT hash identically
    h1, _ = _normalize_faq_for_dedup("Q001: What is the fee? (Case 1)", "The fee is 3% of principal.")
    h2, _ = _normalize_faq_for_dedup("Q002: What is the fee? (Case 2)", "The fee is 1.5% of principal.")
    assert h1 != h2


def test_stitched_sample_4_section_21_table_contains_all_11_rows() -> None:
    chunks = _load_jsonl(ARTIFACTS_DIR / "canonical_chunks.jsonl")
    s4 = next(c for c in chunks if c["chunk_id"] == "canon::sample_4.pdf::section_21::p00")
    assert s4["metadata"]["page_number"] == 8
    assert s4["metadata"]["page_end"] == 9
    assert s4["metadata"]["has_table"] is True
    data_rows = [ln for ln in s4["text"].splitlines() if ln.strip().startswith("|")]
    # header + separator + 11 data rows = 13 markdown table lines
    assert len(data_rows) == 13
    assert "UPI & IMPS Outward Transfers" in s4["text"]
    assert "Account Closure Fee (15 days to 12 months)" in s4["text"]


def test_sample_5_section_21_preserves_and_flags_malformed_amount() -> None:
    chunks = _load_jsonl(ARTIFACTS_DIR / "canonical_chunks.jsonl")
    s5 = next(c for c in chunks if c["chunk_id"] == "canon::sample_5.pdf::section_21::p00")
    assert "₹1,00,0" in s5["text"]
    assert "malformed_currency_format:₹1,00,0" in s5["metadata"]["anomaly_flags"]


def test_sample_1_exclusions_and_fd_rate_table_intact() -> None:
    chunks = _load_jsonl(ARTIFACTS_DIR / "canonical_chunks.jsonl")
    s1_fd = next(c for c in chunks if c["chunk_id"] == "canon::sample_1.pdf::section_1::p00")
    assert "7.50% p.a." in s1_fd["text"]
    assert "8.00% p.a." in s1_fd["text"]
    assert "₹50,00,000" in s1_fd["text"]

    s1_ex = next(c for c in chunks if c["chunk_id"] == "canon::sample_1.pdf::section_22::p00")
    assert s1_ex["metadata"]["content_type"] == "exclusion_policy"
    assert "Cryptocurrency" in s1_ex["text"]
    assert "Agricultural Property Loans" in s1_ex["text"]

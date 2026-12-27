"""Regression tests for fresh no-raw-PDF deployments using `clause_evidence_index.json`.

All private-corpus tests automatically skip only in a clean public CI checkout where
the private corpus is not cached; locally (with private corpus present) every test runs.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.retrieval.evidence_expander import expand_missing_clause_evidence
from src.schemas import RetrievedChunk

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = ROOT / "artifacts"
CLAUSE_INDEX_PATH = ARTIFACTS_DIR / "clause_evidence_index.json"
CANON_PATH = ARTIFACTS_DIR / "canonical_chunks.jsonl"

requires_private_corpus = pytest.mark.skipif(
    not (CLAUSE_INDEX_PATH.exists() and CANON_PATH.exists()),
    reason="Private corpus files are hosted in private HF dataset, not public Git.",
)


def _load_canonical() -> dict[str, dict]:
    rows = [json.loads(l) for l in CANON_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    return {r["chunk_id"]: r for r in rows}


def _missing_pdf_settings() -> SimpleNamespace:
    return SimpleNamespace(
        raw_pdf_dir=ROOT / "__nonexistent_raw_pdfs_dir__",
        artifacts_dir=ARTIFACTS_DIR,
    )


@requires_private_corpus
def test_clause_evidence_index_covers_all_1430_merged_ids_cleanly() -> None:
    payload = json.loads(CLAUSE_INDEX_PATH.read_text(encoding="utf-8"))
    stats = payload["stats"]
    assert stats["target_merged_clause_ids"] == 1430
    assert stats["indexed_clause_ids"] == 1430
    assert stats["unresolved_clause_ids"] == 0
    assert stats["residual_i_rupee_corruptions"] == 0
    assert stats["entries_with_anomaly_flags"] > 0


@requires_private_corpus
@pytest.mark.parametrize(
    "code,chunk_id,expected_src,expected_sec,expected_page,expected_fragments,expect_table,expect_flag",
    [
        ("FB-WLTH-015", "canon::sample_1.pdf::section_6::p00", "sample_1.pdf", "Section 15", 6, ["risk profiling", "SEBI", "₹50,000"], False, None),
        ("PAY-ERR-1804", "canon::sample_2.pdf::section_4::p00", "sample_2.pdf", "Section 18", 7, ["U88", "Mandate Insufficient Balance", "bounce fee"], True, None),
        ("PL-REG-047", "canon::sample_5.pdf::faq_007", "sample_5.pdf", "Section 23", 17, ["Q047", "720", "PL-04", "PL-VAL-0047"], False, None),
        ("SAV-OPS-1203", "canon::sample_4.pdf::section_4::p00", "sample_4.pdf", "Section 12", 5, ["Contactless Tap", "₹5,00,0", "₹25,000", "Free"], True, "malformed_currency_format:₹5,00,0"),
        ("SEC-POL-055", "canon::sample_6.pdf::faq_005", "sample_6.pdf", "Section 23", 17, ["1800-FIN-BASE", "1800-346-2273", "fraud-alert@finbase.com"], False, None),
    ],
)
def test_fresh_deployment_without_raw_pdfs_expands_all_five_target_clauses(
    code: str,
    chunk_id: str,
    expected_src: str,
    expected_sec: str,
    expected_page: int,
    expected_fragments: list[str],
    expect_table: bool,
    expect_flag: str | None,
) -> None:
    canon = _load_canonical()
    c = canon[chunk_id]
    rc = RetrievedChunk(c["chunk_id"], c["text"], dict(c["metadata"]))

    out = expand_missing_clause_evidence(
        f"Look up policy clause {code}",
        [rc],
        settings=_missing_pdf_settings(),
        evidence_index_path=CLAUSE_INDEX_PATH,
    )
    expanded = [x for x in out if x.retrieval_source == "evidence_expansion"]
    assert len(expanded) == 1
    ev = expanded[0]
    assert ev.metadata["source"] == expected_src
    assert ev.metadata["section_id"] == expected_sec
    assert ev.metadata["page_number"] == expected_page
    assert ev.metadata["has_table"] is expect_table
    if expect_table:
        assert "| --- |" in ev.text
    if expect_flag:
        assert expect_flag in ev.metadata["anomaly_flags"]
    for frag in expected_fragments:
        assert frag in ev.text, f"Missing '{frag}' for {code}"
    assert "I50,000" not in ev.text and "I5,00,0" not in ev.text


def test_missing_evidence_index_and_missing_pdfs_never_falls_back_to_naive_or_invents_facts(tmp_path: Path) -> None:
    rc = RetrievedChunk(
        chunk_id="canon::sample_2.pdf::section_4::p00",
        text="| PAY-ERR-404 | U88 | Mandate Insufficient Balance |",
        metadata={
            "source": "sample_2.pdf",
            "section_id": "Section 4",
            "page_number": 2,
            "page_end": 8,
            "clause_ids": ["PAY-ERR-404", "PAY-ERR-1804"],
        },
    )
    fake_settings = SimpleNamespace(
        raw_pdf_dir=tmp_path / "no_pdfs",
        artifacts_dir=tmp_path / "no_artifacts",
    )
    out = expand_missing_clause_evidence(
        "Look up PAY-ERR-1804",
        [rc],
        settings=fake_settings,
        evidence_index_path=tmp_path / "missing_index.json",
    )
    # Must NOT fabricate policy text or load naive_chunks.jsonl
    assert len(out) == 1
    assert out[0].chunk_id == rc.chunk_id
    assert out[0].retrieval_source != "evidence_expansion"

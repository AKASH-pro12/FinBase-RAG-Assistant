"""Phase 4.1 regression tests: clause evidence expansion, [Citation: ...] parsing,
deterministic malformed-value warnings, and conflict-context separation."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.generation.prompts import ANSWER_SYSTEM_PROMPT, build_answer_user_prompt
from src.generation.rag_pipeline import ensure_malformed_value_warning
from src.generation.verifier import detect_chunk_alerts, validate_citations, verify_response
from src.retrieval.evidence_expander import expand_missing_clause_evidence, extract_query_codes
from src.schemas import RetrievedChunk

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.skipif(
    not (ROOT / "artifacts" / "clause_evidence_index.json").exists()
    and not (ROOT / "data" / "raw_pdfs" / "sample_1.pdf").exists(),
    reason="Requires private clause_evidence_index.json or local raw PDFs.",
)
def test_evidence_expander_recovers_actual_pdf_clauses_for_ev05_ev10_ev28() -> None:
    # EV-05: FB-WLTH-015 -> sample_1.pdf Section 15 p. 6 with clean ₹50,000
    s1_canon = RetrievedChunk(
        chunk_id="canon::sample_1.pdf::section_6::p00",
        text="Section 6: Standard FB-WLTH-006 covers risk profiling.",
        metadata={
            "source": "sample_1.pdf",
            "section_id": "Section 6",
            "page_number": 2,
            "page_end": 8,
            "clause_ids": ["FB-WLTH-006", "FB-WLTH-015"],
        },
    )
    exp1 = expand_missing_clause_evidence("What does FB-WLTH-015 cover?", [s1_canon])
    assert exp1[0].chunk_id == "expand::sample_1.pdf::fb-wlth-015::p6"
    assert exp1[0].metadata["section_id"] == "Section 15"
    assert exp1[0].metadata["page_number"] == 6
    assert "FB-WLTH-015" in exp1[0].text
    assert "₹50,000" in exp1[0].text
    assert "I50,000" not in exp1[0].text

    # EV-10: PAY-ERR-1804 -> sample_2.pdf Section 18 p. 7 exact Markdown table row
    s2_canon = RetrievedChunk(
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
    exp2 = expand_missing_clause_evidence("Look up error code PAY-ERR-1804.", [s2_canon])
    assert exp2[0].chunk_id == "expand::sample_2.pdf::pay-err-1804::p7"
    assert exp2[0].metadata["section_id"] == "Section 18"
    assert exp2[0].metadata["page_number"] == 7
    assert "PAY-ERR-1804" in exp2[0].text
    assert "U88" in exp2[0].text
    assert "Mandate Insufficient Balance" in exp2[0].text

    # EV-28: PL-REG-047 -> sample_5.pdf Section 23 p. 17 exact Q047 FAQ block
    s5_canon = RetrievedChunk(
        chunk_id="canon::sample_5.pdf::faq_007",
        text="Q007: Generic FAQ placeholder text.",
        metadata={
            "source": "sample_5.pdf",
            "section_id": "Section 23",
            "page_number": 10,
            "page_end": 25,
            "clause_ids": ["PL-REG-007", "PL-REG-047"],
        },
    )
    exp5 = expand_missing_clause_evidence("Find clause PL-REG-047 under FB-POL-PL-2026-V4.", [s5_canon])
    assert exp5[0].chunk_id == "expand::sample_5.pdf::pl-reg-047::p17"
    assert exp5[0].metadata["section_id"] == "Section 23"
    assert exp5[0].metadata["page_number"] == 17
    assert "Q047" in exp5[0].text
    assert "720" in exp5[0].text
    assert "PL-REG-047" in exp5[0].text
    # Document code FB-POL-PL-2026-V4 must NOT trigger spurious expansion
    assert not any("fb-pol-pl-2026-v4" in c.chunk_id for c in exp5)


def test_evidence_expander_skips_codes_already_in_body_text() -> None:
    chunk = RetrievedChunk(
        chunk_id="canon::sample_2.pdf::section_4::p00",
        text="| PAY-ERR-403 | U69 | NPCI Timeout |",
        metadata={"source": "sample_2.pdf", "section_id": "Section 4", "page_number": 2, "page_end": 8, "clause_ids": ["PAY-ERR-403"]},
    )
    res = expand_missing_clause_evidence("What is PAY-ERR-403?", [chunk])
    assert len(res) == 1
    assert res[0].chunk_id == chunk.chunk_id
    assert extract_query_codes("Check SAV-OPS-1203 and SEC-POL-055") == ["SAV-OPS-1203", "SEC-POL-055"]


def test_citation_parser_supports_citation_prefix_and_rejects_unsupported() -> None:
    chunks = [
        RetrievedChunk(
            chunk_id="canon::sample_4.pdf::section_4::p00",
            text="SAV-OPS-403 Contactless Tap ₹5,00,0",
            metadata={"source": "sample_4.pdf", "section_id": "Section 4", "page_number": 2, "page_end": 8},
        ),
        RetrievedChunk(
            chunk_id="canon::sample_6.pdf::section_6::p00",
            text="Toll-free 1800-346-2273 fraud-alert@finbase.com",
            metadata={"source": "sample_6.pdf", "section_id": "Section 6", "page_number": 2, "page_end": 2},
        ),
    ]
    ans = (
        "Tap limit ₹5,00,0 [Citation: sample_4.pdf | Section 4 | p. 2-8]. "
        "Helpline 1800-346-2273 [Source: sample_6.pdf | Section 6 | p. 2]. "
        "Fake source [Citation: sample_9.pdf | Section 1 | p. 1]. "
        "Fake page [Citation: sample_6.pdf | Section 6 | p. 99]. "
        "Fake section [Citation: sample_6.pdf | Section 12 | p. 2]."
    )
    cits = validate_citations(ans, chunks)
    by_src_sec_p = {(c.source, c.section, c.page_start): c for c in cits}
    assert by_src_sec_p[("sample_4.pdf", "Section 4", 2)].valid is True
    assert by_src_sec_p[("sample_6.pdf", "Section 6", 2)].valid is True
    assert by_src_sec_p[("sample_9.pdf", "Section 1", 1)].reason == "source_not_retrieved"
    assert by_src_sec_p[("sample_6.pdf", "Section 6", 99)].reason == "page_not_in_retrieved_span"
    assert by_src_sec_p[("sample_6.pdf", "Section 12", 2)].reason == "section_mismatch"


def test_deterministic_malformed_warning_fires_only_when_relevant() -> None:
    s5_s21 = RetrievedChunk(
        chunk_id="canon::sample_5.pdf::section_21::p00",
        text="| Loan Cancellation / Reversal Fee | ₹1,00,0 + Interest | 18% GST Extra | Within 3-day cooling period |",
        metadata={
            "source": "sample_5.pdf",
            "section_id": "Section 21",
            "page_number": 9,
            "page_end": 9,
            "anomaly_flags": ["malformed_currency_format:₹1,00,0"],
        },
    )
    # Relevant answer lacking warning -> deterministic warning appended verbatim
    raw_ans = "The loan cancellation fee is ₹1,00,0 plus 18% GST [sample_5.pdf | Section 21 | p. 9]."
    patched, added = ensure_malformed_value_warning(raw_ans, "answered", "What is the loan cancellation fee?", [s5_s21])
    assert len(added) == 1
    assert "Data Quality Warning" in patched
    assert "₹1,00,0" in patched
    assert "₹1,000" not in patched and "₹10,000" not in patched
    assert verify_response(patched, "answered", [s5_s21]).passed is True

    # Already warned -> no duplicate warning appended
    already = raw_ans + " Note: malformed formatting; please confirm the intended value with FinBase support."
    patched2, added2 = ensure_malformed_value_warning(already, "answered", "What is the loan cancellation fee?", [s5_s21])
    assert added2 == []
    assert patched2 == already

    # Unrelated foreclosure query -> must NOT pollute with cancellation-row warning
    unrel = "Foreclosure charge before 24 months is 3% [sample_5.pdf | Section 21 | p. 9]."
    patched3, added3 = ensure_malformed_value_warning(unrel, "answered", "What is the foreclosure charge?", [s5_s21])
    assert added3 == []
    assert patched3 == unrel


def test_conflict_alerts_and_prompt_distinguish_separate_policy_contexts() -> None:
    s5_s6 = RetrievedChunk("c1", "Section 6.2 foreclosure 3%", {"source": "sample_5.pdf", "section_id": "Section 6", "page_number": 3, "page_end": 3})
    s5_s21 = RetrievedChunk("c2", "Foreclosure 3.0% 18% GST Extra", {"source": "sample_5.pdf", "section_id": "Section 21", "page_number": 9, "page_end": 9})
    s5_faq = RetrievedChunk("c3", "According to Section 4.2 foreclosure is 3% + 18% GST", {"source": "sample_5.pdf", "section_id": "Section 23", "page_number": 9, "page_end": 24})
    _, conflicts = detect_chunk_alerts([s5_s6, s5_s21, s5_faq])
    assert any("Upfront Processing Charges" in c and "Section 6.2" in c and "18% GST Extra" in c for c in conflicts)

    assert "Section 4.2 governs Upfront Processing Charges" in ANSWER_SYSTEM_PROMPT
    assert "NEVER write \"membership (calendar) year\"" in ANSWER_SYSTEM_PROMPT
    assert "Never treat metadata tags alone as proof" in ANSWER_SYSTEM_PROMPT

    # Prompt labels metadata-only pointer clearly as NOT verbatim policy proof
    s5_ptr = RetrievedChunk(
        chunk_id="canon::sample_5.pdf::faq_007",
        text="Q007: Generic FAQ.",
        metadata={"source": "sample_5.pdf", "section_id": "Section 23", "page_number": 10, "page_end": 25, "clause_ids": ["PL-REG-047"]},
    )
    prompt = build_answer_user_prompt("What is PL-REG-047?", [s5_ptr])
    assert "not verbatim policy proof" in prompt

    # Once an expanded chunk already carries PL-REG-047 verbatim, suppress the duplicate pointer on s5_ptr
    s5_exp = RetrievedChunk(
        chunk_id="expand::sample_5.pdf::pl-reg-047::p17",
        text="Q047: Minimum credit score 720. [Reference Policy Section: Clause PL-REG-047].",
        metadata={"source": "sample_5.pdf", "section_id": "Section 23", "page_number": 17, "page_end": 17, "clause_ids": ["PL-REG-047"]},
    )
    prompt_with_exp = build_answer_user_prompt("What is PL-REG-047?", [s5_exp, s5_ptr])
    assert "not verbatim policy proof" not in prompt_with_exp
    assert "PL-REG-047" in prompt_with_exp

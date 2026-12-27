"""Phase 4 regression tests: eval dataset integrity, table-row bleed, malformed amounts, conflicts, prompt compaction."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.evaluation.phase4_eval import _evaluate_answer_automated, compute_e2e_metrics
from src.generation.prompts import ANSWER_SYSTEM_PROMPT, build_answer_user_prompt
from src.generation.verifier import detect_table_row_bleed, verify_numbers, verify_response
from src.schemas import RetrievedChunk

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = ROOT / "artifacts"
DATASET_PATH = ROOT / "src" / "evaluation" / "eval_dataset.json"


def _s5_section21_chunk() -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id="canon::sample_5.pdf::section_21::p00",
        text=(
            "Document: FinBase Personal Loans Master Policy & Operational Manual | "
            "Code: FB-POL-PL-2026-V4 | Section: Section 21: Master Schedule of Personal Loan Fees and Charges\n\n"
            "| Fee Category | Standard Charge | Tax Applicability | Waiver Condition |\n"
            "| --- | --- | --- | --- |\n"
            "| Application Processing Fee | 1.5% of loan amount (Min ₹1,000, Max ₹15,000) | 18% GST Extra | Non-refundable |\n"
            "| Mandate Registration / E-sign | ₹150 - ₹350 (State Stamp Duty) | Included | None |\n"
            "| Foreclosure Charge (< 24 Months) | 3.0% of outstanding principal | 18% GST Extra | Strictly non-waivable |\n"
            "| Loan Cancellation / Reversal Fee | ₹1,00,0 + Interest accrued during cooling days | 18% GST Extra | Within 3-day cooling period |"
        ),
        metadata={
            "source": "sample_5.pdf",
            "document_code": "FB-POL-PL-2026-V4",
            "category": "personal_loans",
            "section_id": "Section 21",
            "section_heading": "Section 21: Master Schedule of Personal Loan Fees and Charges",
            "page_number": 9,
            "page_end": 9,
            "content_type": "master_table",
            "clause_ids": [],
            "anomaly_flags": ["malformed_currency_format:₹1,00,0"],
        },
    )


def _s4_section4_chunk() -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id="canon::sample_4.pdf::section_4::p00",
        text=(
            "| Standard Code | Service Type | Daily Limit | Monthly Cap | Fee Beyond Limit |\n"
            "| --- | --- | --- | --- | --- |\n"
            "| SAV-OPS-403 | Contactless Tap | ₹5,00,0 | ₹25,000 | Free |"
        ),
        metadata={
            "source": "sample_4.pdf",
            "document_code": "FB-POL-SAV-2026-V3",
            "category": "savings_banking",
            "section_id": "Section 4",
            "section_heading": "Section 4: Savings Account Telemetry & Operational Standards 4",
            "page_number": 2,
            "page_end": 8,
            "content_type": "operational_standard",
            "clause_ids": ["SAV-OPS-403", "SAV-OPS-503", "SAV-OPS-603", "SAV-OPS-1203"],
            "anomaly_flags": ["malformed_currency_format:₹5,00,0"],
        },
    )


@pytest.mark.skipif(
    not DATASET_PATH.exists(),
    reason="eval_dataset.json is hosted in private HF dataset, not public Git.",
)
def test_eval_dataset_schema_and_coverage() -> None:
    ds = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    cases = ds["cases"]
    meta = ds["metadata"]
    assert len(cases) == meta["total_questions"]

    # Exact status distribution
    actual_dist = {"answered": 0, "excluded": 0, "abstained": 0}
    for c in cases:
        actual_dist[c["expected_status"]] += 1
        assert c["id"] and c["query"] and c["expected_answer"]
    assert actual_dist == meta["status_distribution"]

    # Covers all 6 PDFs
    sources = {c["expected_source"] for c in cases if c["expected_source"]}
    assert sources == {f"sample_{i}.pdf" for i in range(1, 7)}

    # Covers required question types
    qtypes = {c["question_type"] for c in cases}
    for required in (
        "table_numerical",
        "exact_code",
        "cross_page_table",
        "explicit_exclusion",
        "out_of_scope",
        "malformed_value",
        "conflicting_policy",
        "multi_turn_followup",
        "similar_table_rows",
    ):
        assert required in qtypes, f"Missing question_type: {required}"


def test_table_row_bleed_detected_and_clean_answer_passes() -> None:
    chunks = [_s5_section21_chunk()]

    # Regression case: Phase 3 LIVE-09 leaked "non-refundable" onto Loan Cancellation / Reversal Fee
    leaky_answer = (
        "The Loan Cancellation / Reversal Fee is ₹1,00,0 plus interest accrued during cooling days, "
        "with 18% GST applied — the fee is non\u2011refundable [sample_5.pdf | Section 21 | p. 9]."
    )
    warnings = detect_table_row_bleed(leaky_answer, chunks)
    assert len(warnings) == 1
    rep_bad = verify_response(leaky_answer, "answered", chunks)
    assert rep_bad.passed is False
    assert any("bleed" in n.lower() for n in rep_bad.notes)

    # Proper row-isolated answer passes cleanly
    clean_answer = (
        "The Loan Cancellation / Reversal Fee is ₹1,00,0 plus interest accrued during cooling days, "
        "18% GST Extra, waiver condition: within 3-day cooling period [sample_5.pdf | Section 21 | p. 9]."
    )
    assert detect_table_row_bleed(clean_answer, chunks) == []
    rep_good = verify_response(clean_answer, "answered", chunks)
    assert rep_good.passed is True

    # Two separate bullets discussing both fees correctly must NOT false-positive
    both_answer = (
        "- Application Processing Fee: 1.5% (Min ₹1,000, Max ₹15,000), 18% GST Extra, Non-refundable [sample_5.pdf | Section 21 | p. 9].\n"
        "- Loan Cancellation / Reversal Fee: ₹1,00,0 + Interest accrued during cooling days, 18% GST Extra, Within 3-day cooling period [sample_5.pdf | Section 21 | p. 9]."
    )
    assert detect_table_row_bleed(both_answer, chunks) == []
    assert verify_response(both_answer, "answered", chunks).passed is True


def test_malformed_amounts_preserved_and_guesses_rejected() -> None:
    s4 = [_s4_section4_chunk()]
    v_ok, u_ok = verify_numbers("SAV-OPS-403 daily limit is ₹5,00,0 and monthly cap is ₹25,000.", s4)
    assert "₹5,00,0" in v_ok and "₹25,000" in v_ok
    assert u_ok == []

    _, u_bad = verify_numbers("SAV-OPS-403 daily limit is ₹5,000 or ₹50,000.", s4)
    assert "₹5,000" in u_bad and "₹50,000" in u_bad

    s5 = [_s5_section21_chunk()]
    _, u_s5_bad = verify_numbers("Loan cancellation fee is ₹10,000.", s5)
    assert "₹10,000" in u_s5_bad


def test_conflicting_policy_alerts_cover_sample5_and_sample3() -> None:
    s5_s4 = RetrievedChunk(
        chunk_id="canon::sample_5.pdf::section_4::p00",
        text="Disbursal stamp duty and e-mandate registration fees (₹150 to ₹400).",
        metadata={"source": "sample_5.pdf", "section_id": "Section 4", "page_number": 2, "page_end": 2},
    )
    rep5 = verify_response(
        "Section 4.2 lists ₹150 to ₹400 [sample_5.pdf | Section 4 | p. 2], while Section 21 lists ₹150 - ₹350 [sample_5.pdf | Section 21 | p. 9].",
        "answered",
        [s5_s4, _s5_section21_chunk()],
    )
    assert rep5.passed is True
    assert any("₹150 to ₹400" in a and "₹150 - ₹350" in a for a in rep5.conflict_alerts)

    s3_s1 = RetrievedChunk(
        chunk_id="canon::sample_3.pdf::section_1::p00",
        text="Luxe waived if spend exceeds ₹1,20,000 in the preceding membership year.",
        metadata={"source": "sample_3.pdf", "section_id": "Section 1", "page_number": 1, "page_end": 2},
    )
    s3_faq = RetrievedChunk(
        chunk_id="canon::sample_3.pdf::faq_002",
        text="Luxe waived if spend exceeds ₹1,20,000 in the previous calendar year.",
        metadata={"source": "sample_3.pdf", "section_id": "Section 23", "page_number": 10, "page_end": 25},
    )
    rep3 = verify_response(
        "Waived above ₹1,20,000 [sample_3.pdf | Section 1 | p. 1-2] [sample_3.pdf | Section 23 | p. 10-25].",
        "answered",
        [s3_s1, s3_faq],
    )
    assert any("membership year" in a and "calendar year" in a for a in rep3.conflict_alerts)


def test_prompt_compaction_keeps_alerts_and_matched_ids_only() -> None:
    s5 = _s5_section21_chunk()
    s4 = _s4_section4_chunk()
    prompt_s5 = build_answer_user_prompt("What is the loan cancellation fee?", [s5])
    # Duplicated prefix removed
    assert "Document: FinBase Personal Loans Master Policy" not in prompt_s5
    # Anomaly alert and exact citation tag kept
    assert "ANOMALY ALERT" in prompt_s5
    assert "₹1,00,0" in prompt_s5
    assert "[sample_5.pdf | Section 21 | p. 9]" in prompt_s5
    # Row-level grounding enforced in system prompt
    assert "ROW-LEVEL" in ANSWER_SYSTEM_PROMPT

    # Only matched clause ID included (as index pointer), unrelated merged IDs omitted
    prompt_s4 = build_answer_user_prompt("What is SAV-OPS-1203?", [s4])
    assert "Index pointer only" in prompt_s4
    assert "SAV-OPS-1203" in prompt_s4
    assert "SAV-OPS-503" not in prompt_s4
    # Must NOT emit [C1] / [C2] bracketed labels that confuse LLM citations
    assert "[C1]" not in prompt_s4


def test_verifier_nnbsp_trailing_comma_and_lump_regressions() -> None:
    s1 = RetrievedChunk(
        chunk_id="canon::sample_1.pdf::section_6::p00",
        text="| Overnight Liquid Fund | ₹500 Lump | Instant / T+1 | Low | CAMS |",
        metadata={"source": "sample_1.pdf", "section_id": "Section 6", "page_number": 2, "page_end": 8},
    )
    rep1 = verify_response(
        "Overnight Liquid Fund: ₹500\u202fLump, T+1, CAMS [sample_1.pdf | Section 6 | p. 2-8].",
        "answered",
        [s1],
    )
    assert rep1.passed is True
    assert rep1.unverified_numbers == []

    s3 = RetrievedChunk(
        chunk_id="canon::sample_3.pdf::section_3::p00",
        text="MAD is 5% of total outstanding balance, or ₹250 (whichever is higher).",
        metadata={"source": "sample_3.pdf", "section_id": "Section 3", "page_number": 2, "page_end": 2},
    )
    rep3 = verify_response(
        "MAD is 5\u202f% or ₹250, whichever is higher [sample_3.pdf | Section 3 | p. 2].",
        "answered",
        [s3],
    )
    assert rep3.passed is True
    assert rep3.unverified_numbers == []


@pytest.mark.skipif(
    not ((ARTIFACTS_DIR / "live_05_pl_postfix.json").exists() and (ARTIFACTS_DIR / "live_evaluation_phase3.json").exists()),
    reason="Per-question live evaluation logs are hosted in private HF dataset, not public Git.",
)
def test_phase3_postfix_live05_artifact_validates_all_three_citations() -> None:
    postfix = json.loads((ARTIFACTS_DIR / "live_05_pl_postfix.json").read_text(encoding="utf-8"))
    assert postfix["id"] == "LIVE-05-PL"
    assert postfix["verification"]["passed"] is True
    assert postfix["verification"]["valid_citation_count"] == 3
    assert postfix["verification"]["invalid_citation_count"] == 0
    assert postfix["verification"]["unverified_numbers"] == []

    # Original Phase 3 live evaluation report preserved untouched
    orig = json.loads((ARTIFACTS_DIR / "live_evaluation_phase3.json").read_text(encoding="utf-8"))
    live05_orig = next(r for r in orig["results"] if r["id"] == "LIVE-05-PL")
    assert live05_orig["verification"]["passed"] is False


def test_automated_eval_scoring_detects_forbidden_bleed_and_metrics() -> None:
    case = {
        "expected_status": "answered",
        "critical_facts": ["₹1,00,0", "3-day cooling period"],
        "forbidden_terms": ["non-refundable"],
        "malformed_guesses_forbidden": ["₹1,000"],
    }
    bad = _evaluate_answer_automated(
        case,
        "answered",
        "Cancellation fee is ₹1,000 and non-refundable.",
        {"notes": ["Possible table-row condition bleed"]},
    )
    assert bad["automated_answer_correct"] is False
    assert "non-refundable" in bad["forbidden_terms_found"]
    assert "₹1,000" in bad["malformed_guesses_found"]

    good = _evaluate_answer_automated(
        case,
        "answered",
        "Cancellation fee is ₹1,00,0 within 3-day cooling period.",
        {"notes": []},
    )
    assert good["automated_answer_correct"] is True
    assert compute_e2e_metrics([]) == {}

"""Phase 5 Streamlit integration tests using streamlit.testing.v1.AppTest.

Mocks `get_pipeline()` so tests run deterministically with zero live Groq quota usage
and verify ANSWERED, EXCLUDED, ABSTAINED, multi-turn follow-up, malformed/conflict
warnings, API quota error handling (with secret redaction), and conversation reset.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import streamlit as st
from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")

from src.schemas import CitationRef, RagResponse, RetrievedChunk, VerificationReport
from src.ui.helpers import (
    build_history_payload,
    extract_warnings,
    format_friendly_error,
    get_status_meta,
)


def _chunk(src: str = "sample_5.pdf", sec: str = "Section 21", p: int = 9) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"canon::{src}::{sec.lower().replace(' ', '_')}::p00",
        text="Mocked grounded text.",
        metadata={"source": src, "section_id": sec, "page_number": p, "page_end": p},
        dense_score=0.81,
        bm25_score=18.4,
        rrf_score=0.032,
        retrieval_source="hybrid",
    )


class _StubPipeline:
    def __init__(self, responses: list[RagResponse | Exception]) -> None:
        self._responses = list(responses)
        self.calls: list[dict] = []

    def ask(self, query: str, history=None, **kwargs) -> RagResponse:
        self.calls.append({"query": query, "history": list(history or [])})
        nxt = self._responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


def _run_chat_turn(at: AppTest, text: str) -> None:
    at.chat_input[0].set_value(text).run()


def _run_with_stub(stub: _StubPipeline) -> AppTest:
    # Patch the underlying classmethod so AppTest's isolated script namespace always receives our stub
    with patch("src.generation.rag_pipeline.FinBaseRAGPipeline.from_defaults", return_value=stub):
        return AppTest.from_file(APP_PATH, default_timeout=25).run()


def test_app_renders_answered_with_citations_and_warnings() -> None:
    resp = RagResponse(
        query="What is the loan cancellation fee?",
        rewritten_query="What is the loan cancellation fee?",
        answer="The fee is ₹1,00,0 + 18% GST within 3-day cooling period.",
        status="answered",
        citations=[CitationRef("sample_5.pdf", "Section 21", 9, 9, "[sample_5.pdf | Section 21 | p. 9]", valid=True, reason="ok")],
        retrieved_chunks=[_chunk("sample_5.pdf", "Section 21", 9)],
        verification=VerificationReport(
            valid_citation_count=1,
            invalid_citation_count=0,
            malformed_value_alerts=["sample_5.pdf (Section 21, p. 9): contains malformed amount '₹1,00,0'."],
            conflict_alerts=["sample_5.pdf cross-section conflict: Section 4.2 governs Upfront Processing Charges."],
            passed=True,
        ),
        gate_reason="dense_pass",
        model_name="openai/gpt-oss-120b",
        total_latency_ms=420.0,
        prompt_tokens=1800,
        completion_tokens=200,
    )
    stub = _StubPipeline([resp])
    st.cache_resource.clear()
    with patch("src.generation.rag_pipeline.FinBaseRAGPipeline.from_defaults", return_value=stub):
        at = AppTest.from_file(APP_PATH, default_timeout=25).run()
        assert not at.exception
        _run_chat_turn(at, "What is the loan cancellation fee?")
        assert not at.exception
        all_md = "\n".join(m.value for m in at.markdown)
        assert "ANSWERED" in all_md
        assert "₹1,00,0" in all_md
        assert "sample_5.pdf | Section 21 | p. 9" in all_md
        all_warn = "\n".join(w.value for w in at.warning)
        assert "₹1,00,0" in all_warn
        all_info = "\n".join(i.value for i in at.info)
        assert "Upfront Processing Charges" in all_info


def test_app_renders_excluded_and_abstained_distinctly() -> None:
    excl = RagResponse(
        query="Does FinBase offer crypto?",
        rewritten_query="Does FinBase offer crypto?",
        answer="FinBase does NOT offer cryptocurrency trading.",
        status="excluded",
        citations=[CitationRef("sample_1.pdf", "Section 22", 8, 8, "[sample_1.pdf | Section 22 | p. 8]", valid=True, reason="ok")],
        retrieved_chunks=[_chunk("sample_1.pdf", "Section 22", 8)],
        verification=VerificationReport(valid_citation_count=1, passed=True),
    )
    abst = RagResponse(
        query="What is the 30-year home loan rate?",
        rewritten_query="What is the 30-year home loan rate?",
        answer="I could not find home loan rates in the provided FinBase documents.",
        status="abstained",
        verification=VerificationReport(passed=True, notes=["Abstained cleanly."]),
    )
    stub = _StubPipeline([excl, abst])
    st.cache_resource.clear()
    with patch("src.generation.rag_pipeline.FinBaseRAGPipeline.from_defaults", return_value=stub):
        at = AppTest.from_file(APP_PATH, default_timeout=25).run()
        _run_chat_turn(at, "Does FinBase offer crypto?")
        assert "EXCLUDED" in "\n".join(m.value for m in at.markdown)
        _run_chat_turn(at, "What is the 30-year home loan rate?")
        assert "ABSTAINED" in "\n".join(m.value for m in at.markdown)
        assert not at.exception


def test_app_supports_followup_history_and_reset_conversation() -> None:
    turn1 = RagResponse(
        query="Foreclosure in 18 months?",
        rewritten_query="Foreclosure in 18 months?",
        answer="3% of principal before 24 months.",
        status="answered",
        citations=[CitationRef("sample_5.pdf", "Section 6", 3, 3, "[sample_5.pdf | Section 6 | p. 3]", valid=True, reason="ok")],
        retrieved_chunks=[_chunk("sample_5.pdf", "Section 6", 3)],
        verification=VerificationReport(valid_citation_count=1, passed=True),
    )
    turn2 = RagResponse(
        query="What about after 26 months?",
        rewritten_query="What is the personal loan foreclosure charge after 26 months?",
        answer="1.5% of principal after 24 months.",
        status="answered",
        citations=[CitationRef("sample_5.pdf", "Section 6", 3, 3, "[sample_5.pdf | Section 6 | p. 3]", valid=True, reason="ok")],
        retrieved_chunks=[_chunk("sample_5.pdf", "Section 6", 3)],
        verification=VerificationReport(valid_citation_count=1, passed=True),
    )
    stub = _StubPipeline([turn1, turn2])
    st.cache_resource.clear()
    with patch("src.generation.rag_pipeline.FinBaseRAGPipeline.from_defaults", return_value=stub):
        at = AppTest.from_file(APP_PATH, default_timeout=25).run()
        _run_chat_turn(at, "Foreclosure in 18 months?")
        _run_chat_turn(at, "What about after 26 months?")
        # History from turn 1 must be passed into turn 2
        assert len(stub.calls[1]["history"]) == 2
        assert stub.calls[1]["history"][0]["role"] == "user"
        assert stub.calls[1]["history"][1]["role"] == "assistant"
        assert any("after 26 months" in c.value for c in at.caption)

        # Reset button clears conversation cleanly
        reset_btn = next(b for b in at.button if b.key == "reset_btn")
        reset_btn.click().run()
        assert not at.exception
        assert len(at.session_state["messages"]) == 0


def test_app_handles_api_quota_error_without_exposing_secrets() -> None:
    secret = "gsk_verySecretTestToken999999"
    err_resp = RagResponse(
        query="FD rate?",
        rewritten_query="FD rate?",
        answer=f"Error code: 429 rate_limit_exceeded using key {secret}",
        status="error",
    )
    stub = _StubPipeline([err_resp])
    st.cache_resource.clear()
    with patch("src.generation.rag_pipeline.FinBaseRAGPipeline.from_defaults", return_value=stub):
        at = AppTest.from_file(APP_PATH, default_timeout=25).run()
        _run_chat_turn(at, "FD rate?")
        assert not at.exception
        assert "ERROR" in "\n".join(m.value for m in at.markdown)
        err_text = "\n".join(e.value for e in at.error)
        assert "quota" in err_text.lower() or "rate" in err_text.lower()
        assert secret not in err_text
        assert "gsk_" not in err_text


def test_ui_helpers_unit_checks() -> None:
    assert get_status_meta("excluded")["label"] == "EXCLUDED"
    assert get_status_meta("unknown")["label"] == "ERROR"
    msg = format_friendly_error("Error 429 rate_limit_exceeded with gsk_abc123", api_key="gsk_abc123")
    assert "gsk_abc123" not in msg
    assert "quota" in msg.lower()
    hist = build_history_payload(
        [
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "a1", "status": "answered"},
            {"role": "user", "content": "q2"},
            {"role": "assistant", "content": "err", "status": "error"},
        ]
    )
    assert len(hist) == 3  # error turn excluded from follow-up history
    dq, cf = extract_warnings(RagResponse("q", "q", "a", "answered", verification=None))
    assert dq == [] and cf == []

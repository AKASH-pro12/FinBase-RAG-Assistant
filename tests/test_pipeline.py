"""Mocked unit tests for Phase 3 grounded RAG pipeline, citations, numeric verification, conflicts, and rewriting."""

from __future__ import annotations

from src.generation.llm_client import GroqClientError, GroqLLMClient, LLMResult, sanitize_error_message
from src.generation.prompts import build_answer_user_prompt
from src.generation.rag_pipeline import FinBaseRAGPipeline, parse_status_and_body
from src.generation.verifier import validate_citations, verify_numbers, verify_response
from src.retrieval.hybrid_retriever import RetrievalResponse
from src.schemas import RetrievedChunk


def _sample_chunks() -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            chunk_id="canon::sample_5.pdf::section_6::p00",
            text=(
                "Section 6.2: Foreclosure Charges & Rules\n"
                "The applicable foreclosure charge is 3% of the outstanding principal "
                "if closed prior to 24 months. After 24 months, it is 1.5%."
            ),
            metadata={
                "source": "sample_5.pdf",
                "document_code": "FB-POL-PL-2026-V4",
                "category": "personal_loans",
                "section_id": "Section 6",
                "section_heading": "Section 6: Prepayment, Part-Payment, and Foreclosure Guidelines",
                "page_number": 3,
                "page_end": 3,
                "content_type": "policy_section",
                "clause_ids": [],
                "anomaly_flags": [],
            },
            dense_score=0.84,
            bm25_score=18.2,
            rrf_score=0.032,
        ),
        RetrievedChunk(
            chunk_id="canon::sample_5.pdf::section_21::p00",
            text=(
                "Section 21: Master Schedule of Personal Loan Fees and Charges\n"
                "| Foreclosure Charge (< 24 Months) | 3.0% of outstanding principal | 18% GST Extra |\n"
                "| Mandate Registration | ₹150 - ₹350 | Included |\n"
                "| Loan Cancellation / Reversal Fee | ₹1,00,0 + Interest accrued | 18% GST Extra |"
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
            dense_score=0.80,
            bm25_score=15.0,
            rrf_score=0.030,
        ),
        RetrievedChunk(
            chunk_id="canon::sample_1.pdf::section_22::p00",
            text=(
                "Section 22: Explicit Product Exclusions & Unsupported Services Policy\n"
                "FinBase does NOT provide cryptocurrency trading, Bitcoin/Ethereum wallets."
            ),
            metadata={
                "source": "sample_1.pdf",
                "document_code": "FB-POL-FDW-2026-V3",
                "category": "fixed_deposits_wealth",
                "section_id": "Section 22",
                "section_heading": "Section 22: Explicit Product Exclusions & Unsupported Services Policy",
                "page_number": 8,
                "page_end": 8,
                "content_type": "exclusion_policy",
                "clause_ids": [],
                "anomaly_flags": [],
            },
            dense_score=0.77,
            bm25_score=12.4,
            rrf_score=0.028,
        ),
    ]


class _FakeRetriever:
    def __init__(self, chunks: list[RetrievedChunk], is_relevant: bool = True) -> None:
        self.chunks = chunks
        self.is_relevant = is_relevant
        self.seen_queries: list[str] = []

    def retrieve(self, query: str, **kwargs) -> RetrievalResponse:
        self.seen_queries.append(query)
        return RetrievalResponse(
            query=query,
            results=self.chunks if self.is_relevant else [],
            is_relevant=self.is_relevant,
            top_dense_score=0.84 if self.is_relevant else 0.40,
            top_bm25_score=18.2 if self.is_relevant else 0.0,
            top_rrf_score=0.032 if self.is_relevant else 0.0,
            gate_reason="dense_pass" if self.is_relevant else "below_threshold",
            embed_latency_ms=5.0,
            retrieval_latency_ms=12.0,
        )


class _FakeLLM:
    def __init__(self, responses: list[str | Exception]) -> None:
        self.responses = list(responses)
        self.calls: list[dict] = []

    def chat(self, system_prompt, user_prompt, temperature=None, max_tokens=None, model=None) -> LLMResult:
        self.calls.append(
            {
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
        )
        nxt = self.responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return LLMResult(text=nxt, model="mock-groq-model", latency_ms=25.0, prompt_tokens=100, completion_tokens=30)


def test_citation_validation_accepts_valid_and_rejects_fabricated() -> None:
    chunks = _sample_chunks()
    answer = (
        "Foreclosure before 24 months is 3% [sample_5.pdf | Section 6.2 | p. 3]. "
        "Hallucinated ref [sample_9.pdf | Section 1 | p. 1] and wrong page [sample_5.pdf | Section 6.2 | p. 99] "
        "and wrong section [sample_5.pdf | Section 12 | p. 3]."
    )
    cits = validate_citations(answer, chunks)
    by_tag = {c.raw_tag: c for c in cits}
    assert by_tag["[sample_5.pdf | Section 6.2 | p. 3]"].valid is True
    assert by_tag["[sample_9.pdf | Section 1 | p. 1]"].valid is False
    assert by_tag["[sample_9.pdf | Section 1 | p. 1]"].reason == "source_not_retrieved"
    assert by_tag["[sample_5.pdf | Section 6.2 | p. 99]"].reason == "page_not_in_retrieved_span"
    assert by_tag["[sample_5.pdf | Section 12 | p. 3]"].reason == "section_mismatch"


def test_numeric_verification_catches_hallucinations_and_blocks_malformed_guessing() -> None:
    chunks = _sample_chunks()
    # Verbatim 3.0% matches 3% cleanly; ₹1,00,0 matches verbatim ₹1,00,0
    verified, unverified = verify_numbers(
        "Charge is 3.0% plus 18% GST and cancellation fee is listed as ₹1,00,0.",
        chunks,
    )
    assert "3.0%" in verified and "18%" in verified and "₹1,00,0" in verified
    assert unverified == []

    # Guessing ₹1,000 or ₹10,000 for malformed ₹1,00,0 MUST fail verification!
    verified2, unverified2 = verify_numbers(
        "Cancellation fee is ₹1,000 and penalty is 4.5%.",
        chunks,
    )
    assert "₹1,000" in unverified2
    assert "4.5%" in unverified2


def test_conflict_and_malformed_alerts_surfaced_automatically() -> None:
    chunks = _sample_chunks()
    report = verify_response(
        "Before 24 months the charge is 3% [sample_5.pdf | Section 6.2 | p. 3] "
        "plus 18% GST [sample_5.pdf | Section 21 | p. 9].",
        status="answered",
        retrieved_chunks=chunks,
    )
    assert report.passed is True
    assert any("₹1,00,0" in a for a in report.malformed_value_alerts)
    assert any("Section 6.2" in c and "Section 21" in c for c in report.conflict_alerts)


def test_pipeline_distinguishes_exclusion_vs_abstention() -> None:
    chunks = _sample_chunks()

    # Exclusion case
    llm_ex = _FakeLLM([
        "STATUS: EXCLUDED\nNo, FinBase explicitly does NOT provide cryptocurrency trading [sample_1.pdf | Section 22 | p. 8]."
    ])
    pipe_ex = FinBaseRAGPipeline(_FakeRetriever(chunks), llm_ex)
    resp_ex = pipe_ex.ask("Can I trade Bitcoin on FinBase?")
    assert resp_ex.status == "excluded"
    assert "STATUS:" not in resp_ex.answer
    assert resp_ex.verification is not None and resp_ex.verification.passed is True
    assert llm_ex.calls[0]["temperature"] == 0.0

    # LLM abstention case
    llm_ab = _FakeLLM([
        "STATUS: ABSTAINED\nI could not find information about a 30-year home loan in the provided FinBase knowledge base."
    ])
    pipe_ab = FinBaseRAGPipeline(_FakeRetriever(chunks), llm_ab)
    resp_ab = pipe_ab.ask("What is the 30-year home loan rate?")
    assert resp_ab.status == "abstained"
    assert "STATUS:" not in resp_ab.answer


def test_pre_llm_gate_abstains_without_calling_llm() -> None:
    llm = _FakeLLM(["Should never be called"])
    pipe = FinBaseRAGPipeline(_FakeRetriever([], is_relevant=False), llm)
    resp = pipe.ask("Who won the 2022 World Cup?")
    assert resp.status == "abstained"
    assert len(llm.calls) == 0


def test_followup_query_rewriting_and_error_fallback() -> None:
    chunks = _sample_chunks()
    history = [
        {"role": "user", "content": "What is the personal loan foreclosure charge before 24 months?"},
        {"role": "assistant", "content": "It is 3% of the outstanding principal."},
    ]
    retriever = _FakeRetriever(chunks)
    llm = _FakeLLM([
        "What is the personal loan foreclosure charge after 24 months?",
        "STATUS: ANSWERED\nAfter 24 months, the foreclosure charge is 1.5% [sample_5.pdf | Section 6.2 | p. 3].",
    ])
    pipe = FinBaseRAGPipeline(retriever, llm)
    resp = pipe.ask("What about after 24 months?", history=history)
    assert resp.rewritten_query == "What is the personal loan foreclosure charge after 24 months?"
    assert retriever.seen_queries == ["What is the personal loan foreclosure charge after 24 months?"]
    assert resp.status == "answered"

    # Safe fallback if rewriter fails
    retriever2 = _FakeRetriever(chunks)
    llm2 = _FakeLLM([
        GroqClientError("timeout"),
        "STATUS: ANSWERED\nForeclosure is 3% [sample_5.pdf | Section 6.2 | p. 3].",
    ])
    pipe2 = FinBaseRAGPipeline(retriever2, llm2)
    resp2 = pipe2.ask("What about after 24 months?", history=history)
    assert resp2.rewritten_query == "What about after 24 months?"
    assert retriever2.seen_queries == ["What about after 24 months?"]


    # Safe fallback if rewriter returns empty text (e.g. reasoning model hits max_tokens)
    retriever3 = _FakeRetriever(chunks)
    llm3 = _FakeLLM([
        "",
        "STATUS: ANSWERED\nForeclosure is 3% [sample_5.pdf | Section 6.2 | p. 3].",
    ])
    pipe3 = FinBaseRAGPipeline(retriever3, llm3)
    resp3 = pipe3.ask("What about after 24 months?", history=history)
    assert resp3.rewritten_query == "What about after 24 months?"
    assert resp3.status == "answered"


def test_unicode_lenticular_citations_and_nnbsp_verified() -> None:
    chunks = [
        RetrievedChunk(
            chunk_id="canon::sample_1.pdf::section_1::p00",
            text="Senior citizens earn 8.00% p.a. over regular 7.50% p.a. (+0.50% p.a.) on 1 year FD.",
            metadata={
                "source": "sample_1.pdf",
                "document_code": "FB-POL-FDW-2026-V3",
                "section_id": "Section 1",
                "section_heading": "Section 1: Fixed Deposit Tenures",
                "page_number": 1,
                "page_end": 2,
            },
        )
    ]
    ans = "Senior citizens earn 8.00\u202f% p.a.【sample_1.pdf | Section 1 | p. 1-2】."
    rep = verify_response(ans, status="answered", retrieved_chunks=chunks)
    assert rep.passed is True
    assert rep.valid_citation_count == 1
    assert rep.invalid_citation_count == 0
    assert rep.unverified_numbers == []


def test_prompt_includes_anomaly_alert_for_malformed_chunks() -> None:
    prompt = build_answer_user_prompt("What is the cancellation fee?", _sample_chunks())
    assert "ANOMALY ALERT" in prompt
    assert "₹1,00,0" in prompt


def test_secret_redaction_and_unconfigured_client() -> None:
    secret = "gsk_superSecretExampleToken123456"
    msg = sanitize_error_message(f"Invalid key {secret} sent in header", api_key=secret)
    assert secret not in msg
    assert "[REDACTED" in msg

    client = GroqLLMClient(api_key="", model="llama-3.3-70b-versatile")
    assert client.is_configured is False
    try:
        client.list_available_models()
        assert False, "Expected GroqClientError when API key is empty"
    except GroqClientError as exc:
        assert "GROQ_API_KEY" in str(exc)


def test_status_header_parser() -> None:
    assert parse_status_and_body("STATUS: ANSWERED\nHello.") == ("answered", "Hello.")
    assert parse_status_and_body("STATUS: EXCLUDED\nNot offered.") == ("excluded", "Not offered.")
    assert parse_status_and_body("STATUS: ABSTAINED\nNot found.") == ("abstained", "Not found.")
    assert parse_status_and_body("I could not find this in the documents.")[0] == "abstained"

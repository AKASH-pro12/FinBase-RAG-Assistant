"""End-to-end grounded RAG pipeline using canonical hybrid retrieval + Groq + post-checks."""

from __future__ import annotations

import re
import time
from typing import Protocol, Sequence

from src.config import Settings, get_settings
from src.generation.llm_client import GroqClientError, GroqLLMClient, LLMResult
from src.generation.prompts import (
    ANSWER_SYSTEM_PROMPT,
    REWRITE_SYSTEM_PROMPT,
    build_answer_user_prompt,
    build_rewrite_user_prompt,
)
from src.generation.verifier import verify_response
from src.retrieval.bm25_store import BM25Store
from src.retrieval.embeddings import EmbeddingService
from src.retrieval.evidence_expander import expand_missing_clause_evidence
from src.retrieval.hybrid_retriever import HybridRetriever, RetrievalResponse
from src.retrieval.vector_store import ChromaVectorStore
from src.schemas import RagResponse, RetrievedChunk

_STATUS_LINE_RE = re.compile(r"^\s*STATUS\s*:\s*(ANSWERED|EXCLUDED|ABSTAINED)\s*", re.IGNORECASE)

ABSTENTION_FALLBACK_MESSAGE = (
    "I could not find sufficient information in the provided FinBase knowledge-base documents "
    "to answer this question reliably. Please ask about FinBase Fixed Deposits & Wealth, "
    "Payments & UPI, Credit Cards, Digital Savings Accounts, Personal Loans, or KYC & Security."
)


class LLMProtocol(Protocol):
    """Minimal protocol allowing mocked LLM clients in unit tests."""

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float | None = None,
        max_tokens: int | None = None,
        model: str | None = None,
    ) -> LLMResult: ...


class RetrieverProtocol(Protocol):
    """Minimal protocol allowing mocked retrievers in unit tests."""

    def retrieve(self, query: str, **kwargs) -> RetrievalResponse: ...


def parse_status_and_body(raw_text: str) -> tuple[str, str]:
    """Parse leading `STATUS: ANSWERED | EXCLUDED | ABSTAINED` header and strip it cleanly."""
    text = (raw_text or "").strip()
    m = _STATUS_LINE_RE.match(text)
    if m:
        status = m.group(1).lower()
        body = text[m.end() :].strip()
        return status, body or ABSTENTION_FALLBACK_MESSAGE
    # Defensive fallback: if model omits header, infer abstention only on explicit refusal wording
    low = text.lower()
    if any(p in low for p in ("could not find", "not available in the provided", "not found in the finbase")):
        return "abstained", text
    return "answered", text


def _should_rewrite(query: str, history: Sequence[dict[str, str]]) -> bool:
    """Only invoke the LLM query rewriter when conversation history actually exists."""
    return bool(history and query.strip())


# Keyword hints linking malformed values strictly to queries/answers that actually concern those rows
_MALFORMED_ROW_HINTS: dict[str, tuple[str, ...]] = {
    "₹1,00,0": ("cancellation", "reversal fee", "cooling day", "cooling period"),
    "₹5,00,0": ("contactless", "sav-ops-403", "tap"),
}


def ensure_malformed_value_warning(
    answer: str,
    status: str,
    query: str,
    retrieved_chunks: Sequence[RetrievedChunk],
) -> tuple[str, list[str]]:
    """Deterministically append a customer-facing warning when a relevant malformed amount is present.

    Guarantees:
    - Reproduces the original malformed literal verbatim (never infers intended magnitude).
    - Only fires when the malformed amount is actually relevant to the answer or query
      (avoids polluting unrelated answers such as foreclosure queries).
    - Skips appending if the answer already contains an explicit malformed-formatting warning.
    """
    if status != "answered":
        return answer, []

    ans_low = answer.lower()
    q_low = query.lower()
    already_warned = any(
        phrase in ans_low
        for phrase in (
            "malformed",
            "formatting error",
            "confirm the exact",
            "confirm the intended",
            "verify the exact",
            "verify the intended",
        )
    )

    warnings_added: list[str] = []
    seen_vals: set[str] = set()
    for ch in retrieved_chunks:
        src = str(ch.metadata.get("source", "source"))
        sec = str(ch.metadata.get("section_id", "section"))
        page = ch.metadata.get("page_number", "")
        for flag in ch.metadata.get("anomaly_flags") or []:
            flag_s = str(flag)
            if "malformed_currency_format:" not in flag_s:
                continue
            val = flag_s.split(":", 1)[1].strip()
            if not val or val in seen_vals:
                continue
            # Require actual relevance: value appears in answer OR query/answer matches that row
            hints = _MALFORMED_ROW_HINTS.get(val, ())
            relevant = (val in answer) or any(h in q_low for h in hints)
            if not relevant:
                continue
            seen_vals.add(val)
            if not already_warned:
                warnings_added.append(
                    f"**Data Quality Warning:** The source document ({src}, {sec}, p. {page}) "
                    f"prints this amount literally as **{val}**, which contains malformed formatting. "
                    "FinBase cannot infer the intended value — please confirm the exact amount with FinBase support."
                )

    if not warnings_added:
        return answer, []
    return f"{answer.rstrip()}\n\n" + "\n".join(warnings_added), warnings_added


class FinBaseRAGPipeline:
    """Orchestrates rewrite -> canonical hybrid retrieval -> relevance gate -> grounded LLM -> verify."""

    def __init__(
        self,
        retriever: RetrieverProtocol,
        llm_client: LLMProtocol,
        settings: Settings | None = None,
    ) -> None:
        self.retriever = retriever
        self.llm = llm_client
        self.settings = settings or get_settings()

    @classmethod
    def from_defaults(cls, settings: Settings | None = None) -> "FinBaseRAGPipeline":
        """Build the live pipeline from persisted canonical ChromaDB + BM25 indexes + Groq client."""
        cfg = settings or get_settings()
        embedder = EmbeddingService(cfg.embedding_model)
        canon_store = ChromaVectorStore(cfg.vector_store_dir, cfg.chroma_collection_canonical)
        bm25_store = BM25Store.load(cfg.bm25_index_path)
        retriever = HybridRetriever(embedder, canon_store, bm25_store, settings=cfg)
        llm_client = GroqLLMClient(settings=cfg)
        return cls(retriever=retriever, llm_client=llm_client, settings=cfg)

    def rewrite_query(
        self,
        query: str,
        history: Sequence[dict[str, str]] | None = None,
    ) -> tuple[str, float, int, int]:
        """Rewrite a follow-up query into a standalone search query; fall back safely on error."""
        if not history or not _should_rewrite(query, history):
            return query.strip(), 0.0, 0, 0
        user_prompt = build_rewrite_user_prompt(query, history)
        try:
            res = self.llm.chat(
                system_prompt=REWRITE_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                temperature=0.0,
                # Reasoning models (e.g. openai/gpt-oss-120b) consume internal tokens inside max_tokens.
                max_tokens=384,
            )
            cleaned_lines = [
                ln.strip()
                for ln in res.text.strip().strip('"').strip("'").splitlines()
                if ln.strip()
            ]
            if not cleaned_lines:
                return query.strip(), res.latency_ms, res.prompt_tokens, res.completion_tokens
            return cleaned_lines[0], res.latency_ms, res.prompt_tokens, res.completion_tokens
        except GroqClientError:
            return query.strip(), 0.0, 0, 0

    def ask(
        self,
        query: str,
        history: Sequence[dict[str, str]] | None = None,
        top_k: int | None = None,
        enable_rewrite: bool = True,
    ) -> RagResponse:
        """Execute the full grounded RAG turn and return structured answer + verification report."""
        t_start = time.perf_counter()
        original_q = query.strip()
        if not original_q:
            return RagResponse(
                query="",
                rewritten_query="",
                answer="Please enter a customer support question about FinBase products or policies.",
                status="abstained",
                gate_reason="empty_query",
            )

        # 1) Optional follow-up query rewrite
        rewritten_q = original_q
        rw_ms = 0.0
        p_toks = 0
        c_toks = 0
        if enable_rewrite and history:
            rewritten_q, rw_ms, rw_p, rw_c = self.rewrite_query(original_q, history)
            p_toks += rw_p
            c_toks += rw_c

        # 2) Canonical hybrid retrieval (dense ChromaDB + BM25 via RRF)
        ret = self.retriever.retrieve(
            rewritten_q,
            top_k_final=top_k if top_k is not None else self.settings.top_k_final,
        )

        # 3) Conservative pre-LLM relevance gate
        if not ret.is_relevant or not ret.results:
            return RagResponse(
                query=original_q,
                rewritten_query=rewritten_q,
                answer=ABSTENTION_FALLBACK_MESSAGE,
                status="abstained",
                retrieved_chunks=ret.results,
                verification=verify_response(ABSTENTION_FALLBACK_MESSAGE, "abstained", ret.results),
                gate_reason=ret.gate_reason,
                rewrite_latency_ms=rw_ms,
                embed_latency_ms=ret.embed_latency_ms,
                retrieval_latency_ms=ret.retrieval_latency_ms,
                total_latency_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
                prompt_tokens=p_toks,
                completion_tokens=c_toks,
            )

        # 3b) Clause-level verbatim evidence expansion for explicit codes collapsed during dedup
        effective_chunks = expand_missing_clause_evidence(
            rewritten_q,
            ret.results,
            settings=self.settings,
        )

        # 4) Grounded generation (temperature = 0.0)
        user_prompt = build_answer_user_prompt(rewritten_q, effective_chunks)
        try:
            llm_res = self.llm.chat(
                system_prompt=ANSWER_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                temperature=0.0,
                max_tokens=self.settings.groq_max_tokens,
            )
        except GroqClientError as exc:
            return RagResponse(
                query=original_q,
                rewritten_query=rewritten_q,
                answer=f"Unable to generate a response right now: {exc}",
                status="error",
                retrieved_chunks=effective_chunks,
                gate_reason=ret.gate_reason,
                rewrite_latency_ms=rw_ms,
                embed_latency_ms=ret.embed_latency_ms,
                retrieval_latency_ms=ret.retrieval_latency_ms,
                total_latency_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
                prompt_tokens=p_toks,
                completion_tokens=c_toks,
            )

        p_toks += llm_res.prompt_tokens
        c_toks += llm_res.completion_tokens

        # 5) Parse status, enforce deterministic malformed-value warnings, & verify grounding
        status, body = parse_status_and_body(llm_res.text)
        body, _ = ensure_malformed_value_warning(body, status, rewritten_q, effective_chunks)
        verification = verify_response(body, status, effective_chunks)

        return RagResponse(
            query=original_q,
            rewritten_query=rewritten_q,
            answer=body,
            status=status,
            citations=verification.citations,
            retrieved_chunks=effective_chunks,
            verification=verification,
            gate_reason=ret.gate_reason,
            model_name=llm_res.model,
            rewrite_latency_ms=rw_ms,
            embed_latency_ms=ret.embed_latency_ms,
            retrieval_latency_ms=ret.retrieval_latency_ms,
            llm_latency_ms=llm_res.latency_ms,
            total_latency_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
            prompt_tokens=p_toks,
            completion_tokens=c_toks,
        )

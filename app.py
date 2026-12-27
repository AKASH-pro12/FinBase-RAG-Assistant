"""FinBase Customer Support Assistant — Phase 5 Streamlit Application.

Thin presentation layer wired directly to the existing Phase 1–4.1 grounded RAG pipeline
(`FinBaseRAGPipeline`). Contains zero duplicated retrieval, generation, or verification logic.
"""

from __future__ import annotations

import html
import os
from typing import Any

import streamlit as st

# ---------------------------------------------------------------------------
# Secret bridge for Streamlit Community Cloud (safe, never logs/displays values)
# MUST execute BEFORE importing `src.config` or any module reading Settings.
# ---------------------------------------------------------------------------
_SECRET_KEYS = (
    "GROQ_API_KEY",
    "GROQ_MODEL",
    "GROQ_TEMPERATURE",
    "GROQ_MAX_TOKENS",
    "EMBEDDING_MODEL",
    "HF_TOKEN",
    "HF_CORPUS_REPO_ID",
    "HF_CORPUS_REVISION",
    "CORPUS_CACHE_DIR",
)


def _sync_streamlit_secrets_to_env() -> None:
    """Expose non-empty top-level Streamlit Secrets to `os.environ` (precedence over stale env vars)."""
    try:
        secrets_obj = st.secrets
    except Exception:
        return
    for key in _SECRET_KEYS:
        try:
            if key in secrets_obj:
                val = str(secrets_obj[key]).strip()
                if val:
                    os.environ[key] = val
        except Exception:
            continue


_sync_streamlit_secrets_to_env()

from src.config import DOCUMENT_CATALOG, get_settings
from src.generation.rag_pipeline import FinBaseRAGPipeline
from src.retrieval.corpus_loader import CorpusLoadError, ensure_runtime_corpus, redact_secrets
from src.schemas import RagResponse
from src.ui.helpers import (
    SAMPLE_QUESTIONS,
    build_history_payload,
    extract_warnings,
    format_citation_rows,
    format_friendly_error,
    get_status_meta,
)

# ---------------------------------------------------------------------------
# Page setup & minimal FinTech styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="FinBase Support Assistant",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .fb-hero {
        background: linear-gradient(120deg, #0F172A 0%, #115E59 100%);
        color: #F8FAFC;
        padding: 1.25rem 1.5rem;
        border-radius: 12px;
        margin-bottom: 1rem;
      }
      .fb-hero h1 { margin: 0; font-size: 1.55rem; font-weight: 700; color: #F8FAFC; }
      .fb-hero p { margin: 0.35rem 0 0 0; font-size: 0.92rem; color: #CBD5E1; }
      .fb-badge {
        display: inline-block;
        padding: 0.18rem 0.6rem;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        margin-bottom: 0.45rem;
      }
      .fb-cit {
        display: inline-block;
        background: #F1F5F9;
        border: 1px solid #CBD5E1;
        color: #0F172A;
        padding: 0.18rem 0.55rem;
        border-radius: 6px;
        font-size: 0.78rem;
        margin: 0.15rem 0.3rem 0.15rem 0;
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Verifying private FinBase corpus & loading retrieval indexes...")
def get_pipeline() -> FinBaseRAGPipeline:
    """Verify private corpus (local cache or authenticated HF Dataset) and load indexes once.

    Fails closed (`CorpusLoadError`) if authentication fails, files are missing, or SHA-256
    integrity checks do not pass — never silently continues with an incomplete corpus.
    """
    settings = get_settings()
    corpus = ensure_runtime_corpus(settings=settings)
    chroma_sqlite = settings.vector_store_dir / "chroma.sqlite3"
    if not chroma_sqlite.exists() or not settings.bm25_index_path.exists():
        from src.ingestion.indexer import build_canonical_indexes

        build_canonical_indexes(canonical_chunks_path=corpus.canonical_chunks_path, reset=True)
    return FinBaseRAGPipeline.from_defaults(settings=settings)


def _render_status_badge(status: str) -> None:
    meta = get_status_meta(status)
    st.markdown(
        f"<span class='fb-badge' style='background:{meta['bg']};color:{meta['fg']};"
        f"border:1px solid {meta['border']};'>{html.escape(meta['label'])}</span>",
        unsafe_allow_html=True,
    )


def _render_assistant_message(msg: dict[str, Any]) -> None:
    status = str(msg.get("status", "answered")).lower()
    _render_status_badge(status)

    content = str(msg.get("content", ""))
    if status == "error":
        st.error(content)
        return

    st.markdown(content)

    citations = msg.get("citations") or []
    if citations:
        chips = []
        for c in citations:
            icon = "✓" if c["valid"] else "⚠"
            lbl = html.escape(f"{icon} {c['source']} | {c['section']} | {c['page']}")
            chips.append(f"<span class='fb-cit'>{lbl}</span>")
        st.markdown("**Sources:** " + "".join(chips), unsafe_allow_html=True)

    data_warnings = msg.get("data_quality_warnings") or []
    conflict_warnings = msg.get("conflict_warnings") or []
    if data_warnings or conflict_warnings:
        with st.expander(
            f"Warnings ({len(data_warnings) + len(conflict_warnings)}) — Data Quality & Policy Conflicts",
            expanded=bool(data_warnings),
        ):
            for w in data_warnings:
                st.warning(w)
            for c in conflict_warnings:
                st.info(c)

    chunks = msg.get("retrieved_chunks") or []
    meta = msg.get("telemetry") or {}
    if chunks or meta.get("rewritten_query"):
        with st.expander("Evidence & Telemetry", expanded=False):
            if meta.get("rewritten_query") and meta.get("rewritten_query") != meta.get("original_query"):
                st.caption(f"**Rewritten follow-up query:** {meta['rewritten_query']}")
            t_parts = []
            if meta.get("gate_reason"):
                t_parts.append(f"Gate: `{meta['gate_reason']}`")
            if meta.get("total_latency_ms") is not None:
                t_parts.append(f"Latency: `{meta['total_latency_ms']:.0f} ms`")
            if meta.get("total_tokens"):
                t_parts.append(f"Tokens: `{meta['total_tokens']}`")
            if meta.get("model_name"):
                t_parts.append(f"Model: `{meta['model_name']}`")
            if t_parts:
                st.caption(" · ".join(t_parts))
            for ch in chunks:
                st.markdown(
                    f"- `{ch['source']}` · **{ch['section_id']}** · p. {ch['page_label']} "
                    f"(`{ch['retrieval_source']}`"
                    + (f", dense={ch['dense_score']:.3f}" if ch.get("dense_score") is not None else "")
                    + (f", bm25={ch['bm25_score']:.2f}" if ch.get("bm25_score") is not None else "")
                    + ")"
                )


def _response_to_message(resp: RagResponse, api_key: str) -> dict[str, Any]:
    if resp.status == "error":
        return {
            "role": "assistant",
            "status": "error",
            "content": format_friendly_error(resp.answer, api_key=api_key),
        }

    dq_warnings, conflict_warnings = extract_warnings(resp)
    compact_chunks = []
    for ch in resp.retrieved_chunks:
        m = ch.metadata
        p_s = m.get("page_number", 1)
        p_e = m.get("page_end", p_s)
        compact_chunks.append(
            {
                "source": m.get("source", "unknown"),
                "section_id": m.get("section_id", "unknown"),
                "page_label": f"{p_s}" if p_s == p_e else f"{p_s}-{p_e}",
                "retrieval_source": ch.retrieval_source,
                "dense_score": ch.dense_score,
                "bm25_score": ch.bm25_score,
            }
        )

    return {
        "role": "assistant",
        "status": resp.status,
        "content": resp.answer,
        "citations": format_citation_rows(resp),
        "data_quality_warnings": dq_warnings,
        "conflict_warnings": conflict_warnings,
        "retrieved_chunks": compact_chunks,
        "telemetry": {
            "original_query": resp.query,
            "rewritten_query": resp.rewritten_query,
            "gate_reason": resp.gate_reason,
            "model_name": resp.model_name,
            "total_latency_ms": resp.total_latency_ms,
            "total_tokens": resp.prompt_tokens + resp.completion_tokens,
        },
    }


def _reset_conversation() -> None:
    st.session_state["messages"] = []
    st.session_state["pending_query"] = None


# ---------------------------------------------------------------------------
# Main UI
# ---------------------------------------------------------------------------
def main() -> None:
    settings = get_settings()

    if "messages" not in st.session_state:
        st.session_state["messages"] = []
    if "pending_query" not in st.session_state:
        st.session_state["pending_query"] = None

    # Sidebar controls
    with st.sidebar:
        st.markdown("### FinBase Support")
        st.caption(f"Model: `{settings.groq_model}`  \nEmbeddings: `{settings.embedding_model}`")
        if st.button("Reset Conversation", use_container_width=True, key="reset_btn"):
            _reset_conversation()
            st.rerun()

        st.divider()
        st.markdown("#### Quick Sample Questions")
        for idx, (label, q_text) in enumerate(SAMPLE_QUESTIONS):
            if st.button(label, key=f"sample_{idx}", use_container_width=True):
                st.session_state["pending_query"] = q_text

        st.divider()
        st.markdown("#### Covered Policy Categories")
        for doc in DOCUMENT_CATALOG.values():
            st.caption(f"• {doc.short_label} (`{doc.filename}`)")

        st.divider()
        st.caption(
            "Statuses: **ANSWERED** (grounded fact), **EXCLUDED** (explicitly unsupported), "
            "**ABSTAINED** (not in knowledge base)."
        )

    # Hero banner
    st.markdown(
        """
        <div class="fb-hero">
          <h1>FinBase Customer Support Assistant</h1>
          <p>Grounded policy answers with verified PDF citations, exclusion detection,
          data-quality alerts, and conflict transparency across all 6 FinBase product manuals.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not settings.groq_api_key or settings.groq_api_key == "your_groq_api_key_here":
        st.warning(
            "GROQ_API_KEY is not configured. Set it in `.env` (local) or Streamlit Cloud Secrets "
            "to enable live generation."
        )

    # Conversation transcript
    if not st.session_state["messages"]:
        st.info(
            "Ask a question about Fixed Deposits, UPI/Payments, Credit Cards, "
            "Digital Savings Accounts, Personal Loans, or KYC & Security — or pick a sample from the sidebar."
        )

    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            if msg["role"] == "user":
                st.markdown(msg["content"])
            else:
                _render_assistant_message(msg)

    # Accept input from chat box OR sidebar sample button
    typed_query = st.chat_input("Ask a FinBase product, fee, eligibility, or policy question...")
    active_query = typed_query or st.session_state.pop("pending_query", None)

    if active_query and active_query.strip():
        user_q = active_query.strip()
        history = build_history_payload(st.session_state["messages"])

        st.session_state["messages"].append({"role": "user", "content": user_q})
        with st.chat_message("user"):
            st.markdown(user_q)

        with st.chat_message("assistant"):
            with st.spinner("Searching FinBase policies and verifying citations..."):
                try:
                    pipeline = get_pipeline()
                    resp = pipeline.ask(user_q, history=history)
                    assistant_msg = _response_to_message(resp, api_key=settings.groq_api_key)
                except CorpusLoadError as exc:
                    safe_msg = redact_secrets(str(exc), (os.getenv("HF_TOKEN", ""), settings.groq_api_key))
                    assistant_msg = {
                        "role": "assistant",
                        "status": "error",
                        "content": f"Private knowledge base unavailable: {safe_msg}",
                    }
                except Exception as exc:
                    safe_exc = redact_secrets(str(exc), (os.getenv("HF_TOKEN", ""), settings.groq_api_key))
                    assistant_msg = {
                        "role": "assistant",
                        "status": "error",
                        "content": format_friendly_error(safe_exc, api_key=settings.groq_api_key),
                    }
            _render_assistant_message(assistant_msg)
        st.session_state["messages"].append(assistant_msg)


if __name__ == "__main__":
    main()

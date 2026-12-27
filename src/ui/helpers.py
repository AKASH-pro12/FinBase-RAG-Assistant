"""Pure presentation & formatting helpers for the FinBase Streamlit support app.

Contains zero retrieval, generation, or verification logic — strictly transforms
`RagResponse` outputs from the existing pipeline into clean UI view models and
safe, secret-redacted error banners.
"""

from __future__ import annotations

from typing import Any

from src.generation.llm_client import sanitize_error_message
from src.schemas import RagResponse

STATUS_META: dict[str, dict[str, str]] = {
    "answered": {
        "label": "ANSWERED",
        "bg": "#DCFCE7",
        "fg": "#166534",
        "border": "#86EFAC",
        "desc": "Grounded answer verified against retrieved FinBase policy evidence.",
    },
    "excluded": {
        "label": "EXCLUDED",
        "bg": "#FEF3C7",
        "fg": "#92400E",
        "border": "#FCD34D",
        "desc": "Explicitly listed as unsupported or prohibited in FinBase policy.",
    },
    "abstained": {
        "label": "ABSTAINED",
        "bg": "#E2E8F0",
        "fg": "#334155",
        "border": "#CBD5E1",
        "desc": "Insufficient evidence in the provided FinBase knowledge base.",
    },
    "error": {
        "label": "ERROR",
        "bg": "#FEE2E2",
        "fg": "#991B1B",
        "border": "#FCA5A5",
        "desc": "Service error while generating the response.",
    },
}

SAMPLE_QUESTIONS: list[tuple[str, str]] = [
    ("FD Senior Rate", "What is the FD interest rate for a senior citizen on a 1-year Fixed Deposit, and what is the maximum deposit per booking?"),
    ("UPI Reversal", "When will a failed UPI transaction be automatically reversed and what compensation applies if it is delayed?"),
    ("Luxe Card Fee", "What is the annual fee, waiver spend requirement, and foreign currency markup on the FinBase Luxe Credit Card?"),
    ("Savings Interest", "What interest rate do I earn on a savings account balance of ₹5,00,000, and what is the minimum balance requirement?"),
    ("Loan Eligibility", "What is the minimum CIBIL score, minimum salaried monthly income, and maximum personal loan amount?"),
    ("Video KYC", "What documents and prerequisites are required for Video KYC, and what are the Video KYC operating hours?"),
    ("Exclusion (Crypto)", "Does FinBase offer cryptocurrency trading like Bitcoin or Ethereum?"),
    ("Out-of-Scope (Home Loan)", "What is the interest rate on a 30-year home loan at FinBase?"),
    ("Malformed Fee", "What is the loan cancellation or reversal fee on a FinBase personal loan, including its tax applicability and waiver condition?"),
    ("Conflict (Foreclosure)", "What is the foreclosure charge if I close my personal loan in 18 months, and which policy section covers it?"),
]


def get_status_meta(status: str) -> dict[str, str]:
    """Return display metadata for ANSWERED, EXCLUDED, ABSTAINED, or ERROR statuses."""
    return STATUS_META.get((status or "").strip().lower(), STATUS_META["error"])


def format_citation_rows(resp: RagResponse) -> list[dict[str, Any]]:
    """Convert validated CitationRef items into clean table/chip rows for UI display."""
    rows: list[dict[str, Any]] = []
    for c in resp.citations:
        page_label = f"p. {c.page_start}" if c.page_start == c.page_end else f"p. {c.page_start}-{c.page_end}"
        rows.append(
            {
                "source": c.source,
                "section": c.section,
                "page": page_label,
                "valid": c.valid,
                "reason": c.reason,
            }
        )
    return rows


def extract_warnings(resp: RagResponse) -> tuple[list[str], list[str]]:
    """Return (data_quality_warnings, conflict_warnings) from a RagResponse verification report."""
    ver = resp.verification
    if ver is None:
        return [], []
    data_quality = list(ver.malformed_value_alerts or [])
    for note in ver.notes or []:
        if "bleed" in note.lower() and note not in data_quality:
            data_quality.append(note)
    conflicts = list(ver.conflict_alerts or [])
    return data_quality, conflicts


def format_friendly_error(message: str, api_key: str = "") -> str:
    """Produce a clear, user-friendly, secret-redacted error message for UI display."""
    safe = sanitize_error_message(message, api_key=api_key)
    low = safe.lower()
    if "429" in safe or "rate_limit_exceeded" in low or "rate limit" in low:
        return (
            "The Groq API rate or daily request quota has been reached for the configured model. "
            "Please wait for the quota window to reset and try again.\n\n"
            f"Details: {safe}"
        )
    if "groq_api_key is not configured" in low:
        return (
            "GROQ_API_KEY is not configured. Add it to your local `.env` file or "
            "Streamlit Cloud Secrets before asking a question."
        )
    if "timeout" in low or "timed out" in low:
        return (
            "The language-model request timed out. Please retry your question in a moment.\n\n"
            f"Details: {safe}"
        )
    return safe


def build_history_payload(messages: list[dict[str, Any]], max_turns: int = 3) -> list[dict[str, str]]:
    """Extract clean {role, content} pairs from session messages for pipeline follow-up rewriting."""
    clean: list[dict[str, str]] = []
    for msg in messages:
        role = msg.get("role", "")
        content = str(msg.get("content", "")).strip()
        if role in ("user", "assistant") and content and msg.get("status") != "error":
            clean.append({"role": role, "content": content})
    return clean[-(max_turns * 2) :]

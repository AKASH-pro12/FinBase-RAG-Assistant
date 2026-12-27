"""Unit tests for conservative currency normalization, markdown cleanup, and anomaly flagging."""

from __future__ import annotations

from src.ingestion.cleaner import clean_text, normalize_currency_symbols, strip_markdown_artifacts


def test_normalizes_square_glyph_before_currency_amounts() -> None:
    raw = "Minimum deposit of \u25a01,000 up to \u25a050,00,000 per booking; compensates \u25a0100 per day."
    out, count = normalize_currency_symbols(raw)
    assert count == 3
    assert out == "Minimum deposit of ₹1,000 up to ₹50,00,000 per booking; compensates ₹100 per day."


def test_does_not_modify_non_currency_codes_or_letters() -> None:
    raw = "In 2026, U69 timeout after T+2 days, Form 15H, I2C, n1_code, and Section 2 apply."
    res = clean_text(raw, source="test.pdf", page=1)
    assert res.text == raw
    assert res.normalized_rupee_count == 0
    assert res.remaining_square_count == 0
    assert res.anomalies == []


def test_does_not_normalize_square_without_currency_context() -> None:
    raw = "Reference marker \u25a01 on internal chart."
    res = clean_text(raw, source="test.pdf", page=1)
    assert "\u25a01" in res.text
    assert res.normalized_rupee_count == 0
    assert res.remaining_square_count == 1
    assert any(a.code == "unnormalized_glyph" for a in res.anomalies)


def test_flags_malformed_currency_values_without_guessing() -> None:
    raw = "Contactless Tap daily limit \u25a05,00,0 and Loan Cancellation Fee \u25a01,00,0 + GST."
    res = clean_text(raw, source="sample_test.pdf", page=8)
    assert "₹5,00,0" in res.text
    assert "₹1,00,0" in res.text
    assert "₹5,000" not in res.text
    assert "₹1,000" not in res.text
    flagged = {a.value for a in res.anomalies if a.code == "malformed_currency_format"}
    assert flagged == {"₹5,00,0", "₹1,00,0"}


def test_strips_markdown_artifacts_preserving_text() -> None:
    raw = "[Section 1: Overview](#section-1) — **0.50% p.a.** via `support@finbase.com`."
    cleaned, removed = strip_markdown_artifacts(raw)
    assert removed == 3
    assert cleaned == "Section 1: Overview — 0.50% p.a. via support@finbase.com."


def test_embedded_alphanumeric_square_not_converted() -> None:
    raw = "Code ABC\u25a0100 stays untouched."
    res = clean_text(raw, source="test.pdf", page=1)
    assert "ABC\u25a0100" in res.text
    assert res.normalized_rupee_count == 0

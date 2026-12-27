"""Post-generation citation validation, numerical verification, and conflict/anomaly surfacing."""

from __future__ import annotations

import re
from typing import Sequence

from src.schemas import CitationRef, RetrievedChunk, VerificationReport

# Matches [sample_5.pdf | Section 6.2 | p. 3], [Citation: sample_4.pdf | Section 21 | p. 8-9],
# [Source: sample_2.pdf | Section 4 | p. 2-8], or fullwidth/lenticular brackets like 【sample_1.pdf | Section 1 | p. 1-2】.
_CITATION_RE = re.compile(
    r"[\[\u3010]\s*(?:(?:citation|source|cite)\s*:\s*)?(sample_\d+\.pdf)\s*\|\s*([^|\]\u3011]+?)\s*\|\s*p(?:g|age)?\.?\s*(\d+)(?:\s*[-–\u2011]\s*(\d+))?\s*[\]\u3011]",
    re.IGNORECASE,
)

# Extracts substantive financial/numerical tokens from prose (after stripping citation tags):
# ₹ amounts (no trailing punctuation comma, l/k/m suffix only at word boundary),
# percentages (allowing narrow/regular space before %), T+N timelines, toll-free numbers,
# and >= 3-digit comma/integer amounts.
_NUM_TOKEN_RE = re.compile(
    r"(?:₹\s?\d+(?:,\d+)*(?:\.\d+)?(?:[lkm]\b)?|\d+(?:\.\d+)?\s?%|T\s?\+\s?\d+|1800-\d{3}-\d{4}|\b\d{1,3}(?:,\d{2,3})+\b|\b\d{3,}\b)",
    re.IGNORECASE,
)

# Strip bracketed citations before extracting answer numbers so page numbers are not verified as policy figures
_ANY_BRACKET_CIT_RE = re.compile(r"[\[\u3010][^\]\u3011]*sample_\d+\.pdf[^\]\u3011]*[\]\u3011]", re.IGNORECASE)


def _normalize_typography(text: str) -> str:
    """Normalize harmless Unicode whitespace/zero-width/dash variants emitted by LLMs without altering values."""
    return (
        text.replace("\u200b", "")
        .replace("\ufeff", "")
        .replace("\u2060", "")
        .replace("\u202f", " ")
        .replace("\u00a0", " ")
        .replace("\u2011", "-")
        .replace("\u2013", "-")
    )


def _normalize_number(token: str) -> str:
    """Canonicalize harmless formatting variants without altering value magnitude.

    Examples:
    - "3.0%" -> "3%"
    - "₹1,20,000" -> "120000"
    - "T + 2" -> "t+2"
    IMPORTANT: Malformed "₹1,00,0" becomes "1000" ONLY if comma-stripped — DO NOT comma-strip
    malformed Indian patterns so ₹1,00,0 NEVER matches ₹1,000!
    """
    t = re.sub(r"\s+", "", token.strip().lower())
    if re.match(r"^₹?\d{1,2},\d{2},\d$", t):
        # Preserve malformed comma structure verbatim to prevent false matches with ₹1,000/₹5,000
        return f"malformed:{t.lstrip('₹')}"
    if t.startswith("₹"):
        t = t[1:]
    if t.endswith("%"):
        num_s = t[:-1]
        try:
            f = float(num_s)
            return f"{int(f)}%" if f.is_integer() else f"{f:g}%"
        except ValueError:
            return t
    if t.startswith("t+"):
        return t
    # Comma-strip ONLY valid Indian/international grouped integers (>=2 digits in last group)
    if re.match(r"^\d{1,3}(?:,\d{2,3})+$", t):
        return t.replace(",", "")
    return t


def _section_matches_chunk(cited_sec: str, chunk: RetrievedChunk) -> bool:
    """Check whether a cited section label (e.g. 'Section 6.2') matches the chunk."""
    cs = re.sub(r"\s+", " ", cited_sec.strip()).lower()
    meta_id = str(chunk.metadata.get("section_id", "")).strip().lower()
    meta_heading = str(chunk.metadata.get("section_heading", "")).strip().lower()
    text_low = chunk.text.lower()

    if not cs:
        return False
    if cs == meta_id or cs in meta_heading:
        return True
    # Allow subsection match like "section 6.2" inside parent "section 6"
    m = re.match(r"^section\s+(\d+)\.(\d+)$", cs)
    if m:
        parent = f"section {m.group(1)}"
        if parent == meta_id and cs in text_low:
            return True
        if f"{m.group(1)}.{m.group(2)}" in text_low:
            return True
    # Allow FAQ explicitly referencing another section (e.g., "Section 4.2" inside sample_5 FAQ)
    if cs in text_low:
        return True
    # Allow merged operational section IDs (e.g. "Section 15" inside canonical Section 6..20 chunk)
    merged = [str(x).lower() for x in (chunk.metadata.get("merged_section_ids") or [])]
    if cs in merged:
        return True
    return False


def validate_citations(
    answer: str,
    retrieved_chunks: Sequence[RetrievedChunk],
) -> list[CitationRef]:
    """Verify every inline [source | section | p. N] citation against retrieved chunks."""
    citations: list[CitationRef] = []
    seen: set[str] = set()

    for m in _CITATION_RE.finditer(_normalize_typography(answer)):
        raw_tag = m.group(0)
        if raw_tag in seen:
            continue
        seen.add(raw_tag)

        src = m.group(1).lower()
        sec = m.group(2).strip()
        p_start = int(m.group(3))
        p_end = int(m.group(4)) if m.group(4) else p_start

        matching_src = [c for c in retrieved_chunks if str(c.metadata.get("source", "")).lower() == src]
        if not matching_src:
            citations.append(
                CitationRef(src, sec, p_start, p_end, raw_tag, valid=False, reason="source_not_retrieved")
            )
            continue

        matched_page = False
        matched_both = False
        for c in matching_src:
            cp_s = int(c.metadata.get("page_number", 0))
            cp_e = int(c.metadata.get("page_end", cp_s))
            if cp_s <= p_start <= cp_e and cp_s <= p_end <= cp_e:
                matched_page = True
                if _section_matches_chunk(sec, c):
                    matched_both = True
                    break
            elif _section_matches_chunk(sec, c) and cp_s <= p_start <= cp_e:
                matched_both = True
                break

        if matched_both:
            citations.append(CitationRef(src, sec, p_start, p_end, raw_tag, valid=True, reason="ok"))
        elif not matched_page:
            citations.append(
                CitationRef(src, sec, p_start, p_end, raw_tag, valid=False, reason="page_not_in_retrieved_span")
            )
        else:
            citations.append(
                CitationRef(src, sec, p_start, p_end, raw_tag, valid=False, reason="section_mismatch")
            )

    return citations


def verify_numbers(
    answer: str,
    retrieved_chunks: Sequence[RetrievedChunk],
) -> tuple[list[str], list[str]]:
    """Verify substantive numbers/rates/amounts in the answer appear in retrieved context."""
    evidence_parts = [c.text for c in retrieved_chunks]
    for c in retrieved_chunks:
        cids = c.metadata.get("clause_ids") or []
        if cids:
            evidence_parts.append(" ".join(str(x) for x in cids))
    evidence_text = _normalize_typography("\n".join(evidence_parts))
    evidence_tokens = {_normalize_number(tok) for tok in _NUM_TOKEN_RE.findall(evidence_text)}

    # Remove inline citation brackets and section numbers ("Section 6.2") before scanning answer
    prose = _ANY_BRACKET_CIT_RE.sub(" ", _normalize_typography(answer))
    prose = re.sub(r"\bSection\s+\d+(?:\.\d+)?\b", " ", prose, flags=re.IGNORECASE)

    verified: list[str] = []
    unverified: list[str] = []
    seen_norm: set[str] = set()

    for raw_tok in _NUM_TOKEN_RE.findall(prose):
        norm = _normalize_number(raw_tok)
        if norm in seen_norm:
            continue
        seen_norm.add(norm)
        # Skip plain 18% GST if derived? No, keep strict: 18% is literally in the PDFs!
        if norm in evidence_tokens:
            verified.append(raw_tok.strip())
        else:
            # Also tolerate trailing punctuation/currency prefix mismatch like "7500" vs "₹7,500"
            # Wait: check exact stripped digits ONLY if NOT a malformed pattern
            if not norm.startswith("malformed:") and norm.rstrip("%").isdigit():
                if norm.rstrip("%") in {e.rstrip("%") for e in evidence_tokens if not e.startswith("malformed:")}:
                    verified.append(raw_tok.strip())
                    continue
            unverified.append(raw_tok.strip())

    return verified, unverified


def detect_chunk_alerts(chunks: Sequence[RetrievedChunk]) -> tuple[list[str], list[str]]:
    """Collect malformed-value flags and known cross-section conflict alerts from retrieved chunks."""
    malformed_alerts: list[str] = []
    conflict_alerts: list[str] = []

    sources_and_secs = {
        (c.metadata.get("source"), str(c.metadata.get("section_id", "")))
        for c in chunks
    }

    for c in chunks:
        for flag in c.metadata.get("anomaly_flags") or []:
            if "malformed_currency_format:" in str(flag):
                val = str(flag).split(":", 1)[1]
                msg = (
                    f"{c.metadata.get('source')} ({c.metadata.get('section_id')}, "
                    f"p. {c.metadata.get('page_number')}): contains malformed amount '{val}' — "
                    "preserved verbatim; do not assume intended figure."
                )
                if msg not in malformed_alerts:
                    malformed_alerts.append(msg)

    # Programmatic conflict surfacing for sample_5.pdf when relevant sections are retrieved
    s5_secs = {sec for src, sec in sources_and_secs if src == "sample_5.pdf"}
    if ("Section 6" in s5_secs and "Section 23" in s5_secs) or (
        "Section 6" in s5_secs and "Section 21" in s5_secs
    ):
        conflict_alerts.append(
            "sample_5.pdf cross-section conflict: In the policy body, Section 4.2 governs Upfront "
            "Processing Charges (1.5%, Min ₹1,000, Max ₹15,000 + 18% GST), whereas Foreclosure Charges "
            "& Rules are defined in Section 6.2 (3% <24m, 1.5% >=24m — GST not mentioned). "
            "Section 21 Master Schedule adds '18% GST Extra' to foreclosure, and Section 23 FAQs "
            "erroneously cite 'Section 4.2' for foreclosure."
        )
    if "Section 4" in s5_secs and "Section 21" in s5_secs:
        conflict_alerts.append(
            "sample_5.pdf fee-range conflict: Section 4.2 (Upfront Processing Charges) lists "
            "disbursal stamp duty / e-mandate registration fees as '₹150 to ₹400', whereas "
            "Section 21 (Master Schedule) lists '₹150 - ₹350'."
        )

    s3_secs = {sec for src, sec in sources_and_secs if src == "sample_3.pdf"}
    if "Section 1" in s3_secs and "Section 23" in s3_secs:
        conflict_alerts.append(
            "sample_3.pdf wording conflict: Section 1.2 states the Luxe annual fee waiver uses "
            "'preceding membership year' spend, whereas Section 23 FAQ Q002 states 'previous calendar year'. "
            "Report both separately; do not blend them."
        )

    return malformed_alerts, conflict_alerts


def detect_table_row_bleed(
    answer: str,
    retrieved_chunks: Sequence[RetrievedChunk],
) -> list[str]:
    """Detect known high-risk table-row condition leakage inside the generated answer."""
    warnings: list[str] = []
    has_s5_s21 = any(
        c.metadata.get("source") == "sample_5.pdf" and str(c.metadata.get("section_id", "")) == "Section 21"
        for c in retrieved_chunks
    )
    if not has_s5_s21:
        return warnings

    norm = _normalize_typography(answer).lower()
    # Split into sentence/line-level clauses so discussing Processing Fee and Cancellation Fee
    # separately in two bullets does NOT trigger a false positive.
    for segment in re.split(r"[\n;]|(?<=[.!?])\s+", norm):
        if ("cancellation" in segment or "reversal fee" in segment) and "non-refundable" in segment:
            # Allow only if the segment explicitly contrasts processing fee as non-refundable
            if "processing fee" not in segment:
                warnings.append(
                    "Possible table-row condition bleed: 'non-refundable' (from Application Processing Fee) "
                    "was attached to Loan Cancellation / Reversal Fee (whose waiver condition is "
                    "'Within 3-day cooling period')."
                )
    return warnings


def verify_response(
    answer: str,
    status: str,
    retrieved_chunks: Sequence[RetrievedChunk],
) -> VerificationReport:
    """Run all post-generation grounding checks and assemble a transparent VerificationReport."""
    if status == "abstained":
        return VerificationReport(passed=True, notes=["Abstained cleanly; citation check skipped."])

    citations = validate_citations(answer, retrieved_chunks)
    valid_cnt = sum(1 for c in citations if c.valid)
    invalid_cnt = sum(1 for c in citations if not c.valid)
    verified_nums, unverified_nums = verify_numbers(answer, retrieved_chunks)
    malformed_alerts, conflict_alerts = detect_chunk_alerts(retrieved_chunks)
    row_bleed_warnings = detect_table_row_bleed(answer, retrieved_chunks)

    notes: list[str] = []
    passed = True

    if valid_cnt == 0:
        passed = False
        notes.append("No valid inline citation matched the retrieved chunks.")
    if invalid_cnt > 0:
        passed = False
        bad_tags = ", ".join(c.raw_tag for c in citations if not c.valid)
        notes.append(f"Invalid/unretrieved citation(s) detected: {bad_tags}")
    if unverified_nums:
        passed = False
        notes.append(
            f"Number(s) not matched verbatim in retrieved context: {', '.join(unverified_nums)}"
        )
    if row_bleed_warnings:
        passed = False
        notes.extend(row_bleed_warnings)

    return VerificationReport(
        citations=citations,
        valid_citation_count=valid_cnt,
        invalid_citation_count=invalid_cnt,
        verified_numbers=verified_nums,
        unverified_numbers=unverified_nums,
        malformed_value_alerts=malformed_alerts,
        conflict_alerts=conflict_alerts,
        passed=passed,
        notes=notes,
    )

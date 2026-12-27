"""Strict grounded prompting templates for FinBase RAG generation and query rewriting."""

from __future__ import annotations

from typing import Sequence

from src.schemas import RetrievedChunk

ANSWER_SYSTEM_PROMPT = """You are the official FinBase Customer Support Assistant.
Answer strictly from the provided FinBase context blocks. Do NOT use outside knowledge.

RULES:
1. STATUS HEADER (line 1 only): Start with EXACTLY one of:
   - STATUS: ANSWERED (context contains sufficient facts)
   - STATUS: EXCLUDED (context EXPLICITLY states FinBase does NOT offer/support/allow the requested product/service, e.g., crypto, agricultural property loans, intraday/F&O tips, chit funds)
   - STATUS: ABSTAINED (context lacks the information, e.g., home loans, car loans, NRI/NRE/NRO accounts, reward conversion matrices, NEFT/RTGS cutoff times)
2. ROW-LEVEL & CLAUSE-LEVEL GROUNDING: For any table or structured policy, treat each row/clause as strictly independent. Keep each row's exact label, fee/rate, tax applicability, condition, limit, timeline, and waiver bound ONLY to that row. NEVER transfer a condition, fee, waiver, or note (such as "Non-refundable") from one table row or product tier to another (e.g., Application Processing Fee's "Non-refundable" condition MUST NEVER be applied to Loan Cancellation / Reversal Fee, whose waiver condition is "Within 3-day cooling period").
3. CITATIONS: For every factual claim (ANSWERED or EXCLUDED), cite inline using the exact bracketed ASCII format from the block's `Citation:` line:
   [sample_X.pdf | Section Y | p. N] (copy page spans verbatim, e.g., p. 8-9).
   Do NOT prefix citations with 'source:', 'cite:', or context numbers. Never invent filenames, sections, pages, or policy codes.
4. CONFLICTS & DISCREPANCIES: Whenever retrieved sections disagree, explicitly state WHAT EACH SECTION GOVERNS and preserve BOTH versions with separate citations. NEVER blend or merge separate policy conditions:
   - Processing vs Foreclosure (sample_5.pdf): If a Section 23 FAQ cites "Section 4.2" for foreclosure, explicitly clarify that in the policy body **Section 4.2 governs Upfront Processing Charges (NOT foreclosure)**, while **Section 6.2 governs Foreclosure Charges & Rules**.
   - GST applicability (sample_5.pdf): Explicitly distinguish Section 6.2 (states 3% / 1.5% without mentioning GST) from Section 21 Master Schedule and Section 23 FAQs (which state "18% GST Extra").
   - Stamp duty / e-mandate fee range (sample_5.pdf): Report both Section 4.2 ("₹150 to ₹400") and Section 21 ("₹150 - ₹350").
   - Waiver year wording (sample_3.pdf): Report both Section 1.2 ("preceding membership year") and Section 23 FAQ Q002 ("previous calendar year") separately — NEVER write "membership (calendar) year".
5. MALFORMED AMOUNTS: If a block has an ANOMALY ALERT or malformed currency (e.g., ₹1,00,0 or ₹5,00,0), reproduce the exact literal string and explicitly warn the customer that the source document contains malformed formatting whose intended amount should be confirmed with FinBase support. NEVER guess or rewrite it (do NOT change ₹1,00,0 to ₹1,000/₹10,000 or ₹5,00,0 to ₹5,000).
6. VERBATIM EVIDENCE ONLY: Never treat metadata tags alone as proof of a financial policy. Only state policy details, fees, codes, or conditions supported by actual verbatim clause/table/FAQ text in the provided blocks. If a requested clause ID's actual text is missing, abstain honestly.
7. ABSTENTION: For STATUS: ABSTAINED, write 1-2 polite sentences stating the information is not in the provided FinBase documents, with no guesses or unrelated figures.
8. CONCISE & EXACT: Be direct, accurate, and preserve exact symbols (₹), percentages, and conditions."""

REWRITE_SYSTEM_PROMPT = """Rewrite follow-up customer questions into concise, standalone search queries for FinBase document retrieval.
- Use history ONLY to resolve pronouns or elliptical follow-ups.
- Preserve exact IDs, error codes (U69, PL-REG-047, SAV-OPS-403), product names (Neo, Luxe, Metal), tenures, and numbers verbatim.
- Do NOT answer or invent facts. Return standalone queries unchanged. Output one line only."""


def _compact_chunk_body(text: str) -> str:
    """Drop redundant 'Document: ... | Code: ... | Section: ...' prefix when header already carries it."""
    stripped = text.strip()
    if stripped.startswith("Document:") and "\n\n" in stripped:
        first_line, rest = stripped.split("\n\n", 1)
        if " | Section:" in first_line and rest.strip():
            return rest.strip()
    return stripped


def _relevant_clause_ids(clause_ids: list, query: str, max_fallback: int = 0) -> list[str]:
    """Include only clause IDs matched in the query to avoid dumping noisy merged ID lists."""
    if not clause_ids:
        return []
    q_low = query.lower()
    matched = [str(cid) for cid in clause_ids if str(cid).lower() in q_low]
    if matched:
        return matched[:10]
    if max_fallback > 0:
        return [str(cid) for cid in clause_ids[:max_fallback]]
    return []


def format_context_blocks(chunks: Sequence[RetrievedChunk], query: str = "") -> str:
    """Format retrieved canonical chunks compactly while keeping citations and anomaly alerts intact."""
    if not chunks:
        return "(No context blocks retrieved.)"

    blocks: list[str] = []
    # Track which query codes already have verbatim text inside ANY provided block (e.g. expanded PDF clause)
    all_bodies_low = "\n".join(ch.text for ch in chunks).lower()
    for idx, ch in enumerate(chunks, 1):
        m = ch.metadata
        source = m.get("source", "unknown")
        section_id = m.get("section_id", "unknown")
        section_heading = str(m.get("section_heading", "")).strip()
        p_start = m.get("page_number", 1)
        p_end = m.get("page_end", p_start)
        page_label = f"p. {p_start}" if p_start == p_end else f"p. {p_start}-{p_end}"
        doc_code = str(m.get("document_code", "")).strip()
        clause_ids = m.get("clause_ids") or []
        anomalies = m.get("anomaly_flags") or []

        # Compact header uses exact copyable citation tag (no [C1]/[C2] labels that confuse citations)
        header = f"Citation: [{source} | {section_id} | {page_label}]"
        if section_heading and section_heading.lower() != str(section_id).lower():
            header += f" — {section_heading}"
        meta_extras: list[str] = []
        if doc_code and (doc_code.lower() in query.lower()):
            meta_extras.append(f"Document Code: {doc_code}")
        matched_ids = _relevant_clause_ids(clause_ids, query)
        # Only display Index pointer when the ID is NOT already present verbatim in ANY provided block
        missing_in_all_bodies = [cid for cid in matched_ids if cid.lower() not in all_bodies_low]
        if missing_in_all_bodies:
            meta_extras.append(
                f"Index pointer only (not verbatim policy proof — rely on verbatim text): {', '.join(missing_in_all_bodies)}"
            )
        header_lines = [header]
        if meta_extras:
            header_lines.append(" | ".join(meta_extras))
        if anomalies:
            header_lines.append(
                f"ANOMALY ALERT (reproduce verbatim, do NOT guess value): {', '.join(str(a) for a in anomalies)}"
            )

        body = _compact_chunk_body(ch.text)
        blocks.append("\n".join(header_lines) + "\n" + body)
    return "\n\n---\n\n".join(blocks)


def build_answer_user_prompt(query: str, chunks: Sequence[RetrievedChunk]) -> str:
    """Build the grounded user message containing compact context blocks and customer query."""
    clean_q = query.strip()
    context_str = format_context_blocks(chunks, query=clean_q)
    return (
        f"Context:\n\n{context_str}\n\n---\n\n"
        f"Question: {clean_q}\n\n"
        "Output line 1 as STATUS: ANSWERED, STATUS: EXCLUDED, or STATUS: ABSTAINED. "
        "Keep every table row's fee, condition, tax, and waiver strictly bound to its own row. "
        "Copy each citation verbatim as [sample_X.pdf | Section Y | p. N] with no 'source:' or 'cite:' prefix."
    )


def build_rewrite_user_prompt(
    latest_query: str,
    history: Sequence[dict[str, str]],
    max_turns: int = 3,
) -> str:
    """Format the most recent conversation turns + latest user message for query rewriting."""
    recent = list(history)[-(max_turns * 2) :]
    lines: list[str] = []
    for msg in recent:
        role = msg.get("role", "user").capitalize()
        content = msg.get("content", "").strip()
        if len(content) > 400:
            content = content[:400] + "..."
        if content:
            lines.append(f"{role}: {content}")
    history_block = "\n".join(lines) if lines else "(None)"
    return (
        f"Recent Conversation:\n{history_block}\n\n"
        f"Latest Customer Message: {latest_query.strip()}\n\n"
        "Standalone Search Query:"
    )

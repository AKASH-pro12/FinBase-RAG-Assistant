"""Naive baseline chunker and deduplicated canonical section/table/FAQ chunker.

Both chunkers emit `ChunkRecord` objects with consistent metadata keys so Phase 2–4
can index and benchmark them apples-to-apples.
"""

from __future__ import annotations

import hashlib
import re
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.ingestion.cleaner import clean_text
from src.schemas import ChunkRecord, ExtractedDocument

# Strict heading anchor (requires colon) so wrapped FAQ text like "Section 2.2. [...]"
# is never misclassified as a new section heading.
_SECTION_HEADING_RE = re.compile(
    r"^(Section\s+((?:[A-Z]{2,5}-EXT-\d+)|\d+)\s*:\s*.+)$"
)
_SUBSECTION_RE = re.compile(r"^(\d+\.\d+\s+[A-Z].+|Section\s+\d+\.\d+\s*:.*)$")
_FAQ_ITEM_RE = re.compile(r"^(Q(\d{3})\s*:\s*.+)$")

# Pattern to extract explicit clause / standard / rule / error / metric codes for metadata preservation
_CLAUSE_ID_RE = re.compile(
    r"\b(?:"
    r"FB-[A-Z]{2,5}(?:-[A-Z]{2,5})?-\d{3,4}(?:-V\d+)?|"
    r"(?:WLTH|PAY|CC|SAV|PL|SEC)-(?:POL|SOP|RULE|REG|ERR|OPS|SEC|AUD|BILL|VAL|REC|LOG|CAT|SEBI|DIR)-\d{2,4}|"
    r"MET-PL-\d{3,4}|"
    r"REG-\d{4}|"
    r"WLT-CAT-\d{2}|"
    r"PL-\d{2}"
    r")\b"
)


@dataclass
class DedupGroupStats:
    """Summary of a canonical deduplication group for ingestion_audit.json."""

    source: str
    content_type: str
    canonical_chunk_id: str
    original_count: int
    collapsed_into: int
    sample_heading: str
    preserved_ids: list[str] = field(default_factory=list)
    pages: list[int] = field(default_factory=list)


@dataclass
class ChunkingResult:
    """Chunks plus structured deduplication stats."""

    chunks: list[ChunkRecord]
    dedup_stats: list[DedupGroupStats] = field(default_factory=list)
    faq_total_parsed: int = 0
    faq_unique_canonical: int = 0
    body_sections_found: dict[str, list[str]] = field(default_factory=dict)


def _extract_clause_ids(text: str) -> list[str]:
    """Return deduplicated, order-preserving policy/clause/table IDs present in text."""
    return list(dict.fromkeys(_CLAUSE_ID_RE.findall(text)))


def _is_table_line(line: str) -> bool:
    s = line.strip()
    return s.startswith("|") and s.endswith("|")


def _split_blocks_preserving_tables(text: str) -> list[tuple[bool, str]]:
    """Split text into alternating (is_table, block_text) tuples so tables stay indivisible."""
    lines = text.splitlines()
    blocks: list[tuple[bool, str]] = []
    buf: list[str] = []
    in_table: bool | None = None

    for ln in lines:
        line_is_tbl = _is_table_line(ln)
        if in_table is None:
            in_table = line_is_tbl
            buf.append(ln)
        elif line_is_tbl == in_table:
            buf.append(ln)
        else:
            block_txt = "\n".join(buf).strip()
            if block_txt:
                blocks.append((in_table, block_txt))
            buf = [ln]
            in_table = line_is_tbl

    if buf:
        block_txt = "\n".join(buf).strip()
        if block_txt:
            blocks.append((bool(in_table), block_txt))
    return blocks


def _split_section_text(
    body_text: str,
    max_chars: int,
    overlap: int,
) -> list[str]:
    """Split an oversized section while keeping Markdown tables completely intact."""
    if len(body_text) <= max_chars:
        return [body_text.strip()] if body_text.strip() else []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=max_chars,
        chunk_overlap=overlap,
        separators=["\n\n", "\n• ", "\n- ", "\n", ". ", " "],
    )

    # First try splitting on subsections
    lines = body_text.splitlines()
    sub_sections: list[str] = []
    cur: list[str] = []
    for ln in lines:
        if cur and _SUBSECTION_RE.match(ln.strip()):
            sub_sections.append("\n".join(cur).strip())
            cur = [ln]
        else:
            cur.append(ln)
    if cur:
        sub_sections.append("\n".join(cur).strip())

    pieces: list[str] = []
    for sub in sub_sections:
        if not sub:
            continue
        if len(sub) <= max_chars:
            pieces.append(sub)
            continue
        # Preserve tables as atomic blocks
        for is_tbl, blk in _split_blocks_preserving_tables(sub):
            if is_tbl or len(blk) <= max_chars:
                pieces.append(blk)
            else:
                pieces.extend(p.strip() for p in splitter.split_text(blk) if p.strip())

    # Merge tiny adjacent non-table pieces when they fit cleanly under max_chars
    merged: list[str] = []
    for p in pieces:
        if not p:
            continue
        if (
            merged
            and not _is_table_line(p.splitlines()[0])
            and not _is_table_line(merged[-1].splitlines()[0])
            and len(merged[-1]) + len(p) + 2 <= max_chars
        ):
            merged[-1] = merged[-1] + "\n\n" + p
        else:
            merged.append(p)
    return merged


def _rebuild_clean_doc_lines(doc: ExtractedDocument) -> list[tuple[int, str, str]]:
    """Rebuild (page_number, raw_line, clean_line) stream excluding duplicate continuation table slices."""
    output: list[tuple[int, str, str]] = []
    pdf_path = None  # We already have structured_text and page.tables with continued_from_prev_page

    for page in doc.pages:
        if page.error:
            continue
        # Remove Markdown slices from continuation tables (their rows are already merged
        # into the parent logical table on `page_start`).
        page_text = page.structured_text
        for tbl in page.tables:
            if tbl.continued_from_prev_page and tbl.markdown:
                page_text = page_text.replace(tbl.markdown, "")

        raw_page_text = page_text
        cleaned = clean_text(page_text, source=doc.source, page=page.page_number)
        raw_lines = raw_page_text.splitlines()
        clean_lines = cleaned.text.splitlines()

        # Keep clean lines for structural parsing; raw text preserved at section/chunk level
        for ln in clean_lines:
            output.append((page.page_number, "", ln))
    return output


def _build_section_raw_text(doc: ExtractedDocument, page_start: int, page_end: int) -> str:
    """Slice original untouched PyMuPDF raw_text spanning [page_start, page_end]."""
    parts = [
        f"[Page {p.page_number}]\n{p.raw_text.strip()}"
        for p in doc.pages
        if page_start <= p.page_number <= page_end and p.raw_text.strip()
    ]
    return "\n\n".join(parts)


def _normalize_for_operational_dedup(heading: str, body: str) -> str:
    """Normalize only incrementing numeric identifiers so true template duplicates hash identically."""
    sig = f"{heading}\n{body}"
    sig = re.sub(r"Section\s+\d+", "Section #", sig)
    sig = re.sub(r"Section\s+[A-Z]{2,5}-EXT-\d+", "Section EXT-#", sig)
    sig = re.sub(r"\b(?:Standards?|Protocol|Clause|Rule|Guidelines?)\s+\d+(?:\.\d+)?", "ITEM #", sig, flags=re.IGNORECASE)
    sig = re.sub(r"(?:Extended Operational Protocol|Standards?|Rules?)\s+\d+", "TITLE #", sig, flags=re.IGNORECASE)
    sig = re.sub(r"\b(FB-[A-Z]+(?:-[A-Z]+)?-)\d+", r"\1###", sig)
    sig = re.sub(r"\b([A-Z]{2,4}-[A-Z]{2,4}-)\d+", r"\1###", sig)
    sig = re.sub(r"\b(REG-)\d+", r"\1###", sig)
    sig = re.sub(r"\s+", " ", sig).strip().lower()
    return hashlib.sha256(sig.encode("utf-8")).hexdigest()


def _normalize_faq_for_dedup(question: str, answer_body: str) -> tuple[str, str]:
    """Return (dedup_hash, clean_question_template) verifying core answer equality."""
    q_template = re.sub(r"\s*\([^)]*\d+\)\s*$", "", question).strip()
    q_template = re.sub(r"^Q\d{3}\s*:\s*", "", q_template).strip()

    # Keep only the core answer text (before repetitive bullet metadata) for equality check
    # AND normalize only incrementing clause/audit/node/tier numbers inside bullet lines.
    ans_norm = answer_body
    ans_norm = re.sub(r"\[Reference[^\]]*Clause\s+[A-Z\-]+\d+\]", "[REF CLAUSE]", ans_norm)
    ans_norm = re.sub(r"\b(?:PL|SAV|WLT|CC|PAY|SEC)-(?:CAT-)?\d{2,4}\b", "CODE-#", ans_norm)
    ans_norm = re.sub(r"\b(?:Risk\s+Level|node)\s+\d+\b", "LEVEL-#", ans_norm, flags=re.IGNORECASE)
    ans_norm = re.sub(r"\b([A-Z]{2,4}-[A-Z]{2,4}-)\d+", r"\1###", ans_norm)
    ans_norm = re.sub(r"\b(code|job|module|script|stream|rule|guidelines?)\s+[A-Z0-9\-]+", r"\1 #", ans_norm, flags=re.IGNORECASE)
    ans_norm = re.sub(r"\s+", " ", ans_norm).strip().lower()

    payload = f"{q_template.lower()}||{ans_norm}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest(), q_template


def _classify_section(section_id: str, heading: str) -> str:
    h_low = heading.lower()
    if "-EXT-" in section_id:
        return "extended_annexure"
    if "faq directory" in h_low:
        return "faq_directory"
    if "exclusion" in h_low or "unsupported" in h_low or "prohibited" in h_low:
        return "exclusion_policy"
    if "master schedule" in h_low or "master auto-reversal" in h_low or "master fixed deposit" in h_low:
        return "master_table"
    return "policy_section"


def _parse_faq_items(
    lines_with_pages: list[tuple[int, str]],
) -> list[dict[str, Any]]:
    """Split Section 23 FAQ lines into individual Q&A records."""
    items: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None

    for page_num, ln in lines_with_pages:
        m = _FAQ_ITEM_RE.match(ln.strip())
        if m:
            if cur:
                items.append(cur)
            cur = {
                "faq_id": f"Q{m.group(2)}",
                "faq_num": int(m.group(2)),
                "question_lines": [m.group(1).strip()],
                "answer_lines": [],
                "pages": [page_num],
                "in_question": True,
            }
        elif cur:
            if page_num not in cur["pages"]:
                cur["pages"].append(page_num)
            stripped = ln.strip()
            if not stripped:
                continue
            # Handle wrapped question lines ending with "(... N)"
            if cur["in_question"] and not stripped.startswith(("Under ", "As per ", "According ", "Yes", "No", "No.", "Salaried", "A minimum", "The ", "FinBase ", "Standard ", "Response ", "•")):
                cur["question_lines"].append(stripped)
            else:
                cur["in_question"] = False
                cur["answer_lines"].append(stripped)

    if cur:
        items.append(cur)

    for item in items:
        item["question"] = " ".join(item["question_lines"]).strip()
        item["answer"] = "\n".join(item["answer_lines"]).strip()
    return items


def _collect_anomalies_in_text(text: str, source: str, page_num: int) -> list[str]:
    """Return compact anomaly summary strings for chunk metadata."""
    res = clean_text(text, source=source, page=page_num)
    return [f"{a.code}:{a.value}" for a in res.anomalies]


def build_naive_chunks(
    docs: list[ExtractedDocument],
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> list[ChunkRecord]:
    """Build baseline naive chunks (flat RecursiveCharacterTextSplitter, no dedup, no table stitching)."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks: list[ChunkRecord] = []

    for doc in docs:
        page_offsets: list[tuple[int, int]] = []
        raw_parts: list[str] = []
        cursor = 0
        for page in doc.pages:
            if page.error:
                continue
            raw_part = page.raw_text.strip()
            page_offsets.append((cursor, page.page_number))
            raw_parts.append(raw_part)
            cursor += len(raw_part) + 2

        full_raw = "\n\n".join(raw_parts)
        cleaned_doc = clean_text(full_raw, source=doc.source, page=1)
        # Note: naive chunks intentionally use untouched PyMuPDF text (no ZapfDingbats fix, no table stitching, no dedup)
        # so the Phase 4 benchmark measures the full impact of our preprocessing + canonical indexing pipeline!
        raw_splits = splitter.split_text(full_raw)
        search_pos = 0
        for idx, split_text in enumerate(raw_splits):
            pos = full_raw.find(split_text[:60], search_pos)
            if pos == -1:
                pos = search_pos
            search_pos = max(search_pos, pos + 1)

            page_num = 1
            for offset, p_num in page_offsets:
                if offset <= pos:
                    page_num = p_num
                else:
                    break

            chunks.append(
                ChunkRecord(
                    chunk_id=f"naive::{doc.source}::c{idx:04d}",
                    text=split_text,
                    raw_text=split_text,
                    metadata={
                        "source": doc.source,
                        "document_code": doc.document_code,
                        "document_title": doc.document_title,
                        "category": doc.category,
                        "page_number": page_num,
                        "page_end": page_num,
                        "section_id": "unknown",
                        "section_heading": "unparsed_flat_stream",
                        "content_type": "naive_chunk",
                        "clause_ids": _extract_clause_ids(split_text),
                        "duplicate_count": 1,
                        "has_table": False,
                        "anomaly_flags": [],
                        "indexing_mode": "naive",
                    },
                )
            )
    return chunks


def build_canonical_chunks(
    docs: list[ExtractedDocument],
    max_chars: int = 1400,
    overlap: int = 150,
) -> ChunkingResult:
    """Build deduplicated, section-aware, table-preserving canonical chunks with full ID metadata."""
    chunks: list[ChunkRecord] = []
    dedup_stats: list[DedupGroupStats] = []
    faq_total_parsed = 0
    faq_unique_canonical = 0
    body_sections_found: dict[str, list[str]] = {}

    for doc in docs:
        # 1) Parse clean page-tagged lines (excluding duplicate continuation table slices)
        stream: list[tuple[int, str]] = []
        for page in doc.pages:
            if page.error:
                continue
            cleaned_page = clean_text(page.structured_text, source=doc.source, page=page.page_number)
            for ln in cleaned_page.text.splitlines():
                stream.append((page.page_number, ln))

        # 2) Segment into body sections (skipping Table of Contents boilerplate)
        sections: list[dict[str, Any]] = []
        cur_sec: dict[str, Any] | None = None
        for page_num, ln in stream:
            m = _SECTION_HEADING_RE.match(ln.strip())
            if m:
                if cur_sec:
                    sections.append(cur_sec)
                sec_heading = m.group(1).strip()
                sec_id = f"Section {m.group(2).strip()}"
                cur_sec = {
                    "section_id": sec_id,
                    "heading": sec_heading,
                    "lines": [],  # list[(page_num, line)]
                    "pages": [page_num],
                }
            elif cur_sec is not None:
                cur_sec["lines"].append((page_num, ln))
                if page_num not in cur_sec["pages"]:
                    cur_sec["pages"].append(page_num)
        if cur_sec:
            sections.append(cur_sec)

        body_sections_found[doc.source] = [s["heading"] for s in sections]

        # 3) Group repeating operational standards & extended annexures by structural hash
        op_groups: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()
        non_faq_sections: list[dict[str, Any]] = []
        faq_sections: list[dict[str, Any]] = []

        for sec in sections:
            ctype = _classify_section(sec["section_id"], sec["heading"])
            sec["content_type"] = ctype
            sec["body_text"] = "\n".join(ln for _, ln in sec["lines"]).strip()
            if ctype == "faq_directory":
                faq_sections.append(sec)
            else:
                non_faq_sections.append(sec)

        # Detect duplicate sections (same normalized template hash appearing >= 2 times)
        hash_counts: dict[str, int] = {}
        for sec in non_faq_sections:
            h = _normalize_for_operational_dedup(sec["heading"], sec["body_text"])
            sec["template_hash"] = h
            hash_counts[h] = hash_counts.get(h, 0) + 1

        emitted_hashes: set[str] = set()
        for sec in non_faq_sections:
            h = sec["template_hash"]
            if hash_counts[h] >= 2:
                op_groups.setdefault(h, []).append(sec)
                if h in emitted_hashes:
                    continue
                emitted_hashes.add(h)
            else:
                op_groups[h] = [sec]

        # 4) Emit canonical chunks for policy sections, tables, exclusions, and deduped standards
        for h, group in op_groups.items():
            rep = group[0]
            is_deduped = len(group) > 1
            ctype = rep["content_type"]
            if is_deduped and ctype == "policy_section":
                ctype = "operational_standard"

            all_pages = sorted({p for g in group for p in g["pages"]})
            all_section_ids = [g["section_id"] for g in group]
            all_headings = [g["heading"] for g in group]
            all_clause_ids: list[str] = []
            for g in group:
                all_clause_ids.extend(_extract_clause_ids(g["heading"] + "\n" + g["body_text"]))
            all_clause_ids = list(dict.fromkeys(all_clause_ids))

            # Collect table page span if a stitched table started inside this section
            page_start = all_pages[0] if all_pages else 1
            page_end = all_pages[-1] if all_pages else page_start
            for tbl in doc.logical_tables:
                if tbl.stitched_page_breaks > 0 and rep["pages"][0] <= tbl.page_start <= rep["pages"][-1]:
                    page_end = max(page_end, tbl.page_end)

            # Build readable body preserving tables intact
            body_pieces = _split_section_text(rep["body_text"], max_chars=max_chars, overlap=overlap)
            raw_slice = _build_section_raw_text(doc, rep["pages"][0], rep["pages"][-1])

            for p_idx, piece in enumerate(body_pieces):
                has_table = any(_is_table_line(ln) for ln in piece.splitlines())
                anomalies = _collect_anomalies_in_text(piece, doc.source, page_start)

                if is_deduped:
                    range_note = (
                        f" (Canonical representative of {len(group)} identical sections: "
                        f"{all_section_ids[0]} to {all_section_ids[-1]})"
                    )
                else:
                    range_note = ""

                header_line = (
                    f"Document: {doc.document_title} | Code: {doc.document_code} | "
                    f"Section: {rep['heading']}{range_note}"
                )
                full_text = f"{header_line}\n\n{piece}"
                sec_slug = re.sub(r"[^a-zA-Z0-9]+", "_", rep["section_id"]).strip("_").lower()
                chunk_id = f"canon::{doc.source}::{sec_slug}::p{p_idx:02d}"

                chunks.append(
                    ChunkRecord(
                        chunk_id=chunk_id,
                        text=full_text,
                        raw_text=raw_slice,
                        metadata={
                            "source": doc.source,
                            "document_code": doc.document_code,
                            "document_title": doc.document_title,
                            "category": doc.category,
                            "page_number": page_start,
                            "page_end": page_end,
                            "section_id": rep["section_id"],
                            "section_heading": rep["heading"],
                            "merged_section_ids": all_section_ids,
                            "merged_section_headings": all_headings,
                            "content_type": ctype,
                            "clause_ids": all_clause_ids,
                            "duplicate_count": len(group),
                            "has_table": has_table,
                            "anomaly_flags": anomalies,
                            "indexing_mode": "canonical",
                        },
                    )
                )

            if is_deduped:
                dedup_stats.append(
                    DedupGroupStats(
                        source=doc.source,
                        content_type=ctype,
                        canonical_chunk_id=f"canon::{doc.source}::{re.sub(r'[^a-zA-Z0-9]+', '_', rep['section_id']).strip('_').lower()}::p00",
                        original_count=len(group),
                        collapsed_into=len(body_pieces),
                        sample_heading=rep["heading"],
                        preserved_ids=all_clause_ids,
                        pages=all_pages,
                    )
                )

        # 5) Parse & canonically deduplicate FAQ directory (Q001–Q100)
        for faq_sec in faq_sections:
            faq_items = _parse_faq_items(faq_sec["lines"])
            faq_total_parsed += len(faq_items)
            faq_groups: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()

            for item in faq_items:
                sig, q_template = _normalize_faq_for_dedup(item["question"], item["answer"])
                item["q_template"] = q_template
                faq_groups.setdefault(sig, []).append(item)

            faq_unique_canonical += len(faq_groups)
            for g_idx, (_, grp) in enumerate(faq_groups.items(), 1):
                rep = grp[0]
                all_faq_ids = [x["faq_id"] for x in grp]
                all_pages = sorted({p for x in grp for p in x["pages"]})
                all_clause_ids = list(
                    dict.fromkeys(cid for x in grp for cid in _extract_clause_ids(x["answer"]))
                )
                anomalies = _collect_anomalies_in_text(
                    rep["question"] + "\n" + rep["answer"], doc.source, all_pages[0]
                )

                # Extract core answer line(s) for clarity while keeping representative metadata lines
                note = (
                    f" (Canonical FAQ deduplicated from {len(grp)} occurrences: "
                    f"{', '.join(all_faq_ids[:4])}{'...' + all_faq_ids[-1] if len(all_faq_ids) > 4 else ''})"
                    if len(grp) > 1
                    else ""
                )
                header_line = (
                    f"Document: {doc.document_title} | Code: {doc.document_code} | "
                    f"Section: {faq_sec['heading']}{note}"
                )
                text_body = f"Question: {rep['q_template']}\nAnswer: {rep['answer']}"
                chunk_id = f"canon::{doc.source}::faq_{g_idx:03d}"

                raw_slice = _build_section_raw_text(doc, rep["pages"][0], rep["pages"][-1])

                chunks.append(
                    ChunkRecord(
                        chunk_id=chunk_id,
                        text=f"{header_line}\n\n{text_body}",
                        raw_text=raw_slice,
                        metadata={
                            "source": doc.source,
                            "document_code": doc.document_code,
                            "document_title": doc.document_title,
                            "category": doc.category,
                            "page_number": all_pages[0],
                            "page_end": all_pages[-1],
                            "section_id": faq_sec["section_id"],
                            "section_heading": faq_sec["heading"],
                            "faq_ids": all_faq_ids,
                            "content_type": "faq_canonical",
                            "clause_ids": all_clause_ids,
                            "duplicate_count": len(grp),
                            "has_table": False,
                            "anomaly_flags": anomalies,
                            "indexing_mode": "canonical",
                        },
                    )
                )

            if faq_items:
                dedup_stats.append(
                    DedupGroupStats(
                        source=doc.source,
                        content_type="faq_canonical",
                        canonical_chunk_id=f"canon::{doc.source}::faq_001..{len(faq_groups):03d}",
                        original_count=len(faq_items),
                        collapsed_into=len(faq_groups),
                        sample_heading=faq_sec["heading"],
                        preserved_ids=list(
                            dict.fromkeys(
                                cid
                                for grp in faq_groups.values()
                                for x in grp
                                for cid in _extract_clause_ids(x["answer"])
                            )
                        ),
                        pages=sorted({p for x in faq_items for p in x["pages"]}),
                    )
                )

    return ChunkingResult(
        chunks=chunks,
        dedup_stats=dedup_stats,
        faq_total_parsed=faq_total_parsed,
        faq_unique_canonical=faq_unique_canonical,
        body_sections_found=body_sections_found,
    )

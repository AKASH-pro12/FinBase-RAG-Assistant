"""Targeted clause-level evidence expansion for merged/deduplicated canonical chunks.

When a user query references an explicit policy clause, standard, error code, or FAQ
identifier (e.g. `FB-WLTH-015`, `PAY-ERR-1804`, `PL-REG-047`) whose ID exists in a
retrieved canonical chunk's metadata (`clause_ids`) but whose verbatim clause/row/FAQ
text was collapsed during Phase 1 deduplication, this module fetches the exact cleaned
supporting text directly from the source PDF using the existing Phase 1 font-aware
extractor (`pdf_extractor.py`) and conservative currency cleaner (`cleaner.py`).

Design guarantees:
- Never treats metadata alone as proof of a financial policy.
- Preserves all Phase 1–3 chunk files and vector/BM25 indexes untouched.
- Only expands codes actually requested in the query and missing from retrieved text.
- Preserves exact source filename, real owning section, real page number, and exact ₹ glyphs.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Sequence

import pdfplumber
import pymupdf

from src.config import DOCUMENT_CATALOG, PROJECT_ROOT, Settings, get_settings
from src.ingestion.cleaner import clean_text
from src.ingestion.pdf_extractor import _extract_pdfplumber_tables, _extract_pymupdf_lines
from src.schemas import RetrievedChunk

# Matches structured FinBase IDs such as FB-WLTH-015, PAY-ERR-1804, PL-REG-047, SAV-OPS-1203, SEC-POL-055
_QUERY_CODE_RE = re.compile(r"\b[A-Z]{2,5}(?:-[A-Z0-9]{2,6}){2,}\b")
_SECTION_HEADING_RE = re.compile(r"^(Section\s+(?:[A-Z]{2,5}-EXT-\d+|\d+))\s*:\s*(.+)$")
_FAQ_ITEM_RE = re.compile(r"^Q\d{3}\s*:")
_DOC_CODE_RE = re.compile(r"Document Code:\s*([A-Z0-9\-]+)")

# Lightweight in-process caches
_EXPANSION_CACHE: dict[tuple[str, str], RetrievedChunk | None] = {}
_INDEX_CACHE: dict[str, tuple[int, dict[str, dict]]] = {}


def _resolve_evidence_index_path(
    settings: Settings,
    explicit_path: Path | None = None,
) -> Path | None:
    """Locate structured clause_evidence_index.json in explicit path, local artifacts, or HF cache."""
    if explicit_path is not None:
        return explicit_path if explicit_path.exists() else None
    candidates = [settings.artifacts_dir / "clause_evidence_index.json"]
    cache_env = (os.getenv("CORPUS_CACHE_DIR") or ".cache/finbase_corpus").strip()
    cache_dir = Path(cache_env) if Path(cache_env).is_absolute() else (PROJECT_ROOT / cache_env)
    candidates.append(cache_dir / "chunks" / "clause_evidence_index.json")
    for p in candidates:
        if p.exists() and p.is_file():
            return p
    return None


def _load_evidence_index(index_path: Path) -> dict[str, dict]:
    """Load and cache `clause_evidence_index.json` entries keyed by uppercase clause_id."""
    key = str(index_path.resolve())
    try:
        mtime_ns = index_path.stat().st_mtime_ns
    except OSError:
        return {}
    cached = _INDEX_CACHE.get(key)
    if cached is not None and cached[0] == mtime_ns:
        return cached[1]
    try:
        payload = json.loads(index_path.read_text(encoding="utf-8"))
        entries = payload.get("entries") or {}
        normalized = {str(k).upper(): v for k, v in entries.items() if isinstance(v, dict)}
        _INDEX_CACHE[key] = (mtime_ns, normalized)
        return normalized
    except Exception:
        return {}


def _entry_to_chunk(entry: dict) -> RetrievedChunk:
    code = str(entry.get("clause_id", "")).upper()
    src = str(entry.get("source_filename", "unknown"))
    page_num = int(entry.get("page_number", 1))
    page_end = int(entry.get("page_end", page_num))
    return RetrievedChunk(
        chunk_id=f"expand::{src}::{code.lower()}::p{page_num}",
        text=str(entry.get("text", "")),
        metadata={
            "source": src,
            "document_code": str(entry.get("document_code", "")),
            "category": str(entry.get("category", "unknown")),
            "section_id": str(entry.get("section_id", "unknown")),
            "section_heading": str(entry.get("section_heading", "")),
            "page_number": page_num,
            "page_end": page_end,
            "content_type": "clause_evidence_expansion",
            "clause_ids": [code],
            "has_table": bool(entry.get("has_table", False)),
            "anomaly_flags": list(entry.get("anomaly_flags") or []),
        },
        retrieval_source="evidence_expansion",
    )


def extract_query_codes(query: str) -> list[str]:
    """Return unique uppercase explicit FinBase identifiers referenced in the query."""
    seen: set[str] = set()
    out: list[str] = []
    for m in _QUERY_CODE_RE.finditer(query.upper()):
        code = m.group(0)
        if code not in seen:
            seen.add(code)
            out.append(code)
    return out


def _clean_line(line: str, source: str, page_num: int) -> tuple[str, list[str]]:
    res = clean_text(line, source=source, page=page_num)
    flags = [f"{a.code}:{a.value}" for a in res.anomalies]
    return res.text, flags


def _find_owning_section_before_page(doc: pymupdf.Document, page_idx_0: int, fallback: str = "Section 23") -> tuple[str, str]:
    """Walk backwards from the matched page to find the nearest `Section X: ...` heading."""
    for pi in range(page_idx_0, -1, -1):
        lines, _ = _extract_pymupdf_lines(doc[pi])
        for _, _, txt in reversed(lines):
            m = _SECTION_HEADING_RE.match(txt.strip())
            if m:
                return m.group(1).strip(), f"{m.group(1).strip()}: {m.group(2).strip()}"
    return fallback, fallback


def _extract_faq_block(lines: list[str], target_idx: int) -> list[str]:
    """Extract the full `Qxxx: ...` item containing `target_idx` up to the next FAQ item."""
    start = target_idx
    while start > 0 and not _FAQ_ITEM_RE.match(lines[start].strip()):
        start -= 1
    end = target_idx + 1
    while end < len(lines) and not _FAQ_ITEM_RE.match(lines[end].strip()):
        # Stop at page footer / next section heading
        if _SECTION_HEADING_RE.match(lines[end].strip()):
            break
        end += 1
    return lines[start:end]


def _extract_section_block(lines: list[str], target_idx: int) -> tuple[str, str, list[str]]:
    """Extract the exact `Section X: ...` heading and bullets containing `target_idx`."""
    start = target_idx
    while start > 0 and not _SECTION_HEADING_RE.match(lines[start].strip()):
        start -= 1
    sec_id, sec_heading = "", ""
    m = _SECTION_HEADING_RE.match(lines[start].strip())
    if m:
        sec_id = m.group(1).strip()
        sec_heading = f"{sec_id}: {m.group(2).strip()}"
    end = start + 1
    while end < len(lines):
        cur = lines[end].strip()
        if end > target_idx and (_SECTION_HEADING_RE.match(cur) or _FAQ_ITEM_RE.match(cur)):
            break
        # Stop before flat table header lines after bullets if we already collected bullets
        if end > target_idx and cur in ("Asset Class", "Protocol ID", "Rule ID", "Standard Code", "Metric Code", "Security Layer"):
            break
        end += 1
    return sec_id, sec_heading, lines[start:end]


def _extract_table_row_snippet(
    pdf_path: Path,
    page_num: int,
    source: str,
    code: str,
) -> tuple[str, list[str]] | None:
    """Use pdfplumber (with ZapfDingbats rupee patching) to extract exact table header + matching row."""
    with pdfplumber.open(pdf_path) as pl:
        pl_page = pl.pages[page_num - 1]
        tables = _extract_pdfplumber_tables(pl_page, source=source, page_number=page_num)
    code_up = code.upper()
    for tbl in tables:
        matched_rows = [r for r in tbl.rows if any(code_up in cell.upper() for cell in r)]
        if not matched_rows:
            continue
        all_flags: list[str] = []
        clean_headers = []
        for h in tbl.headers:
            ch, fl = _clean_line(h, source, page_num)
            clean_headers.append(ch)
            all_flags.extend(fl)
        md_lines = [
            "| " + " | ".join(clean_headers) + " |",
            "| " + " | ".join(["---"] * len(clean_headers)) + " |",
        ]
        for row in matched_rows:
            clean_cells = []
            for cell in row:
                cc, fl = _clean_line(cell, source, page_num)
                clean_cells.append(cc)
                all_flags.extend(fl)
            md_lines.append("| " + " | ".join(clean_cells) + " |")
        return "\n".join(md_lines), sorted(set(all_flags))
    return None


def _build_snippet_from_pdf(pdf_path: Path, source: str, code: str) -> RetrievedChunk | None:
    """Locate `code` in `pdf_path` and build a grounded verbatim RetrievedChunk for that clause."""
    cache_key = (str(pdf_path.resolve()), code.upper())
    if cache_key in _EXPANSION_CACHE:
        cached = _EXPANSION_CACHE[cache_key]
        return None if cached is None else RetrievedChunk(
            chunk_id=cached.chunk_id,
            text=cached.text,
            metadata=dict(cached.metadata),
            retrieval_source=cached.retrieval_source,
        )

    code_up = code.upper()
    meta_cat = DOCUMENT_CATALOG.get(source)
    category = meta_cat.category if meta_cat else "unknown"

    doc = pymupdf.open(pdf_path)
    try:
        doc_code = ""
        p0_lines, _ = _extract_pymupdf_lines(doc[0])
        for _, _, ln in p0_lines:
            dm = _DOC_CODE_RE.search(ln)
            if dm:
                doc_code = dm.group(1).strip()
                break

        found_chunk: RetrievedChunk | None = None
        for p_idx in range(len(doc)):
            page_num = p_idx + 1
            raw_lines, _ = _extract_pymupdf_lines(doc[p_idx])
            texts = [t for _, _, t in raw_lines]
            hit_idxs = [i for i, t in enumerate(texts) if code_up in t.upper()]
            if not hit_idxs:
                continue
            target_idx = hit_idxs[0]

            # 1) Try structured table row extraction first (e.g., PAY-ERR-1804, SAV-OPS-1203)
            tbl_res = _extract_table_row_snippet(pdf_path, page_num, source, code)
            if tbl_res is not None:
                md_table, flags = tbl_res
                sec_id, sec_heading = _find_owning_section_before_page(doc, p_idx)
                # Ensure section heading line comes from same page if heading precedes row
                for i in range(target_idx, -1, -1):
                    sm = _SECTION_HEADING_RE.match(texts[i].strip())
                    if sm:
                        sec_id = sm.group(1).strip()
                        sec_heading = f"{sec_id}: {sm.group(2).strip()}"
                        break
                snippet = f"Exact clause table row containing {code} (from {source}, {sec_id}, p. {page_num}):\n{md_table}"
                found_chunk = RetrievedChunk(
                    chunk_id=f"expand::{source}::{code.lower()}::p{page_num}",
                    text=snippet,
                    metadata={
                        "source": source,
                        "document_code": doc_code,
                        "category": category,
                        "section_id": sec_id,
                        "section_heading": sec_heading,
                        "page_number": page_num,
                        "page_end": page_num,
                        "content_type": "clause_evidence_expansion",
                        "clause_ids": [code],
                        "has_table": True,
                        "anomaly_flags": flags,
                    },
                    retrieval_source="evidence_expansion",
                )
                break

            # 2) Check whether the hit lies inside an FAQ item (`Qxxx: ...`)
            in_faq = any(_FAQ_ITEM_RE.match(texts[i].strip()) for i in range(target_idx, -1, -1))
            if in_faq:
                block = _extract_faq_block(texts, target_idx)
                sec_id, sec_heading = _find_owning_section_before_page(doc, p_idx, fallback="Section 23")
            else:
                sec_id, sec_heading, block = _extract_section_block(texts, target_idx)
                if not sec_id:
                    sec_id, sec_heading = _find_owning_section_before_page(doc, p_idx)

            cleaned_lines: list[str] = []
            flags: list[str] = []
            for ln in block:
                cl, fl = _clean_line(ln, source, page_num)
                if cl:
                    cleaned_lines.append(cl)
                flags.extend(fl)

            snippet = f"Exact verbatim clause containing {code} (from {source}, {sec_id}, p. {page_num}):\n" + "\n".join(cleaned_lines)
            found_chunk = RetrievedChunk(
                chunk_id=f"expand::{source}::{code.lower()}::p{page_num}",
                text=snippet,
                metadata={
                    "source": source,
                    "document_code": doc_code,
                    "category": category,
                    "section_id": sec_id,
                    "section_heading": sec_heading,
                    "page_number": page_num,
                    "page_end": page_num,
                    "content_type": "clause_evidence_expansion",
                    "clause_ids": [code],
                    "has_table": False,
                    "anomaly_flags": sorted(set(flags)),
                },
                retrieval_source="evidence_expansion",
            )
            break

        _EXPANSION_CACHE[cache_key] = found_chunk
        return None if found_chunk is None else RetrievedChunk(
            chunk_id=found_chunk.chunk_id,
            text=found_chunk.text,
            metadata=dict(found_chunk.metadata),
            retrieval_source=found_chunk.retrieval_source,
        )
    finally:
        doc.close()


def expand_missing_clause_evidence(
    query: str,
    retrieved_chunks: Sequence[RetrievedChunk],
    settings: Settings | None = None,
    max_expansions: int = 2,
    evidence_index_path: Path | None = None,
    use_evidence_index: bool = True,
) -> list[RetrievedChunk]:
    """Expand explicit query codes that exist in metadata but are missing from retrieved body text.

    Resolution order:
      1. Structured cleaned `clause_evidence_index.json` (works with zero raw PDFs on cloud deploy).
      2. Local raw PDFs (`settings.raw_pdf_dir`) ONLY when the index lacks the requested clause
         and local PDFs exist on disk.
    Never uses corrupted `naive_chunks.jsonl` as verbatim evidence and never treats metadata
    pointers as proof of a financial policy.
    """
    codes = extract_query_codes(query)
    if not codes or not retrieved_chunks:
        return list(retrieved_chunks)

    cfg = settings or get_settings()
    combined_body_up = "\n".join(c.text for c in retrieved_chunks).upper()
    existing_ids = {c.chunk_id for c in retrieved_chunks}
    additions: list[RetrievedChunk] = []

    index_entries: dict[str, dict] = {}
    if use_evidence_index:
        idx_path = _resolve_evidence_index_path(cfg, explicit_path=evidence_index_path)
        if idx_path is not None:
            index_entries = _load_evidence_index(idx_path)

    for code in codes:
        if len(additions) >= max_expansions:
            break
        # Ignore document version codes like FB-POL-PL-2026-V4 when already present as doc code metadata
        if code.startswith("FB-POL-") or code.startswith("FB-SOP-"):
            continue
        if code in combined_body_up:
            continue

        # 1) Prefer structured cleaned clause_evidence_index.json (no raw PDF required)
        if code in index_entries:
            expanded = _entry_to_chunk(index_entries[code])
            if expanded.text.strip() and expanded.chunk_id not in existing_ids:
                existing_ids.add(expanded.chunk_id)
                additions.append(expanded)
                continue

        # 2) Fallback: local raw PDFs ONLY if present on disk and missing from index
        candidate_sources: list[str] = []
        for ch in retrieved_chunks:
            src = str(ch.metadata.get("source", ""))
            clause_set = {str(x).upper() for x in (ch.metadata.get("clause_ids") or [])}
            if code in clause_set and src and src not in candidate_sources:
                candidate_sources.append(src)

        if not candidate_sources:
            continue

        raw_pdf_dir = Path(cfg.raw_pdf_dir)
        if not raw_pdf_dir.exists():
            continue

        for src in candidate_sources:
            pdf_path = raw_pdf_dir / src
            if not pdf_path.exists():
                continue
            expanded = _build_snippet_from_pdf(pdf_path, src, code)
            if expanded is not None and expanded.chunk_id not in existing_ids:
                existing_ids.add(expanded.chunk_id)
                additions.append(expanded)
                break

    if not additions:
        return list(retrieved_chunks)
    # Place expanded verbatim clause evidence ahead of generic canonical chunks so LLM sees exact text first
    return additions + list(retrieved_chunks)

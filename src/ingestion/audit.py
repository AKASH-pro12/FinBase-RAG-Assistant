"""Full 152-page ingestion audit and chunk artifact generator.

Produces:
- artifacts/ingestion_audit.json   (computed strictly from actual execution)
- artifacts/naive_chunks.jsonl     (baseline chunks for Phase 4 comparison)
- artifacts/canonical_chunks.jsonl (deduplicated canonical chunks for Phase 2+)
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from src.config import get_settings
from src.ingestion.chunker import build_canonical_chunks, build_naive_chunks
from src.ingestion.cleaner import clean_text
from src.ingestion.pdf_extractor import extract_all_pdfs
from src.schemas import ChunkRecord, ExtractedDocument

_SECTION_ID_RE = re.compile(r"^(Section\s+(?:[A-Z]{2,5}-EXT-\d+|\d+))")
_FAQ_LINE_RE = re.compile(r"^Q\d{3}\s*:")


def _write_jsonl(path: Path, records: list[ChunkRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")


def _extract_section_id(label: str) -> str:
    m = _SECTION_ID_RE.match(label.strip())
    return m.group(1) if m else label.strip()


def _detect_cross_section_conflicts(docs: list[ExtractedDocument]) -> list[dict[str, Any]]:
    """Programmatically verify known/potential internal policy discrepancies in extracted text."""
    conflicts: list[dict[str, Any]] = []
    for doc in docs:
        if doc.source != "sample_5.pdf":
            continue
        full_clean = clean_text(
            "\n".join(p.structured_text for p in doc.pages if not p.error),
            source=doc.source,
            page=1,
        ).text

        # Check 1: Foreclosure section reference mismatch (body Sec 6.2 vs FAQ citing Sec 4.2)
        has_sec_62 = "Section 6.2: Foreclosure Charges & Rules" in full_clean
        faq_cites_42 = len(re.findall(r"Section 4\.2.*foreclosure|foreclosure.*Section 4\.2", full_clean, re.I))
        if has_sec_62 and faq_cites_42:
            conflicts.append(
                {
                    "code": "cross_section_ref_mismatch",
                    "source": doc.source,
                    "details": (
                        "Body defines Foreclosure Charges in 'Section 6.2' (Part-Prepayment in 'Section 6.1'), "
                        f"whereas FAQ items cite 'Section 4.2' ({faq_cites_42} occurrences) which in the body "
                        "covers Upfront Processing Charges."
                    ),
                    "resolution": "Preserved verbatim in canonical chunks; LLM prompt must surface both citations honestly.",
                }
            )

        # Check 2: GST on foreclosure charge (Sec 6.2 omits GST; Sec 21 and FAQ mention 18% GST)
        sec21_gst = bool(re.search(r"Foreclosure Charge \(< 24 Months\)\s*\|\s*3\.0% of outstanding principal\s*\|\s*18% GST Extra", full_clean))
        sec62_match = re.search(r"Section 6\.2: Foreclosure Charges & Rules(.{0,320})", full_clean, re.S)
        sec62_mentions_gst = bool(sec62_match and "GST" in sec62_match.group(1))
        if sec21_gst and not sec62_mentions_gst:
            conflicts.append(
                {
                    "code": "gst_omission_conflict",
                    "source": doc.source,
                    "details": (
                        "Section 6.2 states '3% of the outstanding principal' without mentioning GST, "
                        "whereas Section 21 Master Schedule and FAQ Q001 add '18% GST Extra'."
                    ),
                    "resolution": "Preserved both sections verbatim without altering wording.",
                }
            )

        # Check 3: E-mandate / stamp duty range mismatch (Sec 4.2 vs Sec 21)
        has_150_400 = bool(re.search(r"₹150 to ₹400", full_clean))
        has_150_350 = bool(re.search(r"₹150\s*-\s*₹350", full_clean))
        if has_150_400 and has_150_350:
            conflicts.append(
                {
                    "code": "numeric_range_conflict",
                    "source": doc.source,
                    "details": (
                        "Section 4.2 lists e-mandate registration fees as '₹150 to ₹400', "
                        "whereas Section 21 lists '₹150 - ₹350'."
                    ),
                    "resolution": "Preserved both ranges verbatim; do not reconcile silently.",
                }
            )
    return conflicts


def _inspect_pages_11_to_22(doc: ExtractedDocument) -> dict[str, Any]:
    """Explicitly audit pages 11–22 for any hidden non-FAQ sections, tables, or unexpected content."""
    headings_found: list[dict[str, Any]] = []
    table_count = 0
    faq_count = 0
    total_chars = 0
    for page in doc.pages:
        if 11 <= page.page_number <= 22:
            total_chars += len(page.structured_text)
            table_count += page.table_count_raw
            for ln in page.structured_text.splitlines():
                ls = ln.strip()
                if re.match(r"^Section\s+(?:[A-Z]{2,5}-EXT-\d+|\d+)\s*:", ls):
                    headings_found.append({"page": page.page_number, "line": ls})
                if _FAQ_LINE_RE.match(ls):
                    faq_count += 1
    return {
        "page_range": "11-22",
        "total_chars": total_chars,
        "section_headings_found": headings_found,
        "raw_tables_found": table_count,
        "faq_items_starting_on_pages_11_22": faq_count,
    }


def run_ingestion_audit() -> dict[str, Any]:
    """Run extraction, cleaning, naive + canonical chunking, and persist audit & chunk artifacts."""
    settings = get_settings()
    settings.artifacts_dir.mkdir(parents=True, exist_ok=True)

    docs = extract_all_pdfs(settings.raw_pdf_dir)
    naive_chunks = build_naive_chunks(
        docs,
        chunk_size=settings.naive_chunk_size,
        chunk_overlap=settings.naive_chunk_overlap,
    )
    canonical_result = build_canonical_chunks(
        docs,
        max_chars=settings.canonical_max_chars,
        overlap=settings.canonical_overlap,
    )

    _write_jsonl(settings.artifacts_dir / "naive_chunks.jsonl", naive_chunks)
    _write_jsonl(settings.artifacts_dir / "canonical_chunks.jsonl", canonical_result.chunks)

    per_document: list[dict[str, Any]] = []
    all_anomalies: list[dict[str, Any]] = []
    all_errors: list[str] = []
    stitched_tables_report: list[dict[str, Any]] = []

    total_pages = 0
    total_zd_glyphs = 0
    total_normalized_rupees = 0
    total_remaining_squares = 0
    total_md_removed = 0
    total_raw_tables = 0
    total_logical_tables = 0

    for doc in docs:
        total_pages += doc.page_count
        all_errors.extend(doc.extraction_errors)

        doc_zd = sum(p.zapfdingbats_glyph_count for p in doc.pages)
        doc_raw_tables = sum(p.table_count_raw for p in doc.pages)
        doc_logical_tables = len(doc.logical_tables)
        total_zd_glyphs += doc_zd
        total_raw_tables += doc_raw_tables
        total_logical_tables += doc_logical_tables

        doc_rupees = 0
        doc_rem_sq = 0
        doc_md_rm = 0
        doc_anomalies: list[dict[str, Any]] = []
        for p in doc.pages:
            if p.error:
                continue
            cleaned = clean_text(p.structured_text, source=doc.source, page=p.page_number)
            doc_rupees += cleaned.normalized_rupee_count
            doc_rem_sq += cleaned.remaining_square_count
            doc_md_rm += cleaned.markdown_artifacts_removed
            doc_anomalies.extend(a.to_dict() for a in cleaned.anomalies)

        total_normalized_rupees += doc_rupees
        total_remaining_squares += doc_rem_sq
        total_md_removed += doc_md_rm
        all_anomalies.extend(doc_anomalies)

        for tbl in doc.logical_tables:
            if tbl.stitched_page_breaks > 0:
                stitched_tables_report.append(
                    {
                        "source": doc.source,
                        "page_start": tbl.page_start,
                        "page_end": tbl.page_end,
                        "stitched_page_breaks": tbl.stitched_page_breaks,
                        "columns": len(tbl.headers),
                        "data_rows": len(tbl.rows),
                        "headers": tbl.headers,
                    }
                )

        toc_ids = {_extract_section_id(s) for s in doc.toc_sections}
        body_headings = canonical_result.body_sections_found.get(doc.source, [])
        body_ids = {_extract_section_id(s) for s in body_headings}
        missing_from_body = sorted(toc_ids - body_ids)
        unlisted_in_toc = sorted(body_ids - toc_ids)

        doc_naive_cnt = sum(1 for c in naive_chunks if c.metadata["source"] == doc.source)
        doc_canon_cnt = sum(1 for c in canonical_result.chunks if c.metadata["source"] == doc.source)

        per_document.append(
            {
                "source": doc.source,
                "document_title": doc.document_title,
                "document_code": doc.document_code,
                "effective_date": doc.effective_date,
                "category": doc.category,
                "page_count": doc.page_count,
                "extraction_errors": doc.extraction_errors,
                "zapfdingbats_glyph_count": doc_zd,
                "normalized_rupee_count": doc_rupees,
                "remaining_square_count": doc_rem_sq,
                "markdown_artifacts_removed": doc_md_rm,
                "raw_tables_detected": doc_raw_tables,
                "logical_tables_after_stitching": doc_logical_tables,
                "body_section_count": len(body_headings),
                "toc_sections_missing_from_body": missing_from_body,
                "body_sections_unlisted_in_toc": unlisted_in_toc,
                "pages_11_22_audit": _inspect_pages_11_to_22(doc),
                "naive_chunk_count": doc_naive_cnt,
                "canonical_chunk_count": doc_canon_cnt,
                "anomaly_count": len(doc_anomalies),
            }
        )

    content_type_counts = dict(
        Counter(c.metadata["content_type"] for c in canonical_result.chunks)
    )
    cross_conflicts = _detect_cross_section_conflicts(docs)

    audit_report: dict[str, Any] = {
        "summary": {
            "total_pdfs": len(docs),
            "total_pages": total_pages,
            "extraction_failure_count": len(all_errors),
            "total_zapfdingbats_rupee_glyphs": total_zd_glyphs,
            "total_normalized_rupees": total_normalized_rupees,
            "total_remaining_square_glyphs": total_remaining_squares,
            "total_markdown_artifacts_removed": total_md_removed,
            "total_raw_tables_detected": total_raw_tables,
            "total_logical_tables_after_stitching": total_logical_tables,
            "cross_page_stitched_table_count": len(stitched_tables_report),
            "faq_total_parsed": canonical_result.faq_total_parsed,
            "faq_unique_canonical": canonical_result.faq_unique_canonical,
            "naive_chunk_count": len(naive_chunks),
            "canonical_chunk_count": len(canonical_result.chunks),
            "chunk_reduction_pct": round(
                (1.0 - len(canonical_result.chunks) / max(1, len(naive_chunks))) * 100, 1
            ),
            "canonical_chunks_with_tables": sum(
                1 for c in canonical_result.chunks if c.metadata.get("has_table")
            ),
            "canonical_content_types": content_type_counts,
            "total_anomaly_flags": len(all_anomalies),
            "cross_section_conflict_count": len(cross_conflicts),
        },
        "extraction_errors": all_errors,
        "stitched_cross_page_tables": stitched_tables_report,
        "deduplication_groups": [
            {
                "source": d.source,
                "content_type": d.content_type,
                "canonical_chunk_id": d.canonical_chunk_id,
                "original_count": d.original_count,
                "collapsed_into": d.collapsed_into,
                "sample_heading": d.sample_heading,
                "preserved_id_count": len(d.preserved_ids),
                "preserved_ids_sample": d.preserved_ids[:10],
                "pages": d.pages,
            }
            for d in canonical_result.dedup_stats
        ],
        "cross_section_conflicts": cross_conflicts,
        "flagged_anomalies_unique": list(
            {(a["code"], a["source"], a["value"]): a for a in all_anomalies}.values()
        ),
        "per_document": per_document,
    }

    audit_path = settings.artifacts_dir / "ingestion_audit.json"
    audit_path.write_text(json.dumps(audit_report, indent=2, ensure_ascii=False), encoding="utf-8")
    return audit_report


if __name__ == "__main__":
    report = run_ingestion_audit()
    print(json.dumps(report["summary"], indent=2))

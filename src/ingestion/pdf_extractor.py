"""Font-aware and table-aware PDF extraction using PyMuPDF + pdfplumber.

Key design choices verified against all six supplied FinBase PDFs:
1. Original PyMuPDF text is preserved verbatim in `ExtractedPage.raw_text`.
2. Missing rupee symbols (`₹`) are drawn using the `ZapfDingbats` font glyph `'n'`
   (rendered visually as a black square `■`). While PyMuPDF decodes that glyph as `'I'`
   and pdfplumber decodes it as `'n'`, inspecting font metadata detects 100% of them
   deterministically and emits the faithful visual marker `'■'` into `structured_text`
   and table cells (later normalized to `'₹'` only in currency contexts by `cleaner.py`).
3. Tables are extracted via `pdfplumber`, converted to clean Markdown, interleaved at
   their vertical position in `structured_text`, and stitched when split across page
   boundaries.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pdfplumber
import pymupdf

from src.config import DOCUMENT_CATALOG
from src.schemas import ExtractedDocument, ExtractedPage, ExtractedTable

# Visual placeholder emitted strictly for verified ZapfDingbats 'n' square glyphs.
GLYPH_SQUARE = "\u25a0"  # ■

_TOC_LINK_RE = re.compile(r"\[Section\s+([^\]]+)\]\(#[^)]+\)")
_SECTION_HEADING_RE = re.compile(r"^Section\s+(?:[A-Z]{2,5}-EXT-\d+|\d+)\s*:")
_DOC_CODE_RE = re.compile(r"Document Code:\s*(.+)")
_EFF_DATE_RE = re.compile(r"Effective Date:\s*(.+)")


def _clean_cell_text(cell: str | None) -> str:
    """Normalize internal line breaks and spaces inside a single table cell."""
    if not cell:
        return ""
    return re.sub(r"\s+", " ", cell.replace("\n", " ")).strip()


def _rows_to_markdown(headers: list[str], rows: list[list[str]]) -> str:
    """Render headers and data rows as a GitHub-flavored Markdown table."""
    if not headers and not rows:
        return ""
    col_count = max(
        [len(headers)] + [len(r) for r in rows] if rows else [len(headers)]
    )
    padded_headers = [_clean_cell_text(h).replace("|", "\\|") for h in headers]
    padded_headers += [""] * (col_count - len(padded_headers))

    lines = [
        "| " + " | ".join(padded_headers) + " |",
        "| " + " | ".join(["---"] * col_count) + " |",
    ]
    for row in rows:
        padded = [_clean_cell_text(c).replace("|", "\\|") for c in row]
        padded += [""] * (col_count - len(padded))
        lines.append("| " + " | ".join(padded) + " |")
    return "\n".join(lines)


def _extract_cell_text_with_zapfdingbats(
    page: pdfplumber.page.Page,
    bbox: tuple[float, float, float, float] | None,
) -> tuple[str, int]:
    """Extract cell text from a pdfplumber page bbox, marking ZapfDingbats 'n' as ■."""
    if bbox is None:
        return "", 0
    x0, top, x1, bottom = bbox
    cropped = page.within_bbox((x0, top, x1, bottom))
    chars = cropped.chars
    if not chars:
        return "", 0

    # Replace ZapfDingbats 'n' chars in a shallow copy before extracting text
    patched_count = 0
    sorted_chars = sorted(chars, key=lambda c: (round(c["top"], 1), c["x0"]))
    lines: list[list[dict[str, Any]]] = []
    for ch in sorted_chars:
        if lines and abs(ch["top"] - lines[-1][0]["top"]) <= 3.5:
            lines[-1].append(ch)
        else:
            lines.append([ch])

    parts: list[str] = []
    for line in lines:
        line.sort(key=lambda c: c["x0"])
        line_buf: list[str] = []
        prev_x1: float | None = None
        for ch in line:
            if prev_x1 is not None and (ch["x0"] - prev_x1) > 1.8:
                line_buf.append(" ")
            text = ch.get("text", "")
            fontname = ch.get("fontname") or ""
            if "ZapfDingbats" in fontname and text == "n":
                line_buf.append(GLYPH_SQUARE)
                patched_count += 1
            else:
                line_buf.append(text)
            prev_x1 = ch.get("x1", ch["x0"])
        parts.append("".join(line_buf).strip())
    return " ".join(p for p in parts if p).strip(), patched_count


def _extract_pymupdf_lines(
    page: pymupdf.Page,
) -> tuple[list[tuple[float, float, str]], int]:
    """Extract (y0, y1, text) lines using PyMuPDF dict spans, replacing ZapfDingbats glyphs with ■."""
    line_items: list[tuple[float, float, str]] = []
    zd_count = 0
    page_dict = page.get_text("dict")
    for block in page_dict.get("blocks", []):
        if block.get("type") != 0:  # text block only
            continue
        for line in block.get("lines", []):
            y0, y1 = line["bbox"][1], line["bbox"][3]
            span_parts: list[str] = []
            for span in line.get("spans", []):
                font = span.get("font", "")
                txt = span.get("text", "")
                if "ZapfDingbats" in font:
                    # Verified across all 6 PDFs: ZapfDingbats contains only the missing ₹ square glyph.
                    replaced = []
                    for ch in txt:
                        if ch in ("n", "I", GLYPH_SQUARE):
                            replaced.append(GLYPH_SQUARE)
                            zd_count += 1
                        else:
                            replaced.append(ch)
                    span_parts.append("".join(replaced))
                else:
                    span_parts.append(txt)
            joined = "".join(span_parts).strip()
            if joined:
                line_items.append((y0, y1, joined))
    return line_items, zd_count


def _extract_pdfplumber_tables(
    pl_page: pdfplumber.page.Page,
    source: str,
    page_number: int,
) -> list[ExtractedTable]:
    """Extract bordered tables from a pdfplumber page while faithfully marking ZapfDingbats glyphs."""
    tables: list[ExtractedTable] = []
    found_tables = pl_page.find_tables() or []
    for tbl in found_tables:
        raw_extracted = tbl.extract() or []
        if not raw_extracted:
            continue

        patched_rows: list[list[str]] = []
        raw_rows: list[list[str]] = []
        for r_idx, row_obj in enumerate(tbl.rows):
            raw_row = [_clean_cell_text(c) for c in (raw_extracted[r_idx] if r_idx < len(raw_extracted) else [])]
            raw_rows.append(raw_row)
            clean_row: list[str] = []
            for c_idx, cell_bbox in enumerate(row_obj.cells):
                if cell_bbox is not None:
                    cell_text, _ = _extract_cell_text_with_zapfdingbats(pl_page, cell_bbox)
                    clean_row.append(_clean_cell_text(cell_text))
                else:
                    fallback = raw_row[c_idx] if c_idx < len(raw_row) else ""
                    clean_row.append(fallback)
            if any(clean_row):
                patched_rows.append(clean_row)

        if not patched_rows:
            continue

        headers = patched_rows[0]
        data_rows = patched_rows[1:]
        md = _rows_to_markdown(headers, data_rows)
        bbox = tbl.bbox
        tables.append(
            ExtractedTable(
                source=source,
                page_start=page_number,
                page_end=page_number,
                top_bbox=bbox[1],
                bottom_bbox=bbox[3],
                page_height=float(pl_page.height),
                headers=headers,
                rows=data_rows,
                markdown=md,
                raw_rows=raw_rows,
            )
        )
    return tables


def _is_header_row_like(row: list[str], target_headers: list[str]) -> bool:
    """True when a row repeats the exact header row of the previous table."""
    if len(row) != len(target_headers):
        return False
    return all(a.strip().lower() == b.strip().lower() for a, b in zip(row, target_headers))


def _looks_like_data_continuation(table: ExtractedTable, prev_table: ExtractedTable) -> bool:
    """Decide whether `table` on page N+1 continues `prev_table` from page N.

    Conservative criteria verified against all 152 pages:
    - Consecutive pages with identical column count.
    - Previous table ends near the bottom edge (>= 82% of page height).
    - Next table starts flush at the top margin (<= 60 pt).
    - Next table does NOT start with a fresh repeated header row (unless it is
      a single-row/header-only split handled via data-row check).
    """
    if table.page_start != prev_table.page_end + 1:
        return False
    if len(table.headers) != len(prev_table.headers):
        return False
    if table.top_bbox > 60.0:
        return False
    if prev_table.bottom_bbox < prev_table.page_height * 0.82:
        return False
    if _is_header_row_like(table.headers, prev_table.headers):
        return False
    return True


def _stitch_cross_page_tables(pages: list[ExtractedPage]) -> list[ExtractedTable]:
    """Merge tables split across consecutive pages into logical tables."""
    all_tables: list[ExtractedTable] = []
    for page in pages:
        for tbl in page.tables:
            # Check if there is any non-table line heading between top of page and this table
            has_heading_above = False
            for line in page.structured_text.splitlines():
                ls = line.strip()
                if ls.startswith("|"):
                    break
                if _SECTION_HEADING_RE.match(ls):
                    has_heading_above = True
                    break

            if (
                all_tables
                and not has_heading_above
                and _looks_like_data_continuation(tbl, all_tables[-1])
            ):
                prev = all_tables[-1]
                # Combine header + rows of the continuation table
                incoming_rows = [tbl.headers] + tbl.rows
                if _is_header_row_like(incoming_rows[0], prev.headers):
                    incoming_rows = incoming_rows[1:]
                prev.rows.extend(incoming_rows)
                prev.raw_rows.extend(tbl.raw_rows)
                prev.page_end = tbl.page_end
                # Preserve prev.bottom_bbox & prev.page_height for page_start line filtering!
                # Track continuation table coordinates only for chaining multi-page breaks.
                prev.stitched_page_breaks += 1
                prev.markdown = _rows_to_markdown(prev.headers, prev.rows)
                tbl.continued_from_prev_page = True
            else:
                all_tables.append(tbl)
    return all_tables


def _parse_document_header(first_page_text: str, fallback_title: str) -> tuple[str, str, str, list[str]]:
    """Extract document title, code, effective date, and ToC section list from page 1."""
    title = fallback_title
    doc_code = ""
    eff_date = ""
    toc_sections: list[str] = []

    for line in first_page_text.splitlines():
        ls = line.strip()
        if not ls:
            continue
        if title == fallback_title and not ls.startswith(("Document Code:", "Effective Date:", "Table of Contents")):
            if ls.startswith("FinBase "):
                title = ls
        m_code = _DOC_CODE_RE.search(ls)
        if m_code and not doc_code:
            doc_code = m_code.group(1).strip()
        m_date = _EFF_DATE_RE.search(ls)
        if m_date and not eff_date:
            eff_date = m_date.group(1).strip()
        m_toc = _TOC_LINK_RE.search(ls)
        if m_toc:
            toc_sections.append(f"Section {m_toc.group(1).strip()}")
    return title, doc_code, eff_date, toc_sections


def _interleave_text_and_tables(
    lines: list[tuple[float, float, str]],
    tables: list[ExtractedTable],
) -> str:
    """Replace table bounding-box regions with Markdown tables in vertical reading order."""
    if not tables:
        return "\n".join(text for _, _, text in lines)

    table_boxes = sorted(tables, key=lambda t: t.top_bbox)
    events: list[tuple[float, str]] = []

    for y0, y1, text in lines:
        y_mid = (y0 + y1) / 2.0
        inside_table = any((t.top_bbox - 1.5) <= y_mid <= (t.bottom_bbox + 1.5) for t in table_boxes)
        if not inside_table:
            events.append((y0, text))

    for tbl in table_boxes:
        events.append((tbl.top_bbox, "\n" + tbl.markdown + "\n"))

    events.sort(key=lambda item: item[0])
    return "\n".join(text for _, text in events)


def extract_pdf(pdf_path: Path) -> ExtractedDocument:
    """Extract all pages and tables from a single FinBase PDF with full error logging."""
    source = pdf_path.name
    meta = DOCUMENT_CATALOG.get(source)
    category = meta.category if meta else "unknown"
    short_label = meta.short_label if meta else source

    pages: list[ExtractedPage] = []
    page_line_cache: list[list[tuple[float, float, str]]] = []
    errors: list[str] = []

    with pymupdf.open(pdf_path) as mu_doc, pdfplumber.open(pdf_path) as pl_doc:
        page_count = len(mu_doc)
        for idx in range(page_count):
            page_num = idx + 1
            try:
                mu_page = mu_doc[idx]
                pl_page = pl_doc.pages[idx]
                raw_text = mu_page.get_text("text") or ""
                lines, zd_count = _extract_pymupdf_lines(mu_page)
                tables = _extract_pdfplumber_tables(pl_page, source=source, page_number=page_num)
                structured = _interleave_text_and_tables(lines, tables)
                page_line_cache.append(lines)
                pages.append(
                    ExtractedPage(
                        source=source,
                        page_number=page_num,
                        raw_text=raw_text,
                        structured_text=structured,
                        page_height=float(pl_page.height),
                        zapfdingbats_glyph_count=zd_count,
                        tables=tables,
                        table_count_raw=len(tables),
                    )
                )
            except Exception as exc:  # pragma: no cover - defensive logging
                err_msg = f"{source} page {page_num}: {type(exc).__name__}: {exc}"
                errors.append(err_msg)
                page_line_cache.append([])
                pages.append(
                    ExtractedPage(
                        source=source,
                        page_number=page_num,
                        raw_text="",
                        structured_text="",
                        page_height=0.0,
                        error=err_msg,
                    )
                )

    logical_tables = _stitch_cross_page_tables(pages)

    # Rebuild structured_text AFTER stitching so page_start carries the full merged
    # Markdown table and continuation pages omit their already-merged table slice.
    for page, lines in zip(pages, page_line_cache):
        if page.error or not page.tables:
            continue
        non_cont_tables = [t for t in page.tables if not t.continued_from_prev_page]
        cont_tables = [t for t in page.tables if t.continued_from_prev_page]
        if cont_tables or any(t.stitched_page_breaks > 0 for t in non_cont_tables):
            # Exclude lines falling inside ANY table bbox on this page (including continuation slices),
            # then re-insert only the owning (non-continuation) stitched Markdown tables.
            filtered_lines = [
                ln for ln in lines
                if not any((t.top_bbox - 1.5) <= ((ln[0] + ln[1]) / 2.0) <= (t.bottom_bbox + 1.5) for t in page.tables)
            ]
            page.structured_text = _interleave_text_and_tables(filtered_lines, non_cont_tables)
    first_text = pages[0].structured_text if pages else ""
    doc_title, doc_code, eff_date, toc_sections = _parse_document_header(first_text, short_label)

    # Also capture multi-line title on page 1 for sample_3.pdf ("... Handbook & Cardholder\nAgreement")
    if pages and first_text:
        title_lines = [l.strip() for l in first_text.splitlines()[:3] if l.strip()]
        if len(title_lines) >= 2 and not title_lines[1].startswith(("Document Code:", "Effective Date:")):
            if title_lines[0].startswith("FinBase ") and len(title_lines[1]) < 45:
                doc_title = f"{title_lines[0]} {title_lines[1]}"

    return ExtractedDocument(
        source=source,
        category=category,
        short_label=short_label,
        document_title=doc_title,
        document_code=doc_code,
        effective_date=eff_date,
        page_count=len(pages),
        toc_sections=toc_sections,
        pages=pages,
        logical_tables=logical_tables,
        extraction_errors=errors,
    )


def extract_all_pdfs(pdf_dir: Path) -> list[ExtractedDocument]:
    """Extract all `sample_*.pdf` files sorted by filename."""
    paths = sorted(pdf_dir.glob("sample_*.pdf"))
    return [extract_pdf(p) for p in paths]

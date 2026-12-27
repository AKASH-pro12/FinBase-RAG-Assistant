"""Build the structured private clause-evidence index and HF corpus manifest locally.

Uses the existing Phase 1 font-aware PDF extractor (`pdf_extractor.py`) and
conservative currency cleaner (`cleaner.py`) so every entry preserves:
  - exact `₹` currency symbols (zero ZapfDingbats `I` corruption)
  - exact Markdown table rows (preventing row bleed)
  - exact owning `section_id`, `section_heading`, and `page_number`
  - verbatim malformed amounts with explicit `anomaly_flags`

Also stages a gitignored local bundle under `.private_corpus_bundle/` containing
a SHA-256 `manifest.json` matching the private Hugging Face Dataset layout.
Never deletes original local files and never uploads anything.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pdfplumber
import pymupdf

from src.config import DOCUMENT_CATALOG, PROJECT_ROOT, get_settings
from src.ingestion.cleaner import clean_text
from src.ingestion.pdf_extractor import _extract_pdfplumber_tables, _extract_pymupdf_lines

_SECTION_HEADING_RE = re.compile(r"^(Section\s+(?:[A-Z]{2,5}-EXT-\d+|\d+))\s*:\s*(.+)$")
_FAQ_ITEM_RE = re.compile(r"^Q\d{3}\s*:")
_DOC_CODE_RE = re.compile(r"Document Code:\s*([A-Z0-9\-]+)")

# All 8 per-question evaluation JSONs moved to private HF corpus (plus eval_dataset.json)
PRIVATE_EVAL_JSONS = (
    "live_evaluation_phase3.json",
    "live_05_pl_postfix.json",
    "eval_per_question_phase4.json",
    "eval_per_question_phase4_run1.json",
    "eval_phase4_1_targeted.json",
    "eval_phase4_1_targeted_run1_768tok.json",
    "eval_phase4_1_targeted_1536tok_rpd429.json",
    "eval_phase4_1_final_verification.json",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def _clean_line(line: str, source: str, page_num: int) -> tuple[str, list[str]]:
    res = clean_text(line, source=source, page=page_num)
    flags = [f"{a.code}:{a.value}" for a in res.anomalies]
    return res.text, flags


def _extract_faq_block(texts: list[str], target_idx: int) -> list[str]:
    start = target_idx
    while start > 0 and not _FAQ_ITEM_RE.match(texts[start].strip()):
        start -= 1
    end = target_idx + 1
    while end < len(texts) and not _FAQ_ITEM_RE.match(texts[end].strip()):
        if _SECTION_HEADING_RE.match(texts[end].strip()):
            break
        end += 1
    return texts[start:end]


def _extract_section_block(texts: list[str], target_idx: int) -> tuple[str, str, list[str]]:
    start = target_idx
    while start > 0 and not _SECTION_HEADING_RE.match(texts[start].strip()):
        start -= 1
    sec_id, sec_heading = "", ""
    m = _SECTION_HEADING_RE.match(texts[start].strip())
    if m:
        sec_id = m.group(1).strip()
        sec_heading = f"{sec_id}: {m.group(2).strip()}"
    end = start + 1
    while end < len(texts):
        cur = texts[end].strip()
        if end > target_idx and (_SECTION_HEADING_RE.match(cur) or _FAQ_ITEM_RE.match(cur)):
            break
        if end > target_idx and cur in (
            "Asset Class",
            "Protocol ID",
            "Rule ID",
            "Standard Code",
            "Metric Code",
            "Security Layer",
        ):
            break
        end += 1
    return sec_id, sec_heading, texts[start:end]


def build_clause_evidence_index(
    raw_pdf_dir: Path | None = None,
    canonical_chunks_path: Path | None = None,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Extract clean verbatim entries for every merged clause ID missing from canonical body text."""
    settings = get_settings()
    pdf_dir = raw_pdf_dir or settings.raw_pdf_dir
    canon_path = canonical_chunks_path or (settings.artifacts_dir / "canonical_chunks.jsonl")
    target_out = out_path or (settings.artifacts_dir / "clause_evidence_index.json")

    canon_rows = [
        json.loads(l)
        for l in canon_path.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]

    # Collect every unique clause_id grouped by source PDF where it is missing verbatim from canonical body
    ids_by_source: dict[str, set[str]] = {}
    all_missing_ids: set[str] = set()
    for row in canon_rows:
        src = str(row["metadata"].get("source", ""))
        body_up = row["text"].upper()
        for cid in row["metadata"].get("clause_ids") or []:
            cu = str(cid).upper()
            if cu not in body_up:
                all_missing_ids.add(cu)
                ids_by_source.setdefault(src, set()).add(cu)

    entries: dict[str, dict[str, Any]] = {}
    missing_unresolved: list[str] = []

    for src, target_codes in sorted(ids_by_source.items()):
        pdf_path = pdf_dir / src
        if not pdf_path.exists():
            missing_unresolved.extend(sorted(target_codes))
            continue

        cat_meta = DOCUMENT_CATALOG.get(src)
        category = cat_meta.category if cat_meta else "unknown"
        pending = set(target_codes)

        doc = pymupdf.open(pdf_path)
        try:
            doc_code = ""
            p0_lines, _ = _extract_pymupdf_lines(doc[0])
            for _, _, ln in p0_lines:
                dm = _DOC_CODE_RE.search(ln)
                if dm:
                    doc_code = dm.group(1).strip()
                    break

            # Track nearest section heading linearly across pages
            last_sec_id, last_sec_heading = "Section 23", "Section 23"

            with pdfplumber.open(pdf_path) as pl:
                for p_idx in range(len(doc)):
                    page_num = p_idx + 1
                    raw_lines, _ = _extract_pymupdf_lines(doc[p_idx])
                    texts = [t for _, _, t in raw_lines]
                    page_up = "\n".join(texts).upper()

                    # Save page-level section headings before processing hits
                    page_sec_id, page_sec_heading = last_sec_id, last_sec_heading
                    matched_on_page = [c for c in sorted(pending) if c in page_up]
                    if not matched_on_page:
                        for t in texts:
                            sm = _SECTION_HEADING_RE.match(t.strip())
                            if sm:
                                last_sec_id = sm.group(1).strip()
                                last_sec_heading = f"{last_sec_id}: {sm.group(2).strip()}"
                        continue

                    # Extract pdfplumber tables ONCE for this page
                    tables = _extract_pdfplumber_tables(pl.pages[p_idx], source=src, page_number=page_num)

                    # Build clean per-table row lookup
                    table_hits: dict[str, tuple[str, list[str]]] = {}
                    for tbl in tables:
                        clean_headers: list[str] = []
                        hdr_flags: list[str] = []
                        for h in tbl.headers:
                            ch, fl = _clean_line(h, src, page_num)
                            clean_headers.append(ch)
                            hdr_flags.extend(fl)
                        for row in tbl.rows:
                            row_up = " ".join(row).upper()
                            row_codes = [c for c in matched_on_page if c in row_up and c not in table_hits]
                            if not row_codes:
                                continue
                            clean_cells: list[str] = []
                            row_flags = list(hdr_flags)
                            for cell in row:
                                cc, fl = _clean_line(cell, src, page_num)
                                clean_cells.append(cc)
                                row_flags.extend(fl)
                            md = "\n".join(
                                [
                                    "| " + " | ".join(clean_headers) + " |",
                                    "| " + " | ".join(["---"] * len(clean_headers)) + " |",
                                    "| " + " | ".join(clean_cells) + " |",
                                ]
                            )
                            for rc in row_codes:
                                table_hits[rc] = (md, sorted(set(row_flags)))

                    # Track headings up to each line on this page
                    for code in matched_on_page:
                        hit_idxs = [i for i, t in enumerate(texts) if code in t.upper()]
                        if not hit_idxs:
                            continue
                        target_idx = hit_idxs[0]

                        # Nearest heading at or before target_idx on this page
                        cur_sec_id, cur_sec_heading = page_sec_id, page_sec_heading
                        for i in range(0, target_idx + 1):
                            sm = _SECTION_HEADING_RE.match(texts[i].strip())
                            if sm:
                                cur_sec_id = sm.group(1).strip()
                                cur_sec_heading = f"{cur_sec_id}: {sm.group(2).strip()}"

                        if code in table_hits:
                            md_table, flags = table_hits[code]
                            snippet = (
                                f"Exact clause table row containing {code} "
                                f"(from {src}, {cur_sec_id}, p. {page_num}):\n{md_table}"
                            )
                            entries[code] = {
                                "clause_id": code,
                                "source_filename": src,
                                "document_code": doc_code,
                                "category": category,
                                "section_id": cur_sec_id,
                                "section_heading": cur_sec_heading,
                                "page_number": page_num,
                                "page_end": page_num,
                                "has_table": True,
                                "text": snippet,
                                "anomaly_flags": flags,
                            }
                            pending.discard(code)
                            continue

                        in_faq = any(_FAQ_ITEM_RE.match(texts[i].strip()) for i in range(target_idx, -1, -1))
                        if in_faq:
                            block = _extract_faq_block(texts, target_idx)
                        else:
                            sec_i, sec_h, block = _extract_section_block(texts, target_idx)
                            if sec_i:
                                cur_sec_id, cur_sec_heading = sec_i, sec_h

                        cleaned_lines: list[str] = []
                        flags: list[str] = []
                        for ln in block:
                            cl, fl = _clean_line(ln, src, page_num)
                            if cl:
                                cleaned_lines.append(cl)
                            flags.extend(fl)

                        snippet = (
                            f"Exact verbatim clause containing {code} "
                            f"(from {src}, {cur_sec_id}, p. {page_num}):\n"
                            + "\n".join(cleaned_lines)
                        )
                        entries[code] = {
                            "clause_id": code,
                            "source_filename": src,
                            "document_code": doc_code,
                            "category": category,
                            "section_id": cur_sec_id,
                            "section_heading": cur_sec_heading,
                            "page_number": page_num,
                            "page_end": page_num,
                            "has_table": False,
                            "text": snippet,
                            "anomaly_flags": sorted(set(flags)),
                        }
                        pending.discard(code)

                    # Advance last_sec_id through end of page
                    for t in texts:
                        sm = _SECTION_HEADING_RE.match(t.strip())
                        if sm:
                            last_sec_id = sm.group(1).strip()
                            last_sec_heading = f"{last_sec_id}: {sm.group(2).strip()}"
        finally:
            doc.close()

        missing_unresolved.extend(sorted(pending))

    # Count anomaly flags & rupee corruptions check
    anomalies_count = sum(1 for e in entries.values() if e["anomaly_flags"])
    i_rupee_leaks = sum(
        len(re.findall(r"(?<![A-Za-z0-9])I\d[\d,]*(?:\.\d+)?", e["text"]))
        for e in entries.values()
    )

    payload = {
        "schema_version": "1.0",
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "stats": {
            "target_merged_clause_ids": len(all_missing_ids),
            "indexed_clause_ids": len(entries),
            "unresolved_clause_ids": len(missing_unresolved),
            "entries_with_anomaly_flags": anomalies_count,
            "residual_i_rupee_corruptions": i_rupee_leaks,
        },
        "unresolved": missing_unresolved,
        "entries": dict(sorted(entries.items())),
    }
    target_out.parent.mkdir(parents=True, exist_ok=True)
    target_out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def stage_private_corpus_bundle(
    bundle_dir: Path | None = None,
) -> dict[str, Any]:
    """Copy (never move/delete originals) all private corpus assets into a local staging bundle
    with SHA-256 `manifest.json` matching the private Hugging Face Dataset layout."""
    settings = get_settings()
    dest = bundle_dir or (PROJECT_ROOT / ".private_corpus_bundle")
    (dest / "raw_pdfs").mkdir(parents=True, exist_ok=True)
    (dest / "chunks").mkdir(parents=True, exist_ok=True)
    (dest / "eval_details").mkdir(parents=True, exist_ok=True)

    copies: list[tuple[Path, str, bool]] = []
    # 1) Raw PDFs (optional at runtime when clause_evidence_index.json exists)
    for pdf in sorted(settings.raw_pdf_dir.glob("*.pdf")):
        copies.append((pdf, f"raw_pdfs/{pdf.name}", False))

    # 2) Chunks & clause evidence index (canonical + evidence index required at runtime)
    copies.append((settings.artifacts_dir / "canonical_chunks.jsonl", "chunks/canonical_chunks.jsonl", True))
    copies.append((settings.artifacts_dir / "naive_chunks.jsonl", "chunks/naive_chunks.jsonl", False))
    copies.append((settings.artifacts_dir / "clause_evidence_index.json", "chunks/clause_evidence_index.json", True))

    # 3) Per-question eval JSONs + eval_dataset.json
    for fname in PRIVATE_EVAL_JSONS:
        fp = settings.artifacts_dir / fname
        if fp.exists():
            copies.append((fp, f"eval_details/{fname}", False))
    eval_ds = PROJECT_ROOT / "src" / "evaluation" / "eval_dataset.json"
    if eval_ds.exists():
        copies.append((eval_ds, "eval_details/eval_dataset.json", False))

    manifest_files: dict[str, dict[str, Any]] = {}
    for src_path, rel_path, required_runtime in copies:
        if not src_path.exists():
            continue
        dst_path = dest / rel_path
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_path, dst_path)
        manifest_files[rel_path] = {
            "size_bytes": dst_path.stat().st_size,
            "sha256": sha256_file(dst_path),
            "required_for_runtime": required_runtime,
        }

    manifest = {
        "schema_version": "1.0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "description": "Private FinBase RAG corpus manifest with SHA-256 checksums (do NOT commit to public Git).",
        "total_files": len(manifest_files),
        "total_bytes": sum(v["size_bytes"] for v in manifest_files.values()),
        "files": manifest_files,
    }
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    idx = build_clause_evidence_index()
    print("Clause evidence index stats:", json.dumps(idx["stats"], indent=2))
    out_file = PROJECT_ROOT / "artifacts" / "clause_evidence_index.json"
    print(f"clause_evidence_index.json size: {out_file.stat().st_size:,} bytes ({out_file.stat().st_size / 1024:.1f} KB)")
    manifest = stage_private_corpus_bundle()
    print(f"Staged .private_corpus_bundle/: {manifest['total_files']} files, {manifest['total_bytes']:,} bytes ({manifest['total_bytes'] / (1024 * 1024):.2f} MB)")

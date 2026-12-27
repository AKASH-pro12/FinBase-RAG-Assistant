"""Regression test verifying all 9 dataclasses in src/schemas.py work even when executed
while absent from `sys.modules` (Python 3.12 dataclasses._is_type NoneType crash)."""

from pathlib import Path

SCHEMAS_PATH = Path(__file__).resolve().parent.parent / "src" / "schemas.py"


def test_schemas_dataclasses_load_without_sys_modules_entry() -> None:
    source = SCHEMAS_PATH.read_text(encoding="utf-8")
    fake_mod_name = "_isolated_schemas_reload_test_absent_from_sys_modules"
    ns: dict = {"__name__": fake_mod_name}

    # dont_inherit=True ensures compile() uses src/schemas.py's own future flags
    exec(compile(source, str(SCHEMAS_PATH), "exec", dont_inherit=True), ns)

    expected = (
        "AnomalyFlag",
        "ExtractedTable",
        "ExtractedPage",
        "ExtractedDocument",
        "ChunkRecord",
        "RetrievedChunk",
        "CitationRef",
        "VerificationReport",
        "RagResponse",
    )
    for name in expected:
        assert name in ns, f"Missing dataclass: {name}"

    flag = ns["AnomalyFlag"]("code", "sample_1.pdf", 1, "₹1,00,0", "malformed")
    assert flag.to_dict()["code"] == "code"

    tbl = ns["ExtractedTable"](
        source="sample_1.pdf",
        page_start=1,
        page_end=1,
        top_bbox=0.0,
        bottom_bbox=10.0,
        page_height=800.0,
        headers=["H"],
        rows=[["V"]],
        markdown="| H |\n| --- |\n| V |",
        raw_rows=[["V"]],
    )
    page = ns["ExtractedPage"](
        source="sample_1.pdf",
        page_number=1,
        raw_text="raw",
        structured_text="struct",
        page_height=800.0,
        tables=[tbl],
    )
    doc = ns["ExtractedDocument"](
        source="sample_1.pdf",
        category="cat",
        short_label="lbl",
        document_title="title",
        document_code="code",
        effective_date="2026-10-01",
        page_count=1,
        toc_sections=["Section 1"],
        pages=[page],
        logical_tables=[tbl],
    )
    assert doc.page_count == 1

    chunk = ns["ChunkRecord"]("c1", "txt", "raw", {"source": "sample_1.pdf"})
    assert chunk.to_dict()["chunk_id"] == "c1"

    rch = ns["RetrievedChunk"]("c1", "txt", {"source": "sample_1.pdf"})
    assert rch.to_dict()["retrieval_source"] == "hybrid"

    cit = ns["CitationRef"]("sample_1.pdf", "Section 1", 1, 1, "[sample_1.pdf | Section 1 | p. 1]", True, "ok")
    assert cit.to_dict()["valid"] is True

    ver = ns["VerificationReport"](citations=[cit], valid_citation_count=1, passed=True)
    assert ver.to_dict()["passed"] is True

    resp = ns["RagResponse"](
        query="q",
        rewritten_query="q",
        answer="a",
        status="answered",
        citations=[cit],
        retrieved_chunks=[rch],
        verification=ver,
    )
    assert resp.to_dict()["status"] == "answered"

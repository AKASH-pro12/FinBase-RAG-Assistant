"""Synthetic-fixture tests for Option B private Hugging Face corpus loader & UI fail-closed behavior.

Runs 100% offline with zero private corpus files required (safe for public GitHub CI).
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src.retrieval.corpus_loader import (
    CorpusLoadError,
    ensure_runtime_corpus,
    redact_secrets,
)
from src.retrieval.evidence_expander import expand_missing_clause_evidence
from src.schemas import RetrievedChunk

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def _make_fake_hf_remote(remote_dir: Path) -> tuple[dict, list[str]]:
    (remote_dir / "chunks").mkdir(parents=True, exist_ok=True)
    canon = remote_dir / "chunks" / "canonical_chunks.jsonl"
    canon.write_text('{"chunk_id":"c1","text":"hi","raw_text":"hi","metadata":{"source":"sample_1.pdf"}}\n', encoding="utf-8")

    idx = remote_dir / "chunks" / "clause_evidence_index.json"
    idx.write_text(
        json.dumps(
            {
                "entries": {
                    "SYNTH-CL-001": {
                        "clause_id": "SYNTH-CL-001",
                        "source_filename": "sample_1.pdf",
                        "section_id": "Section 12",
                        "section_heading": "Section 12: Synthetic",
                        "page_number": 5,
                        "page_end": 5,
                        "has_table": True,
                        "text": "| Code | Limit |\n| --- | --- |\n| SYNTH-CL-001 | ₹5,00,0 |",
                        "anomaly_flags": ["malformed_currency_format:₹5,00,0"],
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    files = {}
    for rel in ("chunks/canonical_chunks.jsonl", "chunks/clause_evidence_index.json"):
        fp = remote_dir / rel
        files[rel] = {
            "size_bytes": fp.stat().st_size,
            "sha256": hashlib.sha256(fp.read_bytes()).hexdigest(),
            "required_for_runtime": True,
        }
    manifest = {"schema_version": "1.0", "files": files}
    (remote_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    calls: list[str] = []
    return manifest, calls


def _fake_downloader_factory(remote_dir: Path, calls: list[str], fail_with: Exception | None = None):
    def _dl(*, repo_id, filename, repo_type, token, revision, local_dir):
        calls.append(f"{filename}@{revision}")
        if fail_with is not None:
            raise fail_with
        src = remote_dir / filename
        dst = Path(local_dir) / filename
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        return str(dst)

    return _dl


def test_hf_loader_downloads_verifies_sha256_and_uses_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    remote_dir = tmp_path / "remote"
    cache_dir = tmp_path / "cache"
    _, calls = _make_fake_hf_remote(remote_dir)

    monkeypatch.setenv("HF_TOKEN", "hf_dummyReadOnlyToken12345")
    monkeypatch.setenv("HF_CORPUS_REPO_ID", "demo/finbase-rag-private-corpus")
    monkeypatch.setenv("HF_CORPUS_REVISION", "abc1234")
    monkeypatch.setenv("CORPUS_CACHE_DIR", str(cache_dir))

    dl = _fake_downloader_factory(remote_dir, calls)
    p1 = ensure_runtime_corpus(prefer_local_workspace=False, downloader=dl)
    assert p1.source == "hf_downloaded"
    assert p1.manifest_revision == "abc1234"
    assert "chunks/canonical_chunks.jsonl@abc1234" in calls
    assert "chunks/clause_evidence_index.json@abc1234" in calls

    # Second call validates SHA-256 cache and skips re-downloading chunk files
    calls.clear()
    p2 = ensure_runtime_corpus(prefer_local_workspace=False, downloader=dl)
    assert p2.source == "hf_cache"
    assert calls == ["manifest.json@abc1234"]


def test_hf_loader_rejects_tampered_checksum(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    remote_dir = tmp_path / "remote"
    cache_dir = tmp_path / "cache"
    _, calls = _make_fake_hf_remote(remote_dir)

    # Corrupt canonical file AFTER manifest hash was computed (same length, bad byte)
    canon = remote_dir / "chunks" / "canonical_chunks.jsonl"
    raw = bytearray(canon.read_bytes())
    raw[0] = ord("X")
    canon.write_bytes(bytes(raw))

    monkeypatch.setenv("HF_TOKEN", "hf_dummyReadOnlyToken12345")
    monkeypatch.setenv("HF_CORPUS_REPO_ID", "demo/finbase-rag-private-corpus")
    monkeypatch.setenv("CORPUS_CACHE_DIR", str(cache_dir))

    with pytest.raises(CorpusLoadError, match="SHA-256"):
        ensure_runtime_corpus(prefer_local_workspace=False, downloader=_fake_downloader_factory(remote_dir, calls))


def test_hf_loader_fails_closed_on_missing_token_and_redacts_auth_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setenv("HF_CORPUS_REPO_ID", "demo/finbase-rag-private-corpus")
    monkeypatch.setenv("CORPUS_CACHE_DIR", str(tmp_path / "empty_cache"))

    with pytest.raises(CorpusLoadError, match="HF_TOKEN"):
        ensure_runtime_corpus(prefer_local_workspace=False)

    # HTTP 401 with token embedded must redact token cleanly
    secret = "hf_superSecretTokenABC987654"
    monkeypatch.setenv("HF_TOKEN", secret)
    with pytest.raises(CorpusLoadError) as exc_info:
        ensure_runtime_corpus(
            prefer_local_workspace=False,
            downloader=_fake_downloader_factory(tmp_path, [], fail_with=RuntimeError(f"401 Unauthorized using {secret}")),
        )
    assert secret not in str(exc_info.value)
    assert "401" in str(exc_info.value)
    assert secret not in redact_secrets(f"err {secret} gsk_secretXYZ123")


def test_evidence_expander_uses_synthetic_index_and_keeps_malformed_flag(tmp_path: Path) -> None:
    remote_dir = tmp_path / "remote"
    _make_fake_hf_remote(remote_dir)
    idx_path = remote_dir / "chunks" / "clause_evidence_index.json"

    base = RetrievedChunk(
        chunk_id="canon::sample_1.pdf::section_1::p00",
        text="Generic canonical section.",
        metadata={"source": "sample_1.pdf", "section_id": "Section 1", "page_number": 1, "page_end": 1, "clause_ids": ["SYNTH-CL-001"]},
    )
    out = expand_missing_clause_evidence(
        "What is SYNTH-CL-001?",
        [base],
        evidence_index_path=idx_path,
    )
    assert out[0].retrieval_source == "evidence_expansion"
    assert "₹5,00,0" in out[0].text
    assert "malformed_currency_format:₹5,00,0" in out[0].metadata["anomaly_flags"]


def test_app_displays_redacted_error_when_private_corpus_unavailable() -> None:
    import streamlit as st
    from unittest.mock import patch

    secret = "hf_shouldNeverAppearInUI12345"
    st.cache_resource.clear()
    with patch(
        "src.retrieval.corpus_loader.ensure_runtime_corpus",
        side_effect=CorpusLoadError(f"401 Unauthorized with {secret}"),
    ):
        at = AppTest.from_file(APP_PATH, default_timeout=25).run()
        at.chat_input[0].set_value("What is the FD rate?").run()
        assert not at.exception
        err_text = "\n".join(e.value for e in at.error)
        assert "Private knowledge base unavailable" in err_text
        assert secret not in err_text
        assert "hf_" not in err_text

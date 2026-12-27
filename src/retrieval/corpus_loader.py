"""Secure authenticated loader for the private FinBase Hugging Face Dataset corpus.

Design guarantees:
  - Uses fine-grained read-only `HF_TOKEN` configured via `.env` or Streamlit Secrets.
  - Verifies SHA-256 checksums and exact byte sizes against `manifest.json`.
  - Caches locally in `CORPUS_CACHE_DIR` (`.cache/finbase_corpus` by default) to avoid
    unnecessary repeated downloads.
  - Prefers already-present local corpus files (offline dev / CI) ONLY when they exist
    and pass structural checks; NEVER silently continues with an incomplete or corrupted corpus.
  - Redacts `HF_TOKEN` (`hf_*`) and `GROQ_API_KEY` (`gsk_*`) from every error message.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.config import PROJECT_ROOT, Settings, get_settings

_HF_KEY_RE = re.compile(r"hf_[A-Za-z0-9]{10,}")
_GSK_KEY_RE = re.compile(r"gsk_[A-Za-z0-9_\-]+")

REQUIRED_RUNTIME_FILES = (
    "chunks/canonical_chunks.jsonl",
    "chunks/clause_evidence_index.json",
)


def redact_secrets(message: str, secrets: tuple[str, ...] = ()) -> str:
    """Scrub HF tokens and Groq keys from any error string before logging/raising."""
    cleaned = str(message)
    for sec in secrets:
        if sec and len(sec) >= 6 and sec in cleaned:
            cleaned = cleaned.replace(sec, "[REDACTED_SECRET]")
    cleaned = _HF_KEY_RE.sub("[REDACTED_HF_TOKEN]", cleaned)
    cleaned = _GSK_KEY_RE.sub("[REDACTED_GROQ_KEY]", cleaned)
    return cleaned


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


class CorpusLoadError(RuntimeError):
    """Raised when the private corpus cannot be authenticated, fetched, or verified."""


@dataclass(frozen=True)
class CorpusPaths:
    """Resolved verified local paths for runtime indexing and verbatim evidence expansion."""

    canonical_chunks_path: Path
    clause_evidence_index_path: Path
    raw_pdf_dir: Path | None
    source: str  # "local_workspace" | "hf_cache" | "hf_downloaded"
    manifest_revision: str = ""


def _verify_file_integrity(path: Path, expected_sha256: str, expected_size: int, secrets: tuple[str, ...]) -> None:
    if not path.exists():
        raise CorpusLoadError(f"Expected corpus file is missing: {path.name}")
    actual_size = path.stat().st_size
    if expected_size > 0 and actual_size != expected_size:
        raise CorpusLoadError(
            f"Size mismatch for {path.name}: expected {expected_size} bytes, got {actual_size} bytes."
        )
    if expected_sha256:
        actual_hash = sha256_file(path)
        if actual_hash.lower() != expected_sha256.lower():
            raise CorpusLoadError(
                redact_secrets(
                    f"SHA-256 checksum mismatch for {path.name} — refusing to load tampered or incomplete corpus.",
                    secrets,
                )
            )


def _check_local_workspace(settings: Settings) -> CorpusPaths | None:
    """Return local workspace corpus paths if both required files exist locally (dev/offline mode)."""
    canon = settings.artifacts_dir / "canonical_chunks.jsonl"
    clause_idx = settings.artifacts_dir / "clause_evidence_index.json"
    if canon.exists() and canon.stat().st_size > 0 and clause_idx.exists() and clause_idx.stat().st_size > 0:
        pdf_dir = settings.raw_pdf_dir if settings.raw_pdf_dir.exists() and any(settings.raw_pdf_dir.glob("*.pdf")) else None
        return CorpusPaths(
            canonical_chunks_path=canon,
            clause_evidence_index_path=clause_idx,
            raw_pdf_dir=pdf_dir,
            source="local_workspace",
            manifest_revision="local",
        )
    return None


def _cache_matches_manifest(cache_dir: Path, manifest: dict[str, Any], secrets: tuple[str, ...]) -> bool:
    """Return True only when all required runtime files exist in cache and match SHA-256 checksums."""
    files_meta = manifest.get("files") or {}
    for rel in REQUIRED_RUNTIME_FILES:
        meta = files_meta.get(rel)
        if not meta:
            return False
        fp = cache_dir / rel
        try:
            _verify_file_integrity(fp, str(meta.get("sha256", "")), int(meta.get("size_bytes", 0)), secrets)
        except CorpusLoadError:
            return False
    return True


def _download_from_hf(
    repo_id: str,
    hf_token: str,
    revision: str,
    cache_dir: Path,
    required_files: tuple[str, ...] = REQUIRED_RUNTIME_FILES,
    downloader: Any = None,
) -> CorpusPaths:
    """Authenticate with Hugging Face Hub, download manifest + runtime files, and verify SHA-256."""
    secrets = (hf_token, os.getenv("GROQ_API_KEY", ""))
    if downloader is None:
        from huggingface_hub import hf_hub_download

        downloader = hf_hub_download

    cache_dir.mkdir(parents=True, exist_ok=True)

    # 1) Fetch manifest first to determine exact SHA-256 checksums
    try:
        manifest_path_s = downloader(
            repo_id=repo_id,
            filename="manifest.json",
            repo_type="dataset",
            token=hf_token,
            revision=revision,
            local_dir=str(cache_dir),
        )
    except Exception as exc:
        safe = redact_secrets(str(exc), secrets)
        low = safe.lower()
        if "401" in safe or "unauthorized" in low:
            raise CorpusLoadError(
                "Hugging Face authentication failed (HTTP 401). Check your fine-grained read-only HF_TOKEN."
            ) from None
        if "403" in safe or "forbidden" in low:
            raise CorpusLoadError(
                "Access denied to private Hugging Face dataset (HTTP 403). Ensure HF_TOKEN grants read access to this repo."
            ) from None
        if "404" in safe or "not found" in low or "repository not found" in low:
            raise CorpusLoadError(
                f"Private Hugging Face dataset '{repo_id}' (revision '{revision}') was not found (HTTP 404)."
            ) from None
        raise CorpusLoadError(f"Failed to download corpus manifest from Hugging Face: {safe}") from None

    manifest_path = Path(manifest_path_s)
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise CorpusLoadError(f"Invalid manifest.json in private corpus: {redact_secrets(str(exc), secrets)}") from None

    files_meta = manifest.get("files") or {}
    for rel in required_files:
        if rel not in files_meta:
            raise CorpusLoadError(f"manifest.json is missing required runtime entry: {rel}")

    # 2) Skip re-downloading if cached files already pass SHA-256 verification
    if _cache_matches_manifest(cache_dir, manifest, secrets):
        return CorpusPaths(
            canonical_chunks_path=cache_dir / "chunks/canonical_chunks.jsonl",
            clause_evidence_index_path=cache_dir / "chunks/clause_evidence_index.json",
            raw_pdf_dir=None,
            source="hf_cache",
            manifest_revision=revision,
        )

    # 3) Download missing/outdated runtime files and verify every checksum strictly
    for rel in required_files:
        meta = files_meta[rel]
        try:
            dl_path = Path(
                downloader(
                    repo_id=repo_id,
                    filename=rel,
                    repo_type="dataset",
                    token=hf_token,
                    revision=revision,
                    local_dir=str(cache_dir),
                )
            )
        except Exception as exc:
            safe = redact_secrets(str(exc), secrets)
            raise CorpusLoadError(f"Failed to download required corpus file '{rel}': {safe}") from None

        _verify_file_integrity(
            dl_path,
            expected_sha256=str(meta.get("sha256", "")),
            expected_size=int(meta.get("size_bytes", 0)),
            secrets=secrets,
        )

    return CorpusPaths(
        canonical_chunks_path=cache_dir / "chunks/canonical_chunks.jsonl",
        clause_evidence_index_path=cache_dir / "chunks/clause_evidence_index.json",
        raw_pdf_dir=None,
        source="hf_downloaded",
        manifest_revision=revision,
    )


def ensure_runtime_corpus(
    settings: Settings | None = None,
    prefer_local_workspace: bool = True,
    downloader: Any = None,
) -> CorpusPaths:
    """Resolve and verify runtime corpus files, failing closed if missing or unauthenticated.

    Order:
      1. Local workspace artifacts (`artifacts/canonical_chunks.jsonl` +
         `artifacts/clause_evidence_index.json`) when `prefer_local_workspace=True`.
      2. Authenticated private Hugging Face Dataset download/cache using `HF_TOKEN` +
         `HF_CORPUS_REPO_ID` (+ optional `HF_CORPUS_REVISION`, `CORPUS_CACHE_DIR`).
      3. Raise `CorpusLoadError` (never silently continue with an incomplete corpus).
    """
    cfg = settings or get_settings()
    if prefer_local_workspace:
        local = _check_local_workspace(cfg)
        if local is not None:
            return local

    hf_token = (os.getenv("HF_TOKEN") or "").strip()
    repo_id = (os.getenv("HF_CORPUS_REPO_ID") or "").strip()
    revision = (os.getenv("HF_CORPUS_REVISION") or "main").strip() or "main"
    cache_env = (os.getenv("CORPUS_CACHE_DIR") or ".cache/finbase_corpus").strip()
    cache_dir = Path(cache_env) if Path(cache_env).is_absolute() else (PROJECT_ROOT / cache_env)

    # Allow offline reuse of an already SHA-256-verified local cache even if network is absent
    manifest_cached = cache_dir / "manifest.json"
    if manifest_cached.exists() and not hf_token:
        try:
            manifest = json.loads(manifest_cached.read_text(encoding="utf-8"))
            if _cache_matches_manifest(cache_dir, manifest, ()):
                return CorpusPaths(
                    canonical_chunks_path=cache_dir / "chunks/canonical_chunks.jsonl",
                    clause_evidence_index_path=cache_dir / "chunks/clause_evidence_index.json",
                    raw_pdf_dir=None,
                    source="hf_cache",
                    manifest_revision=revision,
                )
        except Exception:
            pass

    if not hf_token:
        raise CorpusLoadError(
            "Private corpus is not available locally and HF_TOKEN is not configured. "
            "Set a fine-grained read-only HF_TOKEN and HF_CORPUS_REPO_ID in .env or Streamlit Cloud Secrets."
        )
    if not repo_id:
        raise CorpusLoadError(
            "HF_CORPUS_REPO_ID is not configured. Set it to your private Hugging Face dataset "
            "repository ID (e.g., '<username>/finbase-rag-private-corpus')."
        )

    return _download_from_hf(
        repo_id=repo_id,
        hf_token=hf_token,
        revision=revision,
        cache_dir=cache_dir,
        downloader=downloader,
    )

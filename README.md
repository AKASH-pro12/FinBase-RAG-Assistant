# FinBase Grounded RAG Customer Support Assistant

A production-minded Retrieval-Augmented Generation (RAG) customer-support system built over the six FinBase policy manuals (`sample_1.pdf`–`sample_6.pdf`, 152 pages total). It preserves exact financial values and tables, detects malformed currency formatting without guessing, separates explicit product exclusions from out-of-scope abstentions, surfaces cross-section policy contradictions, validates citations and numbers post-generation, and exposes a clean Streamlit chat interface.

---

## Live Demo

- **[🚀 Try the Live Application](https://finbase-rag-assistant-arth.streamlit.app/)**
- **GitHub Repository:** https://github.com/AKASH-pro12/FinBase-RAG-Assistant

---

## Architecture

```mermaid
flowchart LR
    PDFs["6 FinBase PDFs<br/>(152 pages)"] --> EXT["Font- & Table-Aware<br/>Extractor (PyMuPDF + pdfplumber)"]
    EXT --> CLN["Conservative Cleaner<br/>(■ → ₹, Anomaly Flags)"]
    CLN --> CHK["Canonical Chunker<br/>(815 → 103 chunks, 87.4% reduction)"]
    CHK --> CHROMA["ChromaDB Dense<br/>(BAAI/bge-small-en-v1.5)"]
    CHK --> BM25["BM25 Sparse Index<br/>(bm25_index.json)"]

    Q["User Question +<br/>Chat History"] --> RW["Follow-Up Query Rewriter<br/>(Groq LLM, temp=0.0)"]
    RW --> HYB["Hybrid Retriever (RRF)<br/>Dense + BM25 + Gate"]
    CHROMA --> HYB
    BM25 --> HYB
    HYB --> EXP["Clause Evidence Expander<br/>(clause_evidence_index.json via<br/>corpus_loader.py / private HF Dataset)"]
    EXP --> GEN["Grounded LLM Generator<br/>(Groq + openai/gpt-oss-120b, temp=0.0)"]
    GEN --> VER["Verifier & Guardrails<br/>(Citations, Numbers, Row Bleed,<br/>Malformed Warnings, Conflicts)"]
    VER --> UI["Streamlit Support UI<br/>(ANSWERED / EXCLUDED / ABSTAINED)"]
```

---

## Application Screenshot

![FinBase Customer Support Assistant Landing Page](docs/screenshots/finbase_app_landing.png)

*Captured from the locally running Streamlit app (`http://localhost:8501`) with no live Groq call triggered.*

---

## Repository Structure

```text
ARTH-FinTech-RAG/
├── app.py                              # Phase 5 Streamlit customer-support app
├── requirements.txt                    # CPU-only PyTorch + lightweight dependencies
├── .env.example                        # Safe environment variable template
├── .streamlit/
│   ├── config.toml                     # FinTech theme & headless server config
│   └── secrets.toml.example            # Safe Streamlit Community Cloud secrets template
├── data/raw_pdfs/                      # Local only (excluded from public Git; hosted in private HF Dataset)
├── src/
│   ├── config.py                       # Central catalog & settings (default model & RRF config)
│   ├── schemas.py                      # Typed dataclasses across all phases
│   ├── ingestion/                      # Phase 1: extractor, cleaner, chunker, audit, indexer
│   ├── retrieval/                      # Phase 2 + 4.1 + Option B: embeddings, ChromaDB, BM25, RRF, corpus loader, evidence expander
│   ├── generation/                     # Phase 3 + 4.1: Groq client, grounded prompts, pipeline, verifier
│   ├── evaluation/                     # Phase 2–4.1 evaluation scripts (eval_dataset.json hosted in private HF Dataset)
│   └── ui/helpers.py                   # Phase 5 pure UI presentation & secret-redaction helpers
├── tests/                              # 65 passed pytest checks across Phases 1–6 & Option B
└── artifacts/                          # Approved public evaluation summaries & audit reports only (private corpus/logs in HF Dataset)
```

---

## Installation

```powershell
# 1. Create and activate a Python 3.11+ virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1

# 2. Install CPU-friendly dependencies
pip install -r requirements.txt

# 3. Place the 6 supplied FinBase PDFs locally (excluded from Git; no explicit redistribution license)
#    data/raw_pdfs/sample_1.pdf .. data/raw_pdfs/sample_6.pdf
#    Required for Phase 1 re-ingestion, Phase 4.1 verbatim clause expansion, and local expansion tests.

# 4. Copy the safe environment template and add your real Groq API key
Copy-Item .env.example .env
```

---

## Environment Variables

Configure these in `.env` (local) or Streamlit Community Cloud Secrets (never commit real keys):

| Variable | Default | Description |
| --- | --- | --- |
| `GROQ_API_KEY` | *(required)* | Groq API key for grounded generation and follow-up rewriting |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Active Groq chat model ID |
| `GROQ_TEMPERATURE` | `0.0` | Deterministic generation temperature |
| `GROQ_MAX_TOKENS` | `1536` | Completion budget (sized for `openai/gpt-oss-120b` reasoning tokens) |
| `HF_TOKEN` | *(required on fresh deploy)* | Fine-grained **read-only** Hugging Face token scoped to the private corpus dataset |
| `HF_CORPUS_REPO_ID` | *(required on fresh deploy)* | Private HF dataset ID (e.g., `<username>/finbase-rag-private-corpus`) |
| `HF_CORPUS_REVISION` | `main` | Optional pinned commit SHA/branch for reproducible corpus versioning |
| `CORPUS_CACHE_DIR` | `.cache/finbase_corpus` | Local verified cache directory (gitignored) |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | CPU-friendly 384-dim dense embedding model |
| `TOP_K_DENSE` / `TOP_K_BM25` / `TOP_K_FINAL` | `10` / `10` / `5` | Candidate pool & final hybrid context sizes |
| `RRF_K` | `60` | Reciprocal Rank Fusion smoothing constant |
| `MIN_DENSE_SIMILARITY` / `MIN_BM25_SCORE` | `0.62` / `8.0` | Conservative pre-LLM relevance gate |

---

## Running the Project

```powershell
# Run the Streamlit app
.venv\Scripts\streamlit.exe run app.py

# Run the complete pytest suite (offline HF cache safe)
$env:HF_HUB_OFFLINE = "1"
.venv\Scripts\python.exe -m pytest -v

# Optional: rebuild ChromaDB + BM25 indexes from canonical_chunks.jsonl
# (app.py also triggers this automatically if indexes are missing on first launch)
.venv\Scripts\python.exe -m src.ingestion.indexer

# Inspect active Groq model IDs (never prints your API key)
.venv\Scripts\python.exe -m src.generation.llm_client --list-models
```

Evaluation scripts (preserve existing reports; save separately when rerunning):
- Phase 4 full evaluation: `python -m src.evaluation.phase4_eval --pace 2.0`
- Phase 4.1 targeted verification: `python -m src.evaluation.phase4_1_final_verify`

---

## Measured Evaluation Results

Only the approved public summary and audit reports (`ingestion_audit.json`, `indexing_stats.json`, `retrieval_eval_phase2.json`, `eval_report.json`, and `eval_report_phase4_run1.json`) are committed in `artifacts/`. Raw PDFs, derived chunk files (`canonical_chunks.jsonl`, `naive_chunks.jsonl`), `clause_evidence_index.json`, `eval_dataset.json`, and the 8 per-question evaluation JSON files are hosted separately in the private Hugging Face Dataset.

### Phase 1 — Ingestion & Data Quality (`artifacts/ingestion_audit.json`)
- **6 PDFs / 152 pages**, **0 extraction failures**
- **686 / 686** ZapfDingbats rupee glyphs normalized to `₹` (**0 residual square glyphs**)
- **9** cross-page tables stitched (`110 → 101` logical tables)
- **600 FAQs** deduplicated into **60** canonical FAQ chunks (`815 → 103` total chunks, **87.4%** reduction)
- **2 unique malformed amounts preserved & flagged:** `₹5,00,0` (`sample_4.pdf`, p. 8) and `₹1,00,0` (`sample_5.pdf`, p. 9)
- **3 documented cross-section conflicts preserved** verbatim

### Phase 4 — Retrieval Comparison (`artifacts/eval_report.json`, 34 standalone in-scope queries)
*Each query targets one grounded fact/clause/row, so binary `Recall@K` equals `Hit@K`.*

| Strategy | Hit@1 / R@1 | Hit@3 / R@3 | Hit@5 / R@5 | MRR | Avg Latency |
| --- | ---: | ---: | ---: | ---: | ---: |
| `naive_dense` | 0.5588 | 0.5882 | 0.6765 | 0.5941 | 38.55 ms |
| `canonical_dense` | 0.7059 | 0.8529 | 0.9412 | 0.7838 | 35.37 ms |
| **`canonical_hybrid` (RRF)** | **0.8824** | **0.9412** | **0.9706** | **0.9142** | **36.37 ms** |

### Phase 4 Run 2 — End-to-End Live RAG (`openai/gpt-oss-120b`, 43 queries)
- **Automated metrics (`artifacts/eval_report.json`):**
  - API errors: `0/43`
  - Overall status accuracy: **`95.35%`** (`41/43`)
  - Strict automated critical-fact match: `74.42%` (`32/43`) *(includes `U+202F %` spacing and `[Citation: ...]` prefix false negatives fixed in Phase 4.1)*
  - Citation accuracy (parsed citations): **`100%`** (`49/49` valid, `0` invalid); case pass rate: `83.78%` (`31/37`)
  - Numeric verification pass rate: **`97.30%`** (`36/37`) *(sole flag: `EV-14` echoing user query `₹7,500`)*
  - Table-row grounding (automated): `80.00%` (`8/10`) | Conflict preservation (automated substring): `33.33%` (`1/3`, lowered by `U+202F %` spacing) | Multi-turn follow-ups (automated): `66.67%` (`2/3`)
  - Cross-page tables: **`5/5`** | Malformed values: **`2/2`** | Exclusions: **`4/4`** | Abstentions: **`6/6`**
  - Avg latency: `11,435.7 ms` (`11,247.6 ms` LLM) | Avg tokens/query: `2,180.5` (`1,816.1` prompt + `364.5` completion)
- **Separate manual semantic review (all 43/43 answers inspected verbatim):**
  - Fully semantically correct: **`35/43`** (`81.40%`)
  - Correct with minor caveat/omission: **`5/43`** (`11.63%`: `EV-03`, `EV-11`, `EV-12`, `EV-23`, `EV-25`)
  - Incomplete / false abstention: **`3/43`** (`6.98%`: `EV-05`, `EV-10`, `EV-28`)
  - Table-row bleed observed manually: **`0/43`** | Malformed-value guessing: **`0/43`**

### Phase 4.1 — Targeted Fixes & Verification Status
Implemented in `src/retrieval/evidence_expander.py`, `src/generation/verifier.py`, `src/generation/prompts.py`, `src/generation/rag_pipeline.py`, and `src/config.py`:
- **Live verified fixed (`eval_details/eval_phase4_1_targeted.json` in private HF Dataset, 768-token run):**
  - `EV-05` (`FB-WLTH-015`): answered from actual **`Section 15`, `p. 6`** (`ver=True`, 1 valid cit)
  - `EV-10` (`PAY-ERR-1804`): fixed false abstention → **`U88` (`Mandate Insufficient Balance`)**, **`Section 18`, `p. 7`** (`ver=True`, 1 valid cit)
  - `EV-20` (`SAV-OPS-403`): `₹5,00,0` verbatim + customer warning + valid `[Citation: ...]` (`ver=True`, 1 valid cit)
  - `EV-23` (Loan Cancellation / Reversal Fee): `₹1,00,0` verbatim + customer warning + `3-day cooling period` + **0** `non-refundable` bleed (`ver=True`, 1 valid cit)
- **Pending live verification (blocked by Groq RPD quota exhaustion):**
  - `EV-12-CC-LUXE-FEE-FX`, `EV-25-PL-CONFLICT-FORECLOSURE-18M`, and `EV-28-PL-CODE-PLREG047` hit **`HTTP 429 — Limit 100/100 RPD`** on `openai/gpt-oss-120b` after raising `groq_max_tokens` to `1536` and suppressing duplicate `Index pointer only` tags (`eval_details/eval_phase4_1_final_verification.json` in private HF Dataset). These remain honestly documented as **pending live re-verification** once the Groq daily quota resets — no model substitution was performed.

---

## Known Limitations

1. **Pending live verification:** `EV-12`, `EV-25`, and `EV-28` under `groq_max_tokens=1536` await Groq `openai/gpt-oss-120b` RPD quota reset.
2. **Free-tier Groq latency:** Average ~11.2s/call on `openai/gpt-oss-120b` (dominated by reasoning/queuing time).
3. **Single-chunk retrieval metric:** `EV-22` splits `₹25,000` (`section_2::p00`) and CIBIL `720` (`section_2::p01`) across two chunks; both are retrieved together in top-5 for generation.
4. **Source document anomalies:** `₹1,00,0` (`sample_5.pdf`, p. 9) and `₹5,00,0` (`sample_4.pdf`, p. 8) are genuine malformed strings in the supplied PDFs and are surfaced verbatim with deterministic warnings rather than guessed.
5. **Query-input echoing:** Strict numeric verification intentionally flags echoed user-supplied amounts (e.g. `₹7,500`) that do not appear verbatim inside retrieved bracket tables (`₹5,001 - ₹10,000`).

---

## Streamlit Community Cloud & GitHub Deployment Readiness

1. **Public GitHub repository (`main` branch):**
   - Only sanitized source code, tests (**65 passed** locally with private corpus cached), configs, screenshot, and approved aggregate evaluation reports are tracked.
   - Verify `.env`, `.streamlit/secrets.toml`, `.venv/`, `.cache/`, `.private_corpus_bundle/`, raw PDFs, derived chunks, and detailed per-question logs remain excluded by `.gitignore`.
2. **Deploy on Streamlit Community Cloud:**
   - Main file path: `app.py`
   - Dependencies: `requirements.txt` (uses CPU-only PyTorch index for lightweight installs)
   - App theme & server defaults: `.streamlit/config.toml`
   - **Secrets:** copy keys from `.streamlit/secrets.toml.example` into **App Settings → Secrets** (`GROQ_API_KEY`, `GROQ_MODEL="openai/gpt-oss-120b"`, `GROQ_MAX_TOKENS="1536"`, fine-grained read-only `HF_TOKEN`, and `HF_CORPUS_REPO_ID`).
   - **Private corpus architecture (Option B):** No raw PDFs, derived chunk files (`canonical_chunks.jsonl`, `naive_chunks.jsonl`), `clause_evidence_index.json`, `eval_dataset.json`, or per-question answer logs are stored in the public Git repository. On cold start, `src/retrieval/corpus_loader.py` downloads `manifest.json`, `canonical_chunks.jsonl`, and `clause_evidence_index.json` from the private Hugging Face Dataset, verifies SHA-256 checksums, caches them locally, and builds only the production canonical ChromaDB + BM25 indexes via `build_canonical_indexes()`.
   - **Fail-closed security:** If `HF_TOKEN` is missing, authentication fails (HTTP 401/403), the dataset is missing (HTTP 404), or any checksum fails, the app displays a secret-redacted error and refuses to continue with an incomplete corpus.
   - **Cold-start delay note:** On a fresh Streamlit Community Cloud container, the first boot downloads ~2.1 MB from the private HF dataset, downloads `BAAI/bge-small-en-v1.5` (~130 MB CPU weights), installs CPU-only PyTorch (~180 MB), and builds the canonical ChromaDB + BM25 indexes (~10–25 seconds one-time per container rebuild). Subsequent queries reuse the cached `@st.cache_resource` pipeline.
   - **Python version compatibility:** Developed and verified on Python `3.12.1`; compatible with Streamlit Community Cloud's supported Python `3.11`/`3.12` runtimes (you can pin `3.12` in Advanced Settings on deploy).
3. **Secret hygiene:** `.env`, `.streamlit/secrets.toml`, `.cache/`, and `.private_corpus_bundle/` are excluded by `.gitignore`, and all UI/loader error paths redact both `gsk_*` and `hf_*` patterns.

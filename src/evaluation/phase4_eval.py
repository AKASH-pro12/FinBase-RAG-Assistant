"""Phase 4 comprehensive reproducible evaluation harness.

Compares:
  1. Retrieval strategies on the exact same standalone in-scope queries:
     - naive_dense
     - canonical_dense
     - canonical_hybrid (dense + BM25 via RRF)
  2. End-to-end grounded RAG pipeline against the real Groq API:
     - Status accuracy (answered vs excluded vs abstained)
     - Citation accuracy (valid/total citations and strict per-case pass rate)
     - Numeric verification pass rate
     - Table-row grounding accuracy (zero condition bleed)
     - Malformed-value preservation rate (no silent guessing)
     - Conflict preservation rate
     - Automated critical-fact correctness (distinct from manual semantic review)
     - Latency and token usage telemetry

Saves:
  - Summary report: `artifacts/eval_report.json`
  - Detailed per-question results: `artifacts/eval_per_question_phase4.json`

Never overwrites Phase 1–3 benchmark artifacts. Never prints or writes GROQ_API_KEY.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import PROJECT_ROOT, get_settings
from src.generation.llm_client import GroqLLMClient, sanitize_error_message
from src.generation.rag_pipeline import FinBaseRAGPipeline
from src.retrieval.bm25_store import BM25Store
from src.retrieval.embeddings import EmbeddingService
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.vector_store import ChromaVectorStore
from src.schemas import RetrievedChunk

DATASET_PATH = PROJECT_ROOT / "src" / "evaluation" / "eval_dataset.json"
REPORT_PATH = PROJECT_ROOT / "artifacts" / "eval_report.json"
PER_QUESTION_PATH = PROJECT_ROOT / "artifacts" / "eval_per_question_phase4.json"


def _normalize_for_match(text: str) -> str:
    """Normalize harmless Unicode spaces/hyphens for substring evaluation without altering digits."""
    cleaned = (
        text.replace("\u200b", "")
        .replace("\ufeff", "")
        .replace("\u2060", "")
        .replace("\u202f", " ")
        .replace("\u00a0", " ")
        .replace("\u2011", "-")
        .replace("\u2013", "-")
        .lower()
    )
    cleaned = re.sub(r"\s+", " ", cleaned)
    # Normalize harmless spacing around '+' in T+N timelines (e.g. 't + 1' -> 't+1')
    cleaned = re.sub(r"\bt\s*\+\s*(\d+)\b", r"t+\1", cleaned)
    return cleaned


def _strip_citations(text: str) -> str:
    return re.sub(r"[\[\u3010][^\]\u3011]*sample_\d+\.pdf[^\]\u3011]*[\]\u3011]", " ", text, flags=re.IGNORECASE)


def _is_chunk_relevant(chunk: RetrievedChunk, case: dict[str, Any]) -> bool:
    """Fair apples-to-apples relevance check across naive & canonical chunks."""
    if chunk.metadata.get("source") != case["expected_source"]:
        return False
    extra_ids = " ".join(
        str(x)
        for key in ("clause_ids", "faq_ids", "merged_section_ids")
        for x in (chunk.metadata.get(key) or [])
    )
    haystack = _normalize_for_match(f"{chunk.text}\n{extra_ids}")
    for term_group in case["required_retrieval_terms_all"]:
        if not any(_normalize_for_match(term) in haystack for term in term_group):
            return False
    return True


def _metrics_for_runs(per_query: list[dict[str, Any]], ks: tuple[int, ...] = (1, 3, 5)) -> dict[str, Any]:
    n = len(per_query)
    if n == 0:
        return {}
    metrics: dict[str, Any] = {"query_count": n}
    for k in ks:
        hits = sum(
            1 for q in per_query if q["first_relevant_rank"] is not None and q["first_relevant_rank"] <= k
        )
        metrics[f"hit@{k}"] = round(hits / n, 4)
        # Single-target fact/clause benchmark: Recall@K equals fraction of queries with >=1 relevant chunk in top-K.
        metrics[f"recall@{k}"] = round(hits / n, 4)
    mrr = sum(
        (1.0 / q["first_relevant_rank"]) if q["first_relevant_rank"] is not None else 0.0
        for q in per_query
    ) / n
    metrics["mrr"] = round(mrr, 4)
    metrics["avg_latency_ms"] = round(sum(q["latency_ms"] for q in per_query) / n, 2)
    return metrics


def run_retrieval_evaluation(cases: list[dict[str, Any]], top_k: int = 5) -> dict[str, Any]:
    """Evaluate naive_dense, canonical_dense, and canonical_hybrid on the exact same queries."""
    settings = get_settings()
    eval_cases = [c for c in cases if c.get("include_in_retrieval_eval")]

    embedder = EmbeddingService(settings.embedding_model)
    naive_store = ChromaVectorStore(settings.vector_store_dir, settings.chroma_collection_naive)
    canon_store = ChromaVectorStore(settings.vector_store_dir, settings.chroma_collection_canonical)
    bm25_store = BM25Store.load(settings.bm25_index_path)
    hybrid = HybridRetriever(embedder, canon_store, bm25_store, settings=settings)

    runs: dict[str, list[dict[str, Any]]] = {
        "naive_dense": [],
        "canonical_dense": [],
        "canonical_hybrid": [],
    }

    for case in eval_cases:
        q = case["query"]
        # Embed once for fair dense comparison; also measure hybrid end-to-end
        t0 = time.perf_counter()
        q_vec, embed_s = embedder.embed_query(q)
        embed_ms = round(embed_s * 1000.0, 2)
        n_hits = naive_store.query(q_vec, top_k=top_k)
        n_ms = (time.perf_counter() - t0) * 1000.0
        n_rank = next((i for i, h in enumerate(n_hits, 1) if _is_chunk_relevant(h, case)), None)
        runs["naive_dense"].append(
            {
                "id": case["id"],
                "category": case["category"],
                "question_type": case["question_type"],
                "first_relevant_rank": n_rank,
                "top_chunk": n_hits[0].chunk_id if n_hits else None,
                "top_score": n_hits[0].dense_score if n_hits else 0.0,
                "latency_ms": round(n_ms, 2),
                "embed_ms": embed_ms,
            }
        )

        t0 = time.perf_counter()
        c_hits = canon_store.query(q_vec, top_k=top_k)
        c_ms = embed_ms + (time.perf_counter() - t0) * 1000.0
        c_rank = next((i for i, h in enumerate(c_hits, 1) if _is_chunk_relevant(h, case)), None)
        runs["canonical_dense"].append(
            {
                "id": case["id"],
                "category": case["category"],
                "question_type": case["question_type"],
                "first_relevant_rank": c_rank,
                "top_chunk": c_hits[0].chunk_id if c_hits else None,
                "top_score": c_hits[0].dense_score if c_hits else 0.0,
                "latency_ms": round(c_ms, 2),
                "embed_ms": embed_ms,
            }
        )

        h_resp = hybrid.retrieve(q, top_k_final=top_k)
        h_rank = next((i for i, h in enumerate(h_resp.results, 1) if _is_chunk_relevant(h, case)), None)
        runs["canonical_hybrid"].append(
            {
                "id": case["id"],
                "category": case["category"],
                "question_type": case["question_type"],
                "first_relevant_rank": h_rank,
                "top_chunk": h_resp.results[0].chunk_id if h_resp.results else None,
                "top_dense_score": h_resp.top_dense_score,
                "top_bm25_score": h_resp.top_bm25_score,
                "top_rrf_score": h_resp.top_rrf_score,
                "latency_ms": h_resp.retrieval_latency_ms,
                "embed_ms": h_resp.embed_latency_ms,
            }
        )

    naive_store.close()
    canon_store.close()

    q_types = sorted({c["question_type"] for c in eval_cases})
    by_question_type = {
        qt: {
            mode: _metrics_for_runs([r for r in rows if r["question_type"] == qt], ks=(1, 3, 5))
            for mode, rows in runs.items()
        }
        for qt in q_types
    }

    categories = sorted({c["category"] for c in eval_cases})
    by_category = {
        cat: {
            mode: _metrics_for_runs([r for r in rows if r["category"] == cat], ks=(1, 3, 5))
            for mode, rows in runs.items()
        }
        for cat in categories
    }

    failures = {
        mode: [r for r in rows if r["first_relevant_rank"] is None or r["first_relevant_rank"] > 3]
        for mode, rows in runs.items()
    }

    return {
        "query_count": len(eval_cases),
        "query_ids": [c["id"] for c in eval_cases],
        "metric_note": (
            "Each query targets a single grounded policy fact/clause/row; binary Recall@K equals "
            "the fraction of queries with at least one relevant chunk within top-K. All three "
            "strategies were executed on the exact same standalone query list."
        ),
        "overall_metrics": {mode: _metrics_for_runs(rows, ks=(1, 3, 5)) for mode, rows in runs.items()},
        "by_question_type": by_question_type,
        "by_category": by_category,
        "failures_or_rank_gt_3": failures,
        "per_query": runs,
    }


def _evaluate_answer_automated(case: dict[str, Any], actual_status: str, answer: str, ver: dict[str, Any] | None) -> dict[str, Any]:
    """Deterministic automated checks (distinct from human/manual semantic review)."""
    status_match = actual_status == case["expected_status"]
    prose = _strip_citations(_normalize_for_match(answer))

    critical_facts = case.get("critical_facts") or []
    matched_facts = [f for f in critical_facts if _normalize_for_match(f) in prose]
    missing_facts = [f for f in critical_facts if _normalize_for_match(f) not in prose]
    all_facts_present = len(missing_facts) == 0

    forbidden = case.get("forbidden_terms") or []
    triggered_forbidden = [t for t in forbidden if _normalize_for_match(t) in prose]

    malformed_forbidden = case.get("malformed_guesses_forbidden") or []
    triggered_malformed_guess = [t for t in malformed_forbidden if _normalize_for_match(t) in prose]

    # Check if row-bleed warning fired in verifier
    row_bleed_notes = [n for n in (ver.get("notes") or []) if "bleed" in n.lower()] if ver else []

    auto_correct = status_match and all_facts_present and not triggered_forbidden and not triggered_malformed_guess

    return {
        "status_match": status_match,
        "critical_facts_matched": matched_facts,
        "critical_facts_missing": missing_facts,
        "all_critical_facts_present": all_facts_present,
        "forbidden_terms_found": triggered_forbidden,
        "malformed_guesses_found": triggered_malformed_guess,
        "verifier_row_bleed_warnings": row_bleed_notes,
        "automated_answer_correct": auto_correct,
        "manual_semantic_review": "pending_manual_review",
    }


def _compact_chunk(ch: RetrievedChunk) -> dict[str, Any]:
    m = ch.metadata
    return {
        "chunk_id": ch.chunk_id,
        "source": m.get("source"),
        "section_id": m.get("section_id"),
        "page_number": m.get("page_number"),
        "page_end": m.get("page_end"),
        "content_type": m.get("content_type"),
        "dense_score": ch.dense_score,
        "bm25_score": ch.bm25_score,
        "rrf_score": ch.rrf_score,
        "retrieval_source": ch.retrieval_source,
        "anomaly_flags": m.get("anomaly_flags") or [],
    }


def compute_e2e_metrics(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute transparent automated end-to-end RAG metrics from per-question outputs."""
    n = len(results)
    if n == 0:
        return {}

    answered_or_excluded = [r for r in results if r["expected_status"] in ("answered", "excluded")]
    excluded_cases = [r for r in results if r["expected_status"] == "excluded"]
    oos_cases = [r for r in results if r["expected_status"] == "abstained"]
    table_bleed_cases = [r for r in results if "table_row_bleed" in r.get("tags", [])]
    malformed_cases = [r for r in results if "malformed_value" in r.get("tags", [])]
    conflict_cases = [r for r in results if "conflicting_policy" in r.get("tags", [])]
    followup_cases = [r for r in results if "multi_turn_followup" in r.get("tags", [])]
    cross_page_cases = [r for r in results if "cross_page_table" in r.get("tags", [])]

    total_valid_cits = sum(r["verification"]["valid_citation_count"] for r in answered_or_excluded if r.get("verification"))
    total_invalid_cits = sum(r["verification"]["invalid_citation_count"] for r in answered_or_excluded if r.get("verification"))
    total_cits = total_valid_cits + total_invalid_cits

    cases_cit_pass = sum(
        1
        for r in answered_or_excluded
        if r.get("verification")
        and r["verification"]["valid_citation_count"] >= 1
        and r["verification"]["invalid_citation_count"] == 0
    )
    cases_num_pass = sum(
        1
        for r in answered_or_excluded
        if r.get("verification") and len(r["verification"]["unverified_numbers"]) == 0
    )
    cases_ver_pass = sum(
        1 for r in answered_or_excluded if r.get("verification") and r["verification"]["passed"]
    )

    def _rate(num: int, den: int) -> float | None:
        return round(num / den, 4) if den > 0 else None

    llm_latencies = [r["latency_ms"]["llm"] for r in results if r["latency_ms"]["llm"] > 0]
    total_tokens = sum(r["tokens"]["total"] for r in results)
    total_prompt_tokens = sum(r["tokens"]["prompt"] for r in results)
    total_completion_tokens = sum(r["tokens"]["completion"] for r in results)

    return {
        "total_cases": n,
        "errors": sum(1 for r in results if r["actual_status"] == "error"),
        "overall_status_accuracy": _rate(sum(1 for r in results if r["automated_checks"]["status_match"]), n),
        "answer_correctness_automated": _rate(
            sum(1 for r in results if r["automated_checks"]["automated_answer_correct"]), n
        ),
        "answer_correctness_automated_numerator_denominator": (
            f"{sum(1 for r in results if r['automated_checks']['automated_answer_correct'])}/{n}"
        ),
        "citation_accuracy_per_citation": _rate(total_valid_cits, total_cits),
        "citation_counts": {"valid": total_valid_cits, "invalid": total_invalid_cits, "total": total_cits},
        "citation_case_pass_rate": _rate(cases_cit_pass, len(answered_or_excluded)),
        "numeric_verification_pass_rate": _rate(cases_num_pass, len(answered_or_excluded)),
        "verification_overall_pass_rate": _rate(cases_ver_pass, len(answered_or_excluded)),
        "table_row_grounding_accuracy": _rate(
            sum(
                1
                for r in table_bleed_cases
                if r["automated_checks"]["all_critical_facts_present"]
                and not r["automated_checks"]["forbidden_terms_found"]
                and not r["automated_checks"]["verifier_row_bleed_warnings"]
            ),
            len(table_bleed_cases),
        ),
        "table_row_grounding_counts": f"{sum(1 for r in table_bleed_cases if r['automated_checks']['all_critical_facts_present'] and not r['automated_checks']['forbidden_terms_found'] and not r['automated_checks']['verifier_row_bleed_warnings'])}/{len(table_bleed_cases)}",
        "malformed_value_handling_rate": _rate(
            sum(
                1
                for r in malformed_cases
                if r["automated_checks"]["all_critical_facts_present"]
                and not r["automated_checks"]["malformed_guesses_found"]
            ),
            len(malformed_cases),
        ),
        "malformed_value_counts": f"{sum(1 for r in malformed_cases if r['automated_checks']['all_critical_facts_present'] and not r['automated_checks']['malformed_guesses_found'])}/{len(malformed_cases)}",
        "conflict_preservation_rate": _rate(
            sum(1 for r in conflict_cases if r["automated_checks"]["all_critical_facts_present"]),
            len(conflict_cases),
        ),
        "conflict_counts": f"{sum(1 for r in conflict_cases if r['automated_checks']['all_critical_facts_present'])}/{len(conflict_cases)}",
        "cross_page_table_accuracy": _rate(
            sum(1 for r in cross_page_cases if r["automated_checks"]["automated_answer_correct"]),
            len(cross_page_cases),
        ),
        "abstention_accuracy": _rate(
            sum(1 for r in oos_cases if r["actual_status"] == "abstained"), len(oos_cases)
        ),
        "abstention_counts": f"{sum(1 for r in oos_cases if r['actual_status'] == 'abstained')}/{len(oos_cases)}",
        "exclusion_accuracy": _rate(
            sum(1 for r in excluded_cases if r["actual_status"] == "excluded"), len(excluded_cases)
        ),
        "exclusion_counts": f"{sum(1 for r in excluded_cases if r['actual_status'] == 'excluded')}/{len(excluded_cases)}",
        "multi_turn_followup_accuracy": _rate(
            sum(1 for r in followup_cases if r["automated_checks"]["automated_answer_correct"]),
            len(followup_cases),
        ),
        "followup_counts": f"{sum(1 for r in followup_cases if r['automated_checks']['automated_answer_correct'])}/{len(followup_cases)}",
        "latency_ms": {
            "avg_total": round(sum(r["latency_ms"]["total"] for r in results) / n, 2),
            "avg_retrieval": round(sum(r["latency_ms"]["retrieval"] for r in results) / n, 2),
            "avg_llm": round(sum(llm_latencies) / max(1, len(llm_latencies)), 2),
        },
        "tokens": {
            "total": total_tokens,
            "total_prompt": total_prompt_tokens,
            "total_completion": total_completion_tokens,
            "avg_total_per_query": round(total_tokens / n, 1),
            "avg_prompt_per_query": round(total_prompt_tokens / n, 1),
            "avg_completion_per_query": round(total_completion_tokens / n, 1),
        },
    }


def run_live_e2e_evaluation(
    cases: list[dict[str, Any]],
    pace_seconds: float = 2.0,
) -> list[dict[str, Any]]:
    """Run all evaluation dataset cases through the live FinBaseRAGPipeline + Groq API."""
    settings = get_settings()
    pipeline = FinBaseRAGPipeline.from_defaults(settings=settings)
    results: list[dict[str, Any]] = []
    history_map: dict[str, list[dict[str, str]]] = {}

    for idx, case in enumerate(cases, 1):
        history = None
        if case.get("history_from_id"):
            history = history_map.get(case["history_from_id"])

        if idx > 1 and pace_seconds > 0:
            time.sleep(pace_seconds)

        resp = pipeline.ask(case["query"], history=history)
        history_map[case["id"]] = [
            {"role": "user", "content": case["query"]},
            {"role": "assistant", "content": resp.answer},
        ]

        safe_answer = sanitize_error_message(resp.answer, settings.groq_api_key)
        ver = resp.verification.to_dict() if resp.verification else None
        checks = _evaluate_answer_automated(case, resp.status, safe_answer, ver)

        record = {
            "id": case["id"],
            "category": case["category"],
            "question_type": case["question_type"],
            "tags": case.get("tags", []),
            "query": case["query"],
            "rewritten_query": resp.rewritten_query,
            "expected_status": case["expected_status"],
            "actual_status": resp.status,
            "expected_source": case["expected_source"],
            "expected_section": case["expected_section"],
            "expected_page_span": case["expected_page_span"],
            "expected_answer": case["expected_answer"],
            "actual_answer": safe_answer,
            "model_name": resp.model_name,
            "gate_reason": resp.gate_reason,
            "citations": [c.to_dict() for c in resp.citations],
            "verification": ver,
            "automated_checks": checks,
            "retrieved_chunks": [_compact_chunk(ch) for ch in resp.retrieved_chunks],
            "latency_ms": {
                "rewrite": resp.rewrite_latency_ms,
                "embed": resp.embed_latency_ms,
                "retrieval": resp.retrieval_latency_ms,
                "llm": resp.llm_latency_ms,
                "total": resp.total_latency_ms,
            },
            "tokens": {
                "prompt": resp.prompt_tokens,
                "completion": resp.completion_tokens,
                "total": resp.prompt_tokens + resp.completion_tokens,
            },
        }
        results.append(record)

        # Checkpoint incrementally
        PER_QUESTION_PATH.write_text(
            json.dumps(
                {
                    "evaluation_date_utc": datetime.now(timezone.utc).isoformat(),
                    "model_name": settings.groq_model,
                    "completed_count": len(results),
                    "total_count": len(cases),
                    "results": results,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        print(
            f"[{idx:02d}/{len(cases)}] {case['id']} | status={resp.status}(exp={case['expected_status']}) "
            f"| auto_ok={checks['automated_answer_correct']} "
            f"| ver={ver['passed'] if ver else None} "
            f"| cits={ver['valid_citation_count'] if ver else 0}ok/{ver['invalid_citation_count'] if ver else 0}bad "
            f"| forb={checks['forbidden_terms_found']} | miss={checks['critical_facts_missing']} "
            f"| {resp.total_latency_ms:.0f}ms | {resp.prompt_tokens + resp.completion_tokens}tok",
            flush=True,
        )

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 4 comprehensive evaluation.")
    parser.add_argument("--skip-live", action="store_true", help="Run retrieval evaluation only.")
    parser.add_argument("--pace", type=float, default=2.0, help="Seconds to wait between live Groq calls.")
    parser.add_argument("--reverify-existing", action="store_true", help="Re-run deterministic verifier & automated checks on existing per-question JSON.")
    parser.add_argument("--aggregate-only", action="store_true", help="Rebuild eval_report.json from existing per-question JSON + fresh retrieval eval.")
    args = parser.parse_args()

    settings = get_settings()
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    cases = dataset["cases"]

    print(f"Loaded {len(cases)} evaluation cases from {DATASET_PATH.name}")
    print("Running retrieval evaluation (naive_dense vs canonical_dense vs canonical_hybrid)...", flush=True)
    retrieval_report = run_retrieval_evaluation(cases, top_k=settings.top_k_final)
    print(json.dumps(retrieval_report["overall_metrics"], indent=2), flush=True)

    e2e_results: list[dict[str, Any]] = []
    e2e_metrics: dict[str, Any] = {}
    if args.aggregate_only and PER_QUESTION_PATH.exists():
        saved = json.loads(PER_QUESTION_PATH.read_text(encoding="utf-8"))
        e2e_results = saved["results"]
        e2e_metrics = compute_e2e_metrics(e2e_results)
    elif not args.skip_live:
        llm_client = GroqLLMClient(settings=settings)
        if not llm_client.is_configured:
            raise SystemExit("GROQ_API_KEY is not configured; pass --skip-live for retrieval-only eval.")
        print(f"\nRunning live end-to-end RAG evaluation with model={settings.groq_model}...", flush=True)
        e2e_results = run_live_e2e_evaluation(cases, pace_seconds=args.pace)
        e2e_metrics = compute_e2e_metrics(e2e_results)

    failures_e2e = [
        {
            "id": r["id"],
            "question_type": r["question_type"],
            "expected_status": r["expected_status"],
            "actual_status": r["actual_status"],
            "missing_facts": r["automated_checks"]["critical_facts_missing"],
            "forbidden_terms_found": r["automated_checks"]["forbidden_terms_found"],
            "malformed_guesses_found": r["automated_checks"]["malformed_guesses_found"],
            "unverified_numbers": (r["verification"] or {}).get("unverified_numbers", []),
            "invalid_citations": (r["verification"] or {}).get("invalid_citation_count", 0),
            "verifier_notes": (r["verification"] or {}).get("notes", []),
        }
        for r in e2e_results
        if (not r["automated_checks"]["automated_answer_correct"])
        or (r["verification"] and not r["verification"]["passed"])
    ]

    report = {
        "evaluation_date_utc": datetime.now(timezone.utc).isoformat(),
        "phase": "Phase 4: Comprehensive RAG Evaluation and Optimization",
        "configuration": {
            "llm_model": settings.groq_model,
            "temperature": settings.groq_temperature,
            "max_tokens": settings.groq_max_tokens,
            "embedding_model": settings.embedding_model,
            "top_k_dense": settings.top_k_dense,
            "top_k_bm25": settings.top_k_bm25,
            "top_k_final": settings.top_k_final,
            "rrf_k": settings.rrf_k,
            "rrf_dense_weight": settings.rrf_dense_weight,
            "rrf_bm25_weight": settings.rrf_bm25_weight,
            "min_dense_similarity": settings.min_dense_similarity,
            "min_bm25_score": settings.min_bm25_score,
        },
        "dataset": {
            "path": "src/evaluation/eval_dataset.json",
            "total_questions": len(cases),
            "retrieval_eval_questions": retrieval_report["query_count"],
            "status_distribution": dataset["metadata"]["status_distribution"],
        },
        "retrieval_evaluation": retrieval_report,
        "end_to_end_automated_metrics": e2e_metrics,
        "manual_semantic_review": {
            "status": "pending_review_in_phase4_report",
            "note": (
                "Automated metrics check exact status match, substring presence of critical facts, "
                "absence of forbidden table-bleed terms/malformed guesses, citation validity, and "
                "verbatim numeric verification. Manual semantic review is tracked separately and "
                "never conflated with automated pass rates."
            ),
            "reviewed_cases_count": 0,
        },
        "end_to_end_failures_and_warnings": failures_e2e,
        "per_question_artifact": "artifacts/eval_per_question_phase4.json",
        "phase3_postfix_reference": "artifacts/live_05_pl_postfix.json",
        "preserved_artifacts": [
            "artifacts/ingestion_audit.json",
            "artifacts/retrieval_eval_phase2.json",
            "artifacts/live_evaluation_phase3.json",
            "artifacts/live_05_pl_postfix.json",
        ],
    }

    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved summary report to {REPORT_PATH}")
    if e2e_metrics:
        print(json.dumps(e2e_metrics, indent=2))
        print(f"\nFailures / warnings count: {len(failures_e2e)}")


if __name__ == "__main__":
    main()

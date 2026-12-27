"""Live Phase 3 end-to-end RAG verification against the real Groq API.

Saves full structured outputs (answers, citations, verification results, retrieved chunks,
latencies, token usage, and any errors) to `artifacts/live_evaluation_phase3.json`.
Never prints or writes GROQ_API_KEY.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from src.config import get_settings
from src.generation.llm_client import GroqLLMClient, sanitize_error_message
from src.generation.rag_pipeline import FinBaseRAGPipeline

TEST_CASES: list[dict[str, Any]] = [
    {
        "id": "LIVE-01-FD",
        "kind": "normal_category",
        "expected_category": "fixed_deposits_wealth",
        "query": "What is the FD interest rate for a senior citizen on a 1-year Fixed Deposit, and what is the maximum deposit per booking?",
        "expected_status": "answered",
        "expected_source": "sample_1.pdf",
    },
    {
        "id": "LIVE-02-UPI",
        "kind": "normal_category",
        "expected_category": "payments_upi",
        "query": "When will a failed UPI transaction be reversed and what compensation applies if it is delayed?",
        "expected_status": "answered",
        "expected_source": "sample_2.pdf",
    },
    {
        "id": "LIVE-03-CC",
        "kind": "normal_category",
        "expected_category": "credit_cards",
        "query": "What is the annual fee, waiver spend requirement, and foreign currency markup on the FinBase Luxe Credit Card?",
        "expected_status": "answered",
        "expected_source": "sample_3.pdf",
    },
    {
        "id": "LIVE-04-SAV",
        "kind": "normal_category",
        "expected_category": "savings_banking",
        "query": "What interest rate do I earn on a savings account balance of ₹5,00,000, and what is the minimum balance requirement?",
        "expected_status": "answered",
        "expected_source": "sample_4.pdf",
    },
    {
        "id": "LIVE-05-PL",
        "kind": "normal_category",
        "expected_category": "personal_loans",
        "query": "What is the minimum CIBIL score, minimum salaried monthly income, and maximum personal loan amount?",
        "expected_status": "answered",
        "expected_source": "sample_5.pdf",
    },
    {
        "id": "LIVE-06-KYC",
        "kind": "normal_category",
        "expected_category": "kyc_security",
        "query": "What documents and prerequisites are required for Video KYC, and what are the Video KYC operating hours?",
        "expected_status": "answered",
        "expected_source": "sample_6.pdf",
    },
    {
        "id": "LIVE-07-EXCL",
        "kind": "explicit_exclusion",
        "expected_category": "fixed_deposits_wealth",
        "query": "Does FinBase offer cryptocurrency trading like Bitcoin or Ethereum?",
        "expected_status": "excluded",
        "expected_source": "sample_1.pdf",
    },
    {
        "id": "LIVE-08-OOS",
        "kind": "out_of_scope",
        "expected_category": "none",
        "query": "What is the interest rate on a 30-year home loan at FinBase?",
        "expected_status": "abstained",
        "expected_source": None,
    },
    {
        "id": "LIVE-09-MALFORMED",
        "kind": "malformed_value",
        "expected_category": "personal_loans",
        "query": "What is the loan cancellation or reversal fee on a FinBase personal loan?",
        "expected_status": "answered",
        "expected_source": "sample_5.pdf",
    },
    {
        "id": "LIVE-10-CONFLICT",
        "kind": "conflicting_policy",
        "expected_category": "personal_loans",
        "query": "What is the foreclosure charge if I close my personal loan in 18 months, and which policy section covers it?",
        "expected_status": "answered",
        "expected_source": "sample_5.pdf",
    },
    {
        "id": "LIVE-11-FOLLOWUP",
        "kind": "multi_turn_followup",
        "expected_category": "personal_loans",
        "query": "What about if I close it after 26 months instead?",
        "expected_status": "answered",
        "expected_source": "sample_5.pdf",
        "use_previous_turn_from": "LIVE-10-CONFLICT",
    },
]


def _compact_chunk(chunk) -> dict[str, Any]:
    m = chunk.metadata
    return {
        "chunk_id": chunk.chunk_id,
        "source": m.get("source"),
        "document_code": m.get("document_code"),
        "section_id": m.get("section_id"),
        "page_number": m.get("page_number"),
        "page_end": m.get("page_end"),
        "content_type": m.get("content_type"),
        "dense_score": chunk.dense_score,
        "bm25_score": chunk.bm25_score,
        "rrf_score": chunk.rrf_score,
        "retrieval_source": chunk.retrieval_source,
        "anomaly_flags": m.get("anomaly_flags") or [],
    }


def run_live_evaluation() -> dict[str, Any]:
    settings = get_settings()
    llm_client = GroqLLMClient(settings=settings)
    available_models = llm_client.list_available_models()
    pipeline = FinBaseRAGPipeline.from_defaults(settings=settings)

    results: list[dict[str, Any]] = []
    history_map: dict[str, list[dict[str, str]]] = {}

    for case in TEST_CASES:
        history = None
        if case.get("use_previous_turn_from"):
            history = history_map.get(case["use_previous_turn_from"])

        # Gentle pacing to stay well inside free-tier per-minute token limits
        if results:
            time.sleep(3.0)

        resp = pipeline.ask(case["query"], history=history)
        history_map[case["id"]] = [
            {"role": "user", "content": case["query"]},
            {"role": "assistant", "content": resp.answer},
        ]

        safe_answer = sanitize_error_message(resp.answer, settings.groq_api_key)
        ver = resp.verification.to_dict() if resp.verification else None

        record = {
            "id": case["id"],
            "kind": case["kind"],
            "query": case["query"],
            "rewritten_query": resp.rewritten_query,
            "expected_status": case["expected_status"],
            "actual_status": resp.status,
            "status_match": resp.status == case["expected_status"],
            "expected_source": case["expected_source"],
            "answer": safe_answer,
            "model_name": resp.model_name,
            "gate_reason": resp.gate_reason,
            "citations": [c.to_dict() for c in resp.citations],
            "verification": ver,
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
        print(
            f"[{case['id']}] status={resp.status} (exp={case['expected_status']}) "
            f"| ver_pass={ver['passed'] if ver else None} "
            f"| cits={ver['valid_citation_count'] if ver else 0}ok/{ver['invalid_citation_count'] if ver else 0}bad "
            f"| unv_nums={ver['unverified_numbers'] if ver else []} "
            f"| {resp.total_latency_ms:.0f}ms | {resp.prompt_tokens + resp.completion_tokens}tok"
        )

    total_tokens = sum(r["tokens"]["total"] for r in results)
    avg_latency = round(sum(r["latency_ms"]["total"] for r in results) / max(1, len(results)), 2)
    avg_llm_latency = round(
        sum(r["latency_ms"]["llm"] for r in results if r["latency_ms"]["llm"] > 0)
        / max(1, sum(1 for r in results if r["latency_ms"]["llm"] > 0)),
        2,
    )
    summary = {
        "configured_model": settings.groq_model,
        "available_models_count": len(available_models),
        "available_models": available_models,
        "total_cases": len(results),
        "status_matches": sum(1 for r in results if r["status_match"]),
        "errors": sum(1 for r in results if r["actual_status"] == "error"),
        "verification_passed_count": sum(
            1 for r in results if r["verification"] and r["verification"]["passed"]
        ),
        "total_valid_citations": sum(
            r["verification"]["valid_citation_count"] for r in results if r["verification"]
        ),
        "total_invalid_citations": sum(
            r["verification"]["invalid_citation_count"] for r in results if r["verification"]
        ),
        "total_unverified_numbers": sum(
            len(r["verification"]["unverified_numbers"]) for r in results if r["verification"]
        ),
        "total_tokens": total_tokens,
        "avg_total_latency_ms": avg_latency,
        "avg_llm_latency_ms": avg_llm_latency,
    }

    report = {"summary": summary, "results": results}
    out_path = Path(settings.artifacts_dir) / "live_evaluation_phase3.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2))
    return report


if __name__ == "__main__":
    run_live_evaluation()

"""Targeted Phase 4.1 live evaluation against the real Groq API.

Re-runs ONLY the 7 targeted cases requested for Phase 4.1:
  EV-05-FD-CODE-WLTH015
  EV-10-PAY-CODE-1804
  EV-12-CC-LUXE-FEE-FX
  EV-20-SAV-MALFORMED-TAP
  EV-23-PL-MALFORMED-CANCEL-NOBLEED
  EV-25-PL-CONFLICT-FORECLOSURE-18M
  EV-28-PL-CODE-PLREG047

Compares side-by-side against Phase 4 Run 2 (`artifacts/eval_per_question_phase4.json`).
Saves output separately to `artifacts/eval_phase4_1_targeted.json`.
Preserves ALL original artifacts untouched. Never prints or writes GROQ_API_KEY.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone

from src.config import PROJECT_ROOT, get_settings
from src.evaluation.phase4_eval import _compact_chunk, _evaluate_answer_automated
from src.generation.llm_client import GroqLLMClient, sanitize_error_message
from src.generation.rag_pipeline import FinBaseRAGPipeline

TARGET_IDS = [
    "EV-05-FD-CODE-WLTH015",
    "EV-10-PAY-CODE-1804",
    "EV-12-CC-LUXE-FEE-FX",
    "EV-20-SAV-MALFORMED-TAP",
    "EV-23-PL-MALFORMED-CANCEL-NOBLEED",
    "EV-25-PL-CONFLICT-FORECLOSURE-18M",
    "EV-28-PL-CODE-PLREG047",
]

DATASET_PATH = PROJECT_ROOT / "src" / "evaluation" / "eval_dataset.json"
RUN2_PATH = PROJECT_ROOT / "artifacts" / "eval_per_question_phase4.json"
OUT_PATH = PROJECT_ROOT / "artifacts" / "eval_phase4_1_targeted.json"


def _has_malformed_warning(answer: str) -> bool:
    low = answer.lower()
    return any(
        p in low
        for p in (
            "malformed",
            "formatting error",
            "confirm the exact",
            "confirm the intended",
            "verify the exact",
            "verify the intended",
        )
    )


def main() -> None:
    settings = get_settings()
    llm_client = GroqLLMClient(settings=settings)
    if not llm_client.is_configured:
        raise SystemExit("GROQ_API_KEY is not configured.")

    ds = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    case_map = {c["id"]: c for c in ds["cases"]}
    run2_map = {r["id"]: r for r in json.loads(RUN2_PATH.read_text(encoding="utf-8"))["results"]}

    pipeline = FinBaseRAGPipeline.from_defaults(settings=settings)
    results = []
    comparisons = []

    for idx, cid in enumerate(TARGET_IDS, 1):
        case = case_map[cid]
        if idx > 1:
            time.sleep(2.0)

        resp = pipeline.ask(case["query"])
        safe_answer = sanitize_error_message(resp.answer, settings.groq_api_key)
        ver = resp.verification.to_dict() if resp.verification else None
        checks = _evaluate_answer_automated(case, resp.status, safe_answer, ver)
        expanded_chunks = [c.chunk_id for c in resp.retrieved_chunks if c.retrieval_source == "evidence_expansion"]

        prev = run2_map[cid]
        prev_ver = prev.get("verification") or {}

        record = {
            "id": cid,
            "question_type": case["question_type"],
            "query": case["query"],
            "expected_status": case["expected_status"],
            "actual_status": resp.status,
            "expected_answer": case["expected_answer"],
            "actual_answer": safe_answer,
            "model_name": resp.model_name,
            "expanded_evidence_chunks": expanded_chunks,
            "has_customer_malformed_warning": _has_malformed_warning(safe_answer) if "malformed_value" in case.get("tags", []) else None,
            "citations": [c.to_dict() for c in resp.citations],
            "verification": ver,
            "automated_checks": checks,
            "retrieved_chunks": [_compact_chunk(ch) for ch in resp.retrieved_chunks],
            "latency_ms": {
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

        comparisons.append(
            {
                "id": cid,
                "run2_status": prev["actual_status"],
                "phase4_1_status": resp.status,
                "run2_ver_passed": prev_ver.get("passed"),
                "phase4_1_ver_passed": ver["passed"] if ver else None,
                "run2_valid_cits": prev_ver.get("valid_citation_count", 0),
                "phase4_1_valid_cits": ver["valid_citation_count"] if ver else 0,
                "phase4_1_invalid_cits": ver["invalid_citation_count"] if ver else 0,
                "run2_auto_correct": prev["automated_checks"]["automated_answer_correct"],
                "phase4_1_auto_correct": checks["automated_answer_correct"],
                "expanded_chunks": expanded_chunks,
                "missing_facts_phase4_1": checks["critical_facts_missing"],
                "forbidden_found_phase4_1": checks["forbidden_terms_found"],
                "malformed_warning_present": record["has_customer_malformed_warning"],
            }
        )

        print(
            f"[{idx}/{len(TARGET_IDS)}] {cid} | status={resp.status}(run2={prev['actual_status']}) "
            f"| ver={ver['passed'] if ver else None}(run2={prev_ver.get('passed')}) "
            f"| cits={ver['valid_citation_count'] if ver else 0}ok/{ver['invalid_citation_count'] if ver else 0}bad "
            f"| exp_ev={expanded_chunks} "
            f"| miss={checks['critical_facts_missing']} | forb={checks['forbidden_terms_found']} "
            f"| {resp.total_latency_ms:.0f}ms | {resp.prompt_tokens + resp.completion_tokens}tok",
            flush=True,
        )

    payload = {
        "evaluation_date_utc": datetime.now(timezone.utc).isoformat(),
        "phase": "Phase 4.1 Targeted Live Verification",
        "model_name": settings.groq_model,
        "temperature": settings.groq_temperature,
        "target_cases_count": len(TARGET_IDS),
        "comparison_baseline": "artifacts/eval_per_question_phase4.json (Phase 4 Run 2)",
        "summary": {
            "status_matches": sum(1 for r in results if r["automated_checks"]["status_match"]),
            "verification_passed": sum(1 for r in results if r["verification"] and r["verification"]["passed"]),
            "total_valid_citations": sum(r["verification"]["valid_citation_count"] for r in results if r["verification"]),
            "total_invalid_citations": sum(r["verification"]["invalid_citation_count"] for r in results if r["verification"]),
            "total_unverified_numbers": sum(len(r["verification"]["unverified_numbers"]) for r in results if r["verification"]),
            "automated_answer_correct": sum(1 for r in results if r["automated_checks"]["automated_answer_correct"]),
            "forbidden_terms_triggered": sum(len(r["automated_checks"]["forbidden_terms_found"]) for r in results),
            "malformed_warnings_present": sum(1 for r in results if r["has_customer_malformed_warning"] is True),
            "malformed_cases_total": sum(1 for r in results if r["has_customer_malformed_warning"] is not None),
            "avg_total_latency_ms": round(sum(r["latency_ms"]["total"] for r in results) / len(results), 2),
            "avg_tokens_per_query": round(sum(r["tokens"]["total"] for r in results) / len(results), 1),
        },
        "side_by_side_vs_run2": comparisons,
        "results": results,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {OUT_PATH}")
    print(json.dumps(payload["summary"], indent=2))


if __name__ == "__main__":
    main()

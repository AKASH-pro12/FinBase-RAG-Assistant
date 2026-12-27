"""Final Phase 4.1 live verification for EV-12, EV-25, and EV-28 only.

Uses the configured model (`openai/gpt-oss-120b`) and updated `groq_max_tokens=1536`.
Never switches models. Never overwrites previous artifacts.
Saves output to `artifacts/eval_phase4_1_final_verification.json`.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone

from src.config import PROJECT_ROOT, get_settings
from src.evaluation.phase4_eval import _compact_chunk, _evaluate_answer_automated
from src.generation.llm_client import GroqLLMClient, sanitize_error_message
from src.generation.prompts import build_answer_user_prompt
from src.generation.rag_pipeline import FinBaseRAGPipeline

TARGET_IDS = [
    "EV-12-CC-LUXE-FEE-FX",
    "EV-25-PL-CONFLICT-FORECLOSURE-18M",
    "EV-28-PL-CODE-PLREG047",
]

DATASET_PATH = PROJECT_ROOT / "src" / "evaluation" / "eval_dataset.json"
OUT_PATH = PROJECT_ROOT / "artifacts" / "eval_phase4_1_final_verification.json"


def main() -> None:
    settings = get_settings()
    if settings.groq_model != "openai/gpt-oss-120b":
        raise SystemExit(f"Expected configured model openai/gpt-oss-120b, got {settings.groq_model}")

    llm_client = GroqLLMClient(settings=settings)
    if not llm_client.is_configured:
        raise SystemExit("GROQ_API_KEY is not configured.")

    ds = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    case_map = {c["id"]: c for c in ds["cases"]}
    pipeline = FinBaseRAGPipeline.from_defaults(settings=settings)

    results = []
    quota_blocked = False
    quota_error_message = ""

    for idx, cid in enumerate(TARGET_IDS, 1):
        case = case_map[cid]
        if idx > 1:
            time.sleep(2.5)

        resp = pipeline.ask(case["query"])
        safe_answer = sanitize_error_message(resp.answer, settings.groq_api_key)
        ver = resp.verification.to_dict() if resp.verification else None
        checks = _evaluate_answer_automated(case, resp.status, safe_answer, ver)
        expanded_chunks = [c.chunk_id for c in resp.retrieved_chunks if c.retrieval_source == "evidence_expansion"]

        # Verify whether the formatted user prompt contained any "Index pointer only" contamination
        prompt_preview = build_answer_user_prompt(resp.rewritten_query, resp.retrieved_chunks)
        had_index_pointer = "Index pointer only" in prompt_preview

        rec = {
            "id": cid,
            "query": case["query"],
            "expected_status": case["expected_status"],
            "actual_status": resp.status,
            "actual_answer": safe_answer,
            "answer_non_empty": bool(safe_answer.strip()),
            "model_name": resp.model_name or settings.groq_model,
            "groq_max_tokens": settings.groq_max_tokens,
            "expanded_evidence_chunks": expanded_chunks,
            "prompt_had_index_pointer": had_index_pointer,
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
        results.append(rec)
        print(
            f"[{idx}/{len(TARGET_IDS)}] {cid} | status={resp.status} "
            f"| non_empty={rec['answer_non_empty']} | ptr={had_index_pointer} "
            f"| exp_ev={expanded_chunks} | ver={ver['passed'] if ver else None} "
            f"| cits={ver['valid_citation_count'] if ver else 0}ok/{ver['invalid_citation_count'] if ver else 0}bad "
            f"| unv={ver['unverified_numbers'] if ver else []} "
            f"| comp_tok={resp.completion_tokens} | {resp.total_latency_ms:.0f}ms",
            flush=True,
        )

        if resp.status == "error" and "429" in safe_answer:
            quota_blocked = True
            quota_error_message = safe_answer
            print("Quota unavailable (HTTP 429). Stopping honestly without switching models.", flush=True)
            break

    payload = {
        "evaluation_date_utc": datetime.now(timezone.utc).isoformat(),
        "phase": "Phase 4.1 Final Live Verification (EV-12, EV-25, EV-28)",
        "configured_model": settings.groq_model,
        "groq_max_tokens": settings.groq_max_tokens,
        "temperature": settings.groq_temperature,
        "quota_blocked": quota_blocked,
        "quota_error_message": quota_error_message,
        "completed_cases": len(results),
        "expected_cases": len(TARGET_IDS),
        "results": results,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {OUT_PATH}")


if __name__ == "__main__":
    main()

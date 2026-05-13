"""
debug.py — Diagnostic endpoints for PolicyGPT pipeline performance.

Provides a ``GET /debug/timing`` endpoint that runs a single question
through the full RAG pipeline and returns a per-stage timing breakdown
so operators can identify exactly which step is slow in production.
"""

import logging
import time

from fastapi import APIRouter, Depends, HTTPException, Query

from backend.core import (
    format_answer_prompt,
    get_llm,
    normalize_role,
    retrieve_documents,
)
from backend.models import User
from backend.rag import config as rag_config
from backend.rag.llm_runtime import build_llm_input_audit, generate_llm_answer

from .auth import get_current_user, resolve_portal_role

router = APIRouter(prefix="/debug", tags=["debug"])
logger = logging.getLogger(__name__)


def _require_admin(current_user: User = Depends(get_current_user)) -> User:
    """Dependency that ensures only admin users can access debug endpoints."""
    portal_role = resolve_portal_role(current_user)
    if portal_role not in ("admin", "hr"):
        raise HTTPException(status_code=403, detail="Admin access required.")
    return current_user


@router.get("/timing")
def timing_diagnostic(
    question: str = Query(default="What is the leave policy?", min_length=3),
    current_user: User = Depends(_require_admin),
):
    """Run one full RAG pipeline cycle and return per-stage timing.

    Returns JSON::

        {
            "retrieval_ms": 1234.5,
            "context_build_ms": 12.3,
            "llm_ms": 5678.9,
            "total_ms": 6925.7,
            "answer_preview": "...",
            "retrieved_chunks": 5,
            "context_chars": 4000,
            "llm_timed_out": false
        }
    """
    user_role = normalize_role(current_user.role)
    total_start = time.perf_counter()
    timings: dict[str, float] = {}

    # ── Stage 1: Retrieval ───────────────────────────────────────────────
    retrieval_start = time.perf_counter()
    try:
        docs = retrieve_documents(
            question,
            user_role,
            scope="company",
            user_id=str(current_user.id),
        )
        if not isinstance(docs, list):
            docs = list(docs)
    except Exception as exc:
        logger.error("debug/timing retrieval failed: %s", exc)
        docs = []
    timings["retrieval_ms"] = round((time.perf_counter() - retrieval_start) * 1000, 2)

    # ── Stage 2: Context build ───────────────────────────────────────────
    context_start = time.perf_counter()
    llm_input = build_llm_input_audit(question, docs)
    prompt_text = format_answer_prompt(context=llm_input.context, question=question)
    timings["context_build_ms"] = round((time.perf_counter() - context_start) * 1000, 2)

    # ── Stage 3: LLM generation ──────────────────────────────────────────
    llm_start = time.perf_counter()
    answer_preview = ""
    llm_timed_out = False
    try:
        llm = get_llm()
        if prompt_text:
            result = generate_llm_answer(
                llm,
                prompt_text,
                timeout_seconds=float(rag_config.LLM_TIMEOUT_SECONDS),
            )
            answer_preview = result.text[:500]
            llm_timed_out = result.timed_out
        else:
            answer_preview = "(empty prompt — no context)"
    except Exception as exc:
        answer_preview = f"LLM error: {exc}"
        logger.error("debug/timing LLM failed: %s", exc)
    timings["llm_ms"] = round((time.perf_counter() - llm_start) * 1000, 2)

    timings["total_ms"] = round((time.perf_counter() - total_start) * 1000, 2)

    return {
        **timings,
        "answer_preview": answer_preview,
        "retrieved_chunks": len(docs),
        "context_chars": len(llm_input.context or ""),
        "llm_timed_out": llm_timed_out,
    }

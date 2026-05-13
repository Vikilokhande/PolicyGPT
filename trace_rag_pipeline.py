from __future__ import annotations

import sys
from typing import Any

from backend.core import format_answer_prompt, get_llm
from backend.rag.answer_formatter import extractive_answer_from_context
from backend.rag.context_utils import (
    full_context_from_documents,
    is_grounded,
    security_principle_term_presence_from_documents,
    trace_log as grounding_trace_log,
)
from backend.rag.context_compression import compress_context_for_question
from backend.rag.llm_runtime import generate_llm_answer
from backend.rag.query_processing import build_query_profile
from backend.rag.rag_retrieval_flow import retrieve_documents
from backend.routes.query_answers import finalize_question_body
from backend.routes.query_support import (
    answer_supported_by_context,
    extract_answer_text,
    format_context_for_llm,
    normalized_response_answer,
    support_terms,
)
from backend.services.rag_evaluator import evaluate_rag_payload


QUESTIONS = [
    "What is the purpose of IT security in an organization?",
    "What are the three principles of information security?",
    "What is the role of employees in IT security?",
    "What happens if IT policy is violated?",
    "Why is security considered a continuous process?",
    "Who must follow the IT policy?",
    "What is the responsibility of management in IT security?",
]


def trace_log(stage, data):
    print(f"\n===== {stage} =====")
    for k, v in data.items():
        print(f"{k}: {v}")


def _safe_preview(text: str, limit: int = 500) -> str:
    return str(text or "")[:limit]


def _doc_preview(doc) -> dict[str, Any]:
    metadata = getattr(doc, "metadata", {}) or {}
    return {
        "doc_id": metadata.get("document_id"),
        "score": metadata.get("score", metadata.get("final_score", metadata.get("combined_relevance"))),
        "text": str(getattr(doc, "page_content", "") or "")[:200],
    }


def _extract_final_answer(section_text: str) -> str:
    return normalized_response_answer(extract_answer_text(section_text) or section_text or "")


def _top_score(docs) -> float:
    best_score = 0.0
    for doc in docs or []:
        metadata = getattr(doc, "metadata", {}) or {}
        for candidate in (
            getattr(doc, "score", None),
            metadata.get("final_score"),
            metadata.get("selection_score"),
            metadata.get("score"),
            metadata.get("combined_score"),
            metadata.get("combined_relevance"),
            metadata.get("vector_similarity"),
            metadata.get("rerank_score"),
        ):
            try:
                best_score = max(best_score, float(candidate))
            except (TypeError, ValueError):
                continue
    return best_score


def run_trace(question: str, llm, llm_init_error: str = "") -> dict[str, Any]:
    profile = build_query_profile(question)
    normalized_query = str(profile.get("rewritten_question") or profile.get("normalized_question") or question)
    trace_log(
        "QUERY_INPUT",
        {
            "original_question": question,
            "normalized_question": normalized_query,
        },
    )

    retrieval_error = ""
    try:
        docs, _diagnostics = retrieve_documents(
            question,
            "employee",
            scope="company",
            document_id="",
            user_id="trace-user",
            include_diagnostics=True,
        )
        docs = list(docs or [])
    except Exception as exc:
        docs = []
        retrieval_error = str(exc)
    trace_log(
        "RETRIEVAL",
        {
            "num_docs": len(docs),
            "top_docs_preview": [_doc_preview(doc) for doc in docs[:3]],
            "retrieved_chunks": [str(getattr(doc, "page_content", "") or "") for doc in docs],
            "retrieval_error": retrieval_error,
        },
    )

    if retrieval_error:
        return {
            "question": question,
            "num_docs": 0,
            "extractive": "",
            "final_answer": "",
            "answer_reason": "retrieval-exception",
            "supported": False,
            "failure_point": "retrieval_issue_environment",
        }

    compressed = compress_context_for_question(question, docs)
    context = str(compressed.get("context") or "")
    if not context:
        context = format_context_for_llm(docs)
    trace_log(
        "CONTEXT",
        {
            "context_length": len(context),
            "context_preview": _safe_preview(context),
        },
    )

    extractive = extractive_answer_from_context(question, context)
    trace_log(
        "EXTRACTIVE_ANSWER",
        {
            "extractive_answer": extractive,
        },
    )

    prompt = format_answer_prompt(context=context, question=question)
    trace_log(
        "LLM_INPUT",
        {
            "prompt_preview": _safe_preview(prompt),
        },
    )

    llm_answer = ""
    llm_timed_out = False
    llm_error: Exception | None = None
    if llm is not None:
        llm_result = generate_llm_answer(llm, prompt, timeout_seconds=8.0)
        llm_answer = str(llm_result.text or "").strip()
        llm_timed_out = bool(llm_result.timed_out)
        llm_error = llm_result.error
    else:
        llm_error = RuntimeError(llm_init_error or "LLM unavailable")
    trace_log(
        "LLM_OUTPUT",
        {
            "raw_llm_answer": llm_answer,
            "llm_error": str(llm_error) if llm_error else "",
        },
    )

    section_body, answer_reason, _answer_source = finalize_question_body(
        llm_answer,
        docs,
        question,
        context,
        index=1,
        total_questions=1,
        source_lines=[],
        timed_out=llm_timed_out,
        llm_error=llm_error,
    )
    final_answer = _extract_final_answer(section_body)
    full_context = full_context_from_documents(docs, fallback_context=context)
    normalized_answer = normalized_response_answer(llm_answer)
    fallback_answer = normalized_response_answer(extractive or "")
    trace_log(
        "FINAL_SELECTION",
        {
            "llm_answer": normalized_answer,
            "fallback_answer": fallback_answer,
            "final_answer": final_answer,
            "reason": answer_reason,
        },
    )
    trace_log(
        "ANSWER_DECISION",
        {
            "docs_found": len(docs),
            "top_score": _top_score(docs),
            "decision": "FORCE_GENERATE" if docs else "NOT_FOUND",
        },
    )

    context_terms_present = security_principle_term_presence_from_documents(docs)
    trace_log(
        "ANSWER_VALIDATION_DEBUG",
        {
            "generated_answer": final_answer,
            "context_terms_present": context_terms_present,
        },
    )
    grounding_trace_log(
        "GROUNDING_CHECK",
        {
            "question": question,
            "generated_answer": final_answer,
            "retrieved_chunks": [str(getattr(doc, "page_content", "") or "") for doc in docs],
        },
    )

    supported = answer_supported_by_context(final_answer, question, context)
    grounded = is_grounded(final_answer, full_context)
    overlap_terms = list(support_terms(final_answer) & support_terms(context))
    trace_log(
        "SUPPORT_CHECK",
        {
            "supported": supported,
            "grounded": grounded,
            "overlap_terms": overlap_terms,
        },
    )

    evaluation = evaluate_rag_payload(
        {
            "question": question,
            "retrieved_chunks": [str(getattr(document, "page_content", "") or "") for document in docs],
            "generated_answer": final_answer,
            "ground_truth": "",
        }
    )
    retrieval_score = evaluation.get("scores", {}).get("retrieval_score")
    generation_score = evaluation.get("scores", {}).get("generation_score")
    similarity = evaluation.get("overall", {}).get("semantic_similarity")
    trace_log(
        "EVALUATION",
        {
            "retrieval_score": retrieval_score,
            "generation_score": generation_score,
            "semantic_similarity": similarity,
        },
    )

    if len(docs) > 0 and "not found" in final_answer.lower():
        print("WARNING: Retrieval succeeded but answer failed")
    if extractive and extractive not in final_answer:
        print("WARNING: Extractive answer ignored")
    if not grounded:
        print("WARNING: Answer not grounded in context")
    partial_terms_present = any(context_terms_present.values()) and not all(context_terms_present.values())
    if partial_terms_present:
        print("WARNING: Fragmented context -> incomplete answer support")
    answer_rejected_but_terms_exist = "not found" in final_answer.lower() and any(context_terms_present.values())
    if answer_rejected_but_terms_exist:
        print("WARNING: Over-strict validation")

    failure_point = "none"
    if llm is None:
        failure_point = "generation_issue_llm_unavailable"
    elif len(docs) > 0 and "not found" in final_answer.lower():
        failure_point = "generation_or_selection_issue"
    elif docs and not extractive:
        failure_point = "extraction_issue"
    elif extractive and extractive not in final_answer:
        failure_point = "generation_issue"
    elif final_answer and (not supported or not grounded):
        failure_point = "validation_issue"
    elif not context:
        failure_point = "compression_issue"

    return {
        "question": question,
        "num_docs": len(docs),
        "extractive": extractive,
        "final_answer": final_answer,
        "answer_reason": answer_reason,
        "supported": supported and grounded,
        "failure_point": failure_point,
    }


def main() -> int:
    llm = None
    llm_init_error = ""
    try:
        llm = get_llm()
    except Exception as exc:
        llm_init_error = str(exc)
        print(f"LLM initialization failed; continuing trace with fallback selection only: {llm_init_error}")

    summary = []
    for idx, question in enumerate(QUESTIONS, start=1):
        print(f"\n\n########## QUESTION {idx} ##########")
        result = run_trace(question, llm, llm_init_error=llm_init_error)
        summary.append(result)

    print("\n\n===== FAILURE SUMMARY =====")
    for item in summary:
        print(
            f"- {item['question']} | failure_point={item['failure_point']} | "
            f"docs={item['num_docs']} | reason={item['answer_reason']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

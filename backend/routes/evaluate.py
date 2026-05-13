from __future__ import annotations

import logging
import re
import time
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from backend.core import Query, format_answer_prompt, get_llm, normalize_role, query_scope
from backend.models import User
from backend.rag import config as rag_config
from backend.rag.answer_formatter import format_answer_section
from backend.rag.context_compression import estimate_tokens
from backend.rag.llm_runtime import build_llm_input_audit, generate_llm_answer
from backend.rag.question_utils import split_questions
from backend.services.rag_evaluator import RAGEvaluationPayload, evaluate_rag_payload

from .auth import get_current_user
from .query_answers import build_frontend_answer_payload, finalize_question_body, format_answer_source_lines, grounded_answer_from_context
from .query_cache import get_query_execution_payload
from .query_support import (
    NOT_FOUND_IN_DOCUMENT_MESSAGE,
    context_has_meaningful_text,
    format_context_for_llm,
    normalize_context_text,
    normalized_response_answer,
)

router = APIRouter(tags=["evaluation"])
logger = logging.getLogger(__name__)

NOT_FOUND_IN_CONTEXT = rag_config.RETRIEVAL_EMPTY_MESSAGE
NO_ANSWER_GENERATED = "No answer generated"
MIN_ANSWER_WORDS = 5
_COMMON_ANSWER_TERMS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "their",
    "this",
    "to",
    "up",
    "with",
}


class EvaluateRequest(BaseModel):
    question: str = ""
    retrieved_chunks: list[str] = Field(default_factory=list)
    generated_answer: str = ""
    ground_truth: str | None = None
    scope: str | None = "all"
    document_id: str | None = ""
    mode: str | None = ""
    relevant_chunks: list[str] = Field(default_factory=list)
    retrieval_time: float | None = None
    generation_time: float | None = None
    top_k: int | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


def _normalized_chunks(retrieved_chunks: list[str]) -> list[str]:
    return [
        chunk
        for chunk in (str(item).strip() for item in retrieved_chunks or [])
        if chunk
    ]


def _response_text(response: Any) -> str:
    content = getattr(response, "content", response)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                text = item
            elif isinstance(item, dict):
                text = item.get("text") or item.get("content") or ""
            else:
                text = getattr(item, "text", None) or getattr(item, "content", None) or ""
            if text:
                parts.append(str(text).strip())
        return " ".join(part for part in parts if part).strip()
    return str(content or "").strip()


def _tokenize_text(text: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[a-z0-9]+", str(text or "").lower())
        if token not in _COMMON_ANSWER_TERMS
    }


def _context_sentences(context: str) -> list[str]:
    normalized_context = " ".join(str(context or "").split()).strip()
    if not normalized_context:
        return []
    return [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+", normalized_context)
        if sentence.strip()
    ]


def _ensure_terminal_punctuation(text: str) -> str:
    normalized_text = " ".join(str(text or "").split()).strip()
    if not normalized_text:
        return normalized_text
    if normalized_text.endswith((".", "!", "?")):
        return normalized_text
    return f"{normalized_text}."


def _should_expand_answer(answer: str) -> bool:
    normalized_answer = " ".join(str(answer or "").split()).strip()
    if not normalized_answer:
        return False

    answer_words = normalized_answer.split()
    if len(answer_words) <= MIN_ANSWER_WORDS:
        return True

    first_character = normalized_answer[:1]
    if first_character and first_character.isalpha() and first_character.islower():
        return True

    return False


def _fallback_answer_from_context(question: str, context: str) -> str:
    context_sentences = _context_sentences(context)
    if not context_sentences:
        return NOT_FOUND_IN_CONTEXT

    question_terms = _tokenize_text(question)
    ranked_sentences: list[tuple[int, int, int, str]] = []

    for index, sentence in enumerate(context_sentences):
        sentence_terms = _tokenize_text(sentence)
        overlap = len(question_terms & sentence_terms)
        ranked_sentences.append((overlap, len(sentence_terms), -index, sentence))

    ranked_sentences.sort(reverse=True)
    selected_sentences = [
        sentence
        for overlap, _term_count, _index, sentence in ranked_sentences
        if overlap > 0
    ][:1]

    if not selected_sentences:
        selected_sentences = [context_sentences[0]]

    return _ensure_terminal_punctuation(" ".join(selected_sentences).strip())


def expand_answer(answer: str, context: str) -> str:
    normalized_answer = " ".join(str(answer or "").split()).strip()
    if not normalized_answer or normalized_answer == NOT_FOUND_IN_CONTEXT:
        return normalized_answer or NOT_FOUND_IN_CONTEXT

    context_sentences = _context_sentences(context)
    if not context_sentences:
        return _ensure_terminal_punctuation(normalized_answer)

    answer_terms = _tokenize_text(normalized_answer)
    best_sentence = ""
    best_score = float("-inf")

    for sentence in context_sentences:
        sentence_terms = _tokenize_text(sentence)
        overlap = len(answer_terms & sentence_terms)
        contains_answer = normalized_answer.lower() in sentence.lower()
        score = overlap * 3
        if contains_answer:
            score += 2
        if sentence_terms:
            score += min(len(sentence_terms), 20) / 20
        if score > best_score:
            best_score = score
            best_sentence = sentence

    expanded_answer = best_sentence or normalized_answer
    return _ensure_terminal_punctuation(expanded_answer)


def generate_answer(question: str, retrieved_chunks: list[str]) -> tuple[str, float]:
    context = " ".join(_normalized_chunks(retrieved_chunks)).strip()
    if not context:
        logger.info("Generated Answer: %s", NOT_FOUND_IN_CONTEXT)
        return NOT_FOUND_IN_CONTEXT, 0.0
    prompt = format_answer_prompt(context=context, question=question)

    started = time.perf_counter()
    try:
        response = get_llm().invoke(prompt)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Evaluation answer generation failed. Falling back to local context answer.")
        fallback_answer = _fallback_answer_from_context(question, context)
        generation_time = round(time.perf_counter() - started, 4)
        logger.info("Generated Answer (fallback): %s", fallback_answer)
        return fallback_answer, generation_time

    generated_answer = _response_text(response) or NO_ANSWER_GENERATED
    if _should_expand_answer(generated_answer):
        generated_answer = expand_answer(generated_answer, context)
    generation_time = round(time.perf_counter() - started, 4)
    logger.info("Generated Answer: %s", generated_answer)
    return generated_answer, generation_time


def _query_payload_has_meaningful_context(question_payloads: list[dict[str, Any]]) -> bool:
    return any(context_has_meaningful_text((payload or {}).get("context") or "") for payload in question_payloads or [])


def _fallback_question_payloads(question: str, docs) -> tuple[list[dict[str, Any]], int]:
    fallback_docs = list(docs or [])[: max(3, rag_config.MIN_VECTOR_RESULTS_TO_KEEP)]
    fallback_context = format_context_for_llm(fallback_docs)
    if not context_has_meaningful_text(fallback_context):
        return [], 0

    source_lines = format_answer_source_lines(fallback_docs, "").splitlines()
    estimated_tokens = estimate_tokens(fallback_context)
    payloads = []
    for item in split_questions(question) or [str(question or "").strip()]:
        payloads.append(
            {
                "question": item,
                "context": fallback_context,
                "preview": normalize_context_text(fallback_context, limit=rag_config.CONTEXT_PREVIEW_CHARS),
                "estimated_tokens": estimated_tokens,
                "source_lines": source_lines,
                "docs": fallback_docs,
            }
        )
    return payloads, estimated_tokens * len(payloads)


def _resolved_question_payloads(question: str, docs, question_payloads) -> list[dict[str, Any]]:
    payloads = [dict(payload or {}) for payload in list(question_payloads or [])]
    if docs and not payloads:
        payloads, _ = _fallback_question_payloads(question, docs)

    if docs and not _query_payload_has_meaningful_context(payloads):
        fallback_context = format_context_for_llm(docs)
        if context_has_meaningful_text(fallback_context):
            fallback_source_lines = format_answer_source_lines(docs, "").splitlines()
            if payloads:
                payloads = [
                    {
                        **payload,
                        "context": fallback_context,
                        "preview": normalize_context_text(fallback_context, limit=rag_config.CONTEXT_PREVIEW_CHARS),
                        "estimated_tokens": estimate_tokens(fallback_context),
                        "source_lines": list(payload.get("source_lines") or fallback_source_lines),
                        "docs": list(payload.get("docs") or docs),
                    }
                    for payload in payloads
                ]
            else:
                payloads, _ = _fallback_question_payloads(question, docs)
    return payloads


def _rendered_answer_text(rendered_answer: str, docs) -> str:
    matches = re.findall(
        r"(?:^|\n)\s*Answer(?:\s+\d+)?:\s*(.*?)(?=\n\s*Source:\s*|\n\s*Question(?:\s+\d+)?:\s*|\n\s*Answer(?:\s+\d+)?:\s*|\Z)",
        str(rendered_answer or ""),
        flags=re.IGNORECASE | re.DOTALL,
    )
    extracted_answers = [" ".join(match.split()).strip() for match in matches if " ".join(match.split()).strip()]
    if extracted_answers:
        return " ".join(extracted_answers).strip()

    return str(build_frontend_answer_payload(rendered_answer, docs).get("answer") or NOT_FOUND_IN_CONTEXT).strip()


def _fallback_rendered_answer(question: str, docs, *, context: str = "", index: int = 1, total_questions: int = 1) -> str:
    fallback_answer_text, _ = grounded_answer_from_context(question, context, docs)
    fallback_answer_text = normalized_response_answer(fallback_answer_text or NOT_FOUND_IN_CONTEXT)
    fallback_source_lines = (
        format_answer_source_lines(docs, fallback_answer_text).splitlines()
        if fallback_answer_text != NOT_FOUND_IN_DOCUMENT_MESSAGE
        else []
    )
    return format_answer_section(
        question=question,
        answer_text=fallback_answer_text,
        source_lines=fallback_source_lines,
        index=index,
        total_questions=total_questions,
    )


def _validate_retrieved_chunks(retrieved_chunks: list[str]) -> None:
    if not retrieved_chunks:
        raise ValueError("Retrieval failed - no chunks found")


def run_rag_pipeline(question: str, current_user: User, *, scope: str = "all", document_id: str = "", mode: str = "") -> dict[str, Any]:
    evaluation_query = Query(
        question=question,
        scope=scope,
        document_id=document_id,
        mode=mode,
    )
    resolved_scope, resolved_document_id = query_scope(evaluation_query)
    user_role = normalize_role(getattr(current_user, "role", "") or getattr(current_user, "portal_role", ""))

    query_payload = get_query_execution_payload(
        question=question,
        current_user=current_user,
        user_role=user_role,
        scope=resolved_scope,
        document_id=resolved_document_id,
    )

    docs = list(query_payload.get("docs") or [])
    sources = list(query_payload.get("sources") or [])
    retrieved_chunks = _normalized_chunks([getattr(document, "page_content", "") or "" for document in docs])
    retrieval_time = round(float(query_payload.get("retrieval_elapsed_ms") or 0.0) / 1000.0, 4)

    if not docs:
        return {
            "answer": NOT_FOUND_IN_CONTEXT,
            "chunks": [],
            "sources": sources,
            "retrieval_time": retrieval_time,
            "generation_time": 0.0,
        }

    question_payloads = _resolved_question_payloads(question, docs, query_payload.get("question_payloads") or [])
    if not _query_payload_has_meaningful_context(question_payloads):
        fallback_answer = _rendered_answer_text(_fallback_rendered_answer(question, docs), docs)
        return {
            "answer": fallback_answer,
            "chunks": retrieved_chunks,
            "sources": sources,
            "retrieval_time": retrieval_time,
            "generation_time": 0.0,
        }

    try:
        llm = get_llm()
    except Exception:
        llm = None

    if llm is None:
        fallback_context = str((question_payloads[0] if question_payloads else {}).get("context") or "")
        fallback_answer = _rendered_answer_text(_fallback_rendered_answer(question, docs, context=fallback_context), docs)
        return {
            "answer": fallback_answer,
            "chunks": retrieved_chunks,
            "sources": sources,
            "retrieval_time": retrieval_time,
            "generation_time": 0.0,
        }

    rendered_parts: list[str] = []
    total_generation_ms = 0.0
    llm_timeout_seconds = float(rag_config.LLM_TIMEOUT_SECONDS)

    for index, payload in enumerate(question_payloads, start=1):
        payload_question = str(payload.get("question") or question).strip() or question
        question_docs = list(payload.get("docs") or docs)
        llm_input = build_llm_input_audit(
            payload_question,
            question_docs,
            fallback_context=payload.get("context") or "",
        )
        if not context_has_meaningful_text(llm_input.context):
            fallback_docs = question_docs or docs
            fallback_context = format_context_for_llm(fallback_docs)
            llm_input = build_llm_input_audit(
                payload_question,
                fallback_docs,
                fallback_context=fallback_context,
            )

        llm_docs = list(llm_input.documents or question_docs or docs)
        if not context_has_meaningful_text(llm_input.context):
            rendered_parts.append(
                _fallback_rendered_answer(
                    payload_question,
                    llm_docs or docs,
                    context=llm_input.context,
                    index=index,
                    total_questions=len(question_payloads),
                )
            )
            continue

        prompt_text = format_answer_prompt(context=llm_input.context, question=payload_question)
        if not prompt_text.strip():
            rendered_parts.append(
                _fallback_rendered_answer(
                    payload_question,
                    llm_docs or docs,
                    context=llm_input.context,
                    index=index,
                    total_questions=len(question_payloads),
                )
            )
            continue

        llm_source_lines = (
            format_answer_source_lines(llm_docs, "").splitlines()
            if llm_docs
            else list(payload.get("source_lines") or [])
        )
        llm_result = generate_llm_answer(
            llm,
            prompt_text,
            timeout_seconds=llm_timeout_seconds,
        )
        total_generation_ms += float(llm_result.elapsed_ms or 0.0)
        section_body, _answer_reason, _answer_source = finalize_question_body(
            llm_result.text,
            llm_docs,
            payload_question,
            llm_input.context,
            index=index,
            total_questions=len(question_payloads),
            source_lines=llm_source_lines,
            timed_out=llm_result.timed_out,
            llm_error=llm_result.error,
        )
        rendered_parts.append(section_body)

    rendered_answer = "\n\n".join(part for part in rendered_parts if str(part or "").strip()).strip()
    if not rendered_answer:
        rendered_answer = _fallback_rendered_answer(question, docs)

    return {
        "answer": _rendered_answer_text(rendered_answer, docs),
        "chunks": retrieved_chunks,
        "sources": sources,
        "retrieval_time": retrieval_time,
        "generation_time": round(total_generation_ms / 1000.0, 4),
    }


@router.post("/evaluate")
def evaluate(
    data: EvaluateRequest,
    current_user: User = Depends(get_current_user),
):
    user_id = getattr(current_user, "id", None)
    if user_id is None:
        raise HTTPException(status_code=401, detail="Auth required")

    logger.info("RAG evaluation requested for user_id=%s", user_id)
    retrieved_chunks = _normalized_chunks(data.retrieved_chunks)
    generated_answer = str(data.generated_answer or "").strip()
    retrieval_time = data.retrieval_time
    generation_time = data.generation_time
    rag_output: dict[str, Any] = {}

    if not generated_answer or not retrieved_chunks:
        rag_output = run_rag_pipeline(
            data.question,
            current_user,
            scope=str(data.scope or "all"),
            document_id=str(data.document_id or ""),
            mode=str(data.mode or ""),
        )
        if not generated_answer:
            generated_answer = str(rag_output.get("answer") or "").strip()
            retrieved_chunks = _normalized_chunks(rag_output.get("chunks") or [])
            retrieval_time = rag_output.get("retrieval_time")
            generation_time = rag_output.get("generation_time")
        elif not retrieved_chunks:
            retrieved_chunks = _normalized_chunks(rag_output.get("chunks") or [])
            retrieval_time = rag_output.get("retrieval_time")

    print("QUESTION:", data.question)
    print("ANSWER:", generated_answer)
    print("CHUNKS:", len(retrieved_chunks))

    try:
        _validate_retrieved_chunks(retrieved_chunks)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    metadata = dict(data.metadata or {})
    if rag_output.get("sources") and not metadata.get("sources"):
        metadata["sources"] = list(rag_output.get("sources") or [])

    payload = RAGEvaluationPayload(
        question=data.question,
        retrieved_chunks=tuple(retrieved_chunks),
        generated_answer=generated_answer,
        ground_truth=data.ground_truth or "",
        relevant_chunks=tuple(data.relevant_chunks),
        retrieval_time=retrieval_time,
        generation_time=generation_time,
        top_k=data.top_k,
        metadata=metadata,
    )
    return {
        "generated_answer": generated_answer,
        "retrieved_chunks": retrieved_chunks,
        "sources": list(metadata.get("sources") or []),
        **evaluate_rag_payload(payload),
    }

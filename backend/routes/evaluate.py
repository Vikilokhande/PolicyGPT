from __future__ import annotations

import logging
import re
import time
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from backend.core import get_llm
from backend.models import User
from backend.services.rag_evaluator import RAGEvaluationPayload, evaluate_rag_payload

from .auth import get_current_user

router = APIRouter(tags=["evaluation"])
logger = logging.getLogger(__name__)

NOT_FOUND_IN_CONTEXT = "Not found in context"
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

    prompt = f"""
You are a policy document QA assistant for HR and company policies.

Instructions:
- Answer ONLY using the provided context. Do NOT hallucinate or add information not present.
- Provide a COMPLETE and COMPREHENSIVE answer. Your response must cover ALL of the following
  dimensions that are present in the context:
    1. The core fact or value (e.g. number of days, percentage, limit)
    2. Qualifying conditions (e.g. "for permanent employees", "after the probation period")
    3. Applicable employee categories or eligibility criteria
    4. Inclusions and exclusions (e.g. "excluding public holidays", "not applicable to contractors")
    5. Calculation rules, pro-ration, carry-forward, or accrual methods if mentioned
    6. Effective dates, renewal cycles, or approval requirements if present
- Do NOT produce a one-liner bare fact. Always include the surrounding policy context.
- Write in clear, natural prose (1–3 sentences). Cover all relevant points without inventing details.
- If the answer is not present in the context, respond with exactly: "{NOT_FOUND_IN_CONTEXT}"

Context:
{context}

Question:
{question}

Answer:
""".strip()

    started = time.perf_counter()
    try:
        response = get_llm().invoke(prompt)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Evaluation answer generation failed.")
        raise HTTPException(
            status_code=502,
            detail=f"Failed to generate evaluation answer: {exc}",
        ) from exc

    generated_answer = _response_text(response) or NO_ANSWER_GENERATED
    if len(generated_answer.split()) < MIN_ANSWER_WORDS:
        generated_answer = expand_answer(generated_answer, context)
    generation_time = round(time.perf_counter() - started, 4)
    logger.info("Generated Answer: %s", generated_answer)
    return generated_answer, generation_time


@router.post("/evaluate")
def evaluate(
    data: EvaluateRequest,
    current_user: User = Depends(get_current_user),
):
    _ = current_user
    generated_answer = str(data.generated_answer or "").strip()
    generation_time = data.generation_time
    if not generated_answer:
        generated_answer, measured_generation_time = generate_answer(
            data.question,
            data.retrieved_chunks,
        )
        generation_time = measured_generation_time

    payload = RAGEvaluationPayload(
        question=data.question,
        retrieved_chunks=tuple(data.retrieved_chunks),
        generated_answer=generated_answer,
        ground_truth=data.ground_truth or "",
        relevant_chunks=tuple(data.relevant_chunks),
        retrieval_time=data.retrieval_time,
        generation_time=generation_time,
        top_k=data.top_k,
        metadata=data.metadata,
    )
    return {
        "generated_answer": generated_answer,
        **evaluate_rag_payload(payload),
    }

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Mapping, Sequence

from backend.rag.logging_utils import log_event

from .rag_metrics import (
    SimilarityBackend,
    bertscore_f1,
    bleu_score,
    clamp,
    coverage_ratio,
    coverage_scores,
    extract_question_aspects,
    keyword_overlap_ratio,
    rounded_metric,
    rouge_l_score,
    safe_divide,
    safe_mean,
    split_sentences,
    support_score,
    tokenize,
    unique_non_empty_texts,
    meteor_score,
)

logger = logging.getLogger(__name__)


def _normalized_text(value: str) -> str:
    return " ".join(str(value or "").split()).strip().lower()


def _exact_grounding_ratio(
    answer_text: str,
    chunks: Sequence[str],
    similarity_backend: SimilarityBackend,
) -> float:
    answer_sentences = [sentence for sentence in split_sentences(answer_text) if sentence]
    if not answer_sentences:
        return 0.0
    chunk_texts = [chunk for chunk in chunks if str(chunk or "").strip()]
    if not chunk_texts:
        return 0.0
    grounded = 0
    for sentence in answer_sentences:
        normalized_sentence = _normalized_text(sentence)
        if normalized_sentence and max(
            (support_score(sentence, chunk, similarity_backend) for chunk in chunk_texts),
            default=0.0,
        ) >= 0.85:
            grounded += 1
    return safe_divide(grounded, len(answer_sentences))


def _coverage_token_overlap(reference_units: Sequence[str], candidate_texts: Sequence[str]) -> float:
    reference_text = " ".join(str(unit or "").strip() for unit in reference_units if str(unit or "").strip())
    candidate_text = " ".join(str(text or "").strip() for text in candidate_texts if str(text or "").strip())
    if not reference_text or not candidate_text:
        return 0.0
    return keyword_overlap_ratio(reference_text, candidate_text)


def _extractive_answer_bonus(answer_text: str, retrieved_chunks: Sequence[str]) -> float:
    normalized_answer = _normalized_text(answer_text)
    if not normalized_answer:
        return 0.0
    for chunk in retrieved_chunks:
        normalized_chunk = _normalized_text(chunk)
        if not normalized_chunk:
            continue
        if normalized_answer in normalized_chunk:
            return 0.1
    return 0.0


def _coerce_optional_float(value) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _coerce_optional_int(value) -> int | None:
    if value in (None, ""):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


@dataclass(slots=True)
class RAGEvaluationPayload:
    question: str
    retrieved_chunks: tuple[str, ...]
    generated_answer: str
    ground_truth: str = ""
    relevant_chunks: tuple[str, ...] = ()
    retrieval_time: float | None = None
    generation_time: float | None = None
    top_k: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_input(cls, payload: Mapping[str, Any] | "RAGEvaluationPayload") -> "RAGEvaluationPayload":
        if isinstance(payload, cls):
            return payload

        if not isinstance(payload, Mapping):
            raise TypeError("RAG evaluation payload must be a mapping or RAGEvaluationPayload.")

        return cls(
            question=str(payload.get("question") or ""),
            retrieved_chunks=tuple(
                chunk
                for chunk in (
                    str(item).strip() for item in payload.get("retrieved_chunks") or []
                )
                if chunk
            ),
            generated_answer=str(payload.get("generated_answer") or ""),
            ground_truth=str(payload.get("ground_truth") or ""),
            relevant_chunks=tuple(
                chunk
                for chunk in (
                    str(item).strip() for item in payload.get("relevant_chunks") or []
                )
                if chunk
            ),
            retrieval_time=_coerce_optional_float(payload.get("retrieval_time")),
            generation_time=_coerce_optional_float(payload.get("generation_time")),
            top_k=_coerce_optional_int(payload.get("top_k")),
            metadata=dict(payload.get("metadata") or {}),
        )


class RAGEvaluator:
    def __init__(
        self,
        *,
        top_k: int | None = None,
        model_name: str | None = None,
        disable_embeddings: bool = False,
        enable_bertscore: bool = True,
    ):
        self.default_top_k = top_k
        self.similarity_backend = SimilarityBackend(
            model_name=model_name,
            disable_embeddings=disable_embeddings,
        )
        self.enable_bertscore = enable_bertscore
        self.bertscore_model_name = os.getenv(
            "RAG_EVALUATOR_BERTSCORE_MODEL",
            "distilbert-base-uncased",
        )

    def _best_overlap_reference_text(
        self,
        payload: RAGEvaluationPayload,
        retrieved_chunks: Sequence[str],
    ) -> tuple[str, str]:
        ground_truth = str(payload.ground_truth or "").strip()
        if ground_truth:
            return ground_truth, "ground_truth"

        candidates = unique_non_empty_texts(
            [
                *retrieved_chunks,
                *(
                    sentence
                    for chunk in retrieved_chunks
                    for sentence in split_sentences(chunk)
                ),
            ]
        )
        if not candidates:
            return "", "none"

        target_text = str(payload.generated_answer or "").strip() or str(payload.question or "").strip()
        ranked_candidates = []
        for candidate in candidates[:200]:
            semantic_score = self.similarity_backend.score(target_text, candidate)
            lexical_score = keyword_overlap_ratio(target_text, candidate)
            ranked_candidates.append(
                (
                    semantic_score + lexical_score,
                    semantic_score,
                    lexical_score,
                    len(candidate),
                    candidate,
                )
            )
        ranked_candidates.sort(reverse=True)
        return str(ranked_candidates[0][4] or "").strip(), "retrieved_context"

    def _supporting_chunk_cluster(
        self,
        payload: RAGEvaluationPayload,
        retrieved_chunks: Sequence[str],
    ) -> tuple[str, ...]:
        if payload.relevant_chunks:
            return unique_non_empty_texts(payload.relevant_chunks)

        chunks = unique_non_empty_texts(retrieved_chunks)
        if not chunks:
            return ()

        answer_text = str(payload.generated_answer or "").strip()
        question_text = str(payload.question or "").strip()
        ranked_chunks: list[tuple[float, float, int, str]] = []

        for index, chunk in enumerate(chunks):
            answer_similarity = self.similarity_backend.score(answer_text, chunk) if answer_text else 0.0
            question_similarity = self.similarity_backend.score(question_text, chunk) if question_text else 0.0
            lexical_overlap = max(
                keyword_overlap_ratio(answer_text, chunk) if answer_text else 0.0,
                keyword_overlap_ratio(question_text, chunk) if question_text else 0.0,
            )
            exact_support = 1.0 if answer_text and _normalized_text(answer_text) in _normalized_text(chunk) else 0.0
            supporting_score = clamp(
                (0.45 * answer_similarity)
                + (0.30 * question_similarity)
                + (0.15 * lexical_overlap)
                + (0.10 * exact_support)
            )
            ranked_chunks.append((supporting_score, question_similarity, -index, chunk))

        ranked_chunks.sort(reverse=True)
        best_support_score, best_question_similarity, _best_index, best_chunk = ranked_chunks[0]
        cluster = [best_chunk]

        for supporting_score, question_similarity, _neg_index, chunk in ranked_chunks[1:]:
            chunk_similarity = self.similarity_backend.score(best_chunk, chunk)
            lexical_alignment = keyword_overlap_ratio(best_chunk, chunk)
            if (
                chunk_similarity >= 0.62
                or (
                    chunk_similarity >= 0.52
                    and question_similarity >= max(0.45, best_question_similarity - 0.15)
                )
                or lexical_alignment >= 0.65
                or supporting_score >= max(0.52, best_support_score - 0.08)
            ):
                cluster.append(chunk)
            if len(cluster) >= 3:
                break

        return unique_non_empty_texts(cluster)

    def evaluate(self, payload: Mapping[str, Any] | RAGEvaluationPayload) -> dict[str, Any]:
        evaluation_payload = RAGEvaluationPayload.from_input(payload)
        retrieved_chunks = unique_non_empty_texts(evaluation_payload.retrieved_chunks)
        supporting_chunks = self._supporting_chunk_cluster(evaluation_payload, retrieved_chunks)
        top_k = max(
            1,
            min(
                len(retrieved_chunks) or 1,
                evaluation_payload.top_k or self.default_top_k or len(retrieved_chunks) or 1,
            ),
        )
        top_chunks = retrieved_chunks[:top_k]
        question_aspects = extract_question_aspects(evaluation_payload.question)
        reference_units = self._build_reference_units(evaluation_payload, question_aspects, supporting_chunks)
        chunk_relevance = self._score_retrieved_chunks(
            evaluation_payload.question,
            evaluation_payload.generated_answer,
            retrieved_chunks,
            reference_units,
        )

        retrieval_metrics = self._evaluate_retrieval(
            evaluation_payload,
            chunk_relevance,
            retrieved_chunks,
            top_chunks,
            reference_units,
        )
        generation_metrics = self._evaluate_generation(
            evaluation_payload,
            supporting_chunks or retrieved_chunks,
            question_aspects,
            reference_units,
        )
        overall_metrics = self._evaluate_overall(
            evaluation_payload,
            retrieval_metrics,
            generation_metrics,
            question_aspects,
            supporting_chunks=supporting_chunks or retrieved_chunks,
        )
        scores = self._build_scores(retrieval_metrics, generation_metrics, overall_metrics)

        self._log_metrics(
            evaluation_payload,
            retrieval_metrics,
            generation_metrics,
            overall_metrics,
            scores,
        )

        return {
            # ── Existing nested structure (backward-compatible) ──────
            "retrieval": retrieval_metrics,
            "generation": generation_metrics,
            "overall": overall_metrics,
            "scores": scores,
            "supporting_chunks": list(supporting_chunks),
            # ── Flat aliases for frontend evaluation dashboard ───────
            # The dashboard expects top-level keys; these are direct
            # pointers into the nested dicts above.
            "precision": retrieval_metrics.get("precision_at_k"),
            "recall": retrieval_metrics.get("recall_at_k"),
            "f1": retrieval_metrics.get("f1_score"),
            "faithfulness": generation_metrics.get("faithfulness"),
            "answer_relevance": generation_metrics.get("answer_relevance"),
            "context_recall": retrieval_metrics.get("context_recall"),
            "rag_score": scores.get("rag_score"),
        }

    def _build_reference_units(
        self,
        payload: RAGEvaluationPayload,
        question_aspects: Sequence[str],
        supporting_chunks: Sequence[str],
    ) -> list[str]:
        # Best case: caller provided known-relevant chunks.
        if payload.relevant_chunks:
            return unique_non_empty_texts(payload.relevant_chunks)

        if supporting_chunks:
            return unique_non_empty_texts(
                [
                    *supporting_chunks,
                    *(
                        sentence
                        for chunk in supporting_chunks
                        for sentence in split_sentences(chunk)
                    ),
                ]
            )

        # Second best: ground-truth answer sentences.
        if payload.ground_truth.strip():
            return unique_non_empty_texts(split_sentences(payload.ground_truth))

        # Fallback: use question aspects AND the full question text.
        # Including the full question ensures at least one sentence-length
        # reference unit exists, which prevents coverage_ratio from
        # under-scoring due to short-fragment token asymmetry (Bug #1).
        units: list[str] = []
        if question_aspects:
            units.extend(question_aspects)
        question_text = payload.question.strip()
        if question_text and question_text not in units:
            units.append(question_text)

        return unique_non_empty_texts(units) or unique_non_empty_texts(
            split_sentences(payload.question)
        )


    def _score_retrieved_chunks(
        self,
        question: str,
        generated_answer: str,
        chunks: Sequence[str],
        reference_units: Sequence[str],
    ) -> list[dict[str, float]]:
        reference_text = " ".join(reference_units).strip() or question.strip()
        scored_chunks: list[dict[str, float]] = []

        for index, chunk in enumerate(chunks, start=1):
            question_similarity = self.similarity_backend.score(question, chunk)
            reference_similarity = self.similarity_backend.score(reference_text, chunk)
            keyword_overlap = max(
                keyword_overlap_ratio(question, chunk),
                keyword_overlap_ratio(reference_text, chunk),
            )
            coverage_score = max(
                (
                    support_score(unit, chunk, self.similarity_backend)
                    for unit in reference_units
                ),
                default=0.0,
            )
            combined_score = clamp(
                0.32 * question_similarity
                + 0.28 * reference_similarity
                + 0.20 * coverage_score
                + 0.20 * keyword_overlap
            )
            is_relevant = (
                combined_score >= 0.45
                or coverage_score >= 0.52
                or keyword_overlap >= 0.38
            )
            scored_chunks.append(
                {
                    "rank": float(index),
                    "question_similarity": question_similarity,
                    "reference_similarity": reference_similarity,
                    "keyword_overlap": keyword_overlap,
                    "coverage_score": coverage_score,
                    "combined_score": combined_score,
                    "relevant": 1.0 if is_relevant else 0.0,
                }
            )

        return scored_chunks

    def _evaluate_retrieval(
        self,
        payload: RAGEvaluationPayload,
        scored_chunks: Sequence[dict[str, float]],
        retrieved_chunks: Sequence[str],
        top_chunks: Sequence[str],
        reference_units: Sequence[str],
    ) -> dict[str, Any]:
        relevant_labels = [score["relevant"] for score in scored_chunks]
        relevant_top_k = sum(relevant_labels[: len(top_chunks)])
        precision_at_k = safe_divide(relevant_top_k, len(top_chunks))
        recall_at_k = _coverage_token_overlap(reference_units, top_chunks)
        f1_score = safe_divide(
            2 * precision_at_k * recall_at_k,
            precision_at_k + recall_at_k,
        ) if (precision_at_k or recall_at_k) else 0.0

        reciprocal_rank = 0.0
        for index, label in enumerate(relevant_labels, start=1):
            if label:
                reciprocal_rank = 1.0 / index
                break

        precision_sum = 0.0
        hits = 0
        for index, label in enumerate(relevant_labels, start=1):
            if not label:
                continue
            hits += 1
            precision_sum += hits / index
        mean_average_precision = safe_divide(precision_sum, hits)

        context_relevance = safe_mean(
            score["question_similarity"] for score in scored_chunks
        )
        context_precision = safe_divide(sum(relevant_labels), len(retrieved_chunks))
        context_recall = _coverage_token_overlap(reference_units, retrieved_chunks)
        context_sufficiency = clamp(
            0.65 * context_recall
            + 0.35 * safe_mean(
                score["combined_score"] for score in scored_chunks[: min(3, len(scored_chunks))]
            )
        )
        aggregate_score = clamp(
            (0.30 * recall_at_k)
            + (0.18 * context_recall)
            + (0.14 * precision_at_k)
            + (0.10 * context_precision)
            + (0.10 * context_sufficiency)
            + (0.08 * reciprocal_rank)
            + (0.05 * mean_average_precision)
            + (0.05 * context_relevance)
        )

        return {
            "k": len(top_chunks),
            "precision_at_k": rounded_metric(precision_at_k),
            "recall_at_k": rounded_metric(recall_at_k),
            "f1_score": rounded_metric(f1_score),
            "mrr": rounded_metric(reciprocal_rank),
            "map": rounded_metric(mean_average_precision),
            "context_relevance_score": rounded_metric(context_relevance),
            "context_sufficiency": rounded_metric(context_sufficiency),
            "context_recall": rounded_metric(context_recall),
            "context_precision": rounded_metric(context_precision),
            "aggregate_score": rounded_metric(aggregate_score),
        }

    def _evaluate_generation(
        self,
        payload: RAGEvaluationPayload,
        supporting_chunks: Sequence[str],
        question_aspects: Sequence[str],
        reference_units: Sequence[str],
    ) -> dict[str, Any]:
        """Evaluate answer generation quality against *supporting* chunks only.

        The caller passes supporting (semantically clustered) chunks, NOT the
        full retrieved set.  This prevents faithfulness being diluted by
        unrelated chunks that happen to be in the retrieval result.
        """
        answer_relevance = self.similarity_backend.score(
            payload.question,
            payload.generated_answer,
        )
        answer_sentences = split_sentences(payload.generated_answer)
        answer_support_scores = coverage_scores(
            answer_sentences,
            supporting_chunks,
            self.similarity_backend,
        )
        faithfulness = safe_mean(answer_support_scores)
        exact_grounding_ratio = _exact_grounding_ratio(
            payload.generated_answer,
            supporting_chunks,
            self.similarity_backend,
        )
        hallucination_score = clamp(1.0 - faithfulness)
        answer_coverage_units = reference_units or question_aspects
        answer_coverage = _coverage_token_overlap(answer_coverage_units, answer_sentences)
        extractive_bonus = _extractive_answer_bonus(payload.generated_answer, supporting_chunks)

        text_reference, text_reference_source = self._best_overlap_reference_text(payload, supporting_chunks)
        bleu = bleu_score(text_reference, payload.generated_answer) if text_reference else 0.0
        rouge_l = rouge_l_score(text_reference, payload.generated_answer) if text_reference else 0.0
        meteor = meteor_score(text_reference, payload.generated_answer) if text_reference else 0.0
        bert_score_value = (
            bertscore_f1(
                text_reference,
                payload.generated_answer,
                model_name=self.bertscore_model_name,
                disabled=not self.enable_bertscore,
            )
            if text_reference
            else 0.0
        )

        text_overlap_score = safe_mean(
            metric
            for metric in (bleu, rouge_l, meteor, bert_score_value)
            if metric is not None
        )
        aggregate_score = clamp(
            (0.38 * faithfulness)
            + (0.22 * exact_grounding_ratio)
            + (0.16 * answer_coverage)
            + (0.12 * answer_relevance)
            + (0.07 * (1.0 - hallucination_score))
            + (0.05 * text_overlap_score)
            + extractive_bonus
        )

        return {
            "answer_relevance": rounded_metric(answer_relevance),
            "faithfulness": rounded_metric(faithfulness),
            "exact_grounding_ratio": rounded_metric(exact_grounding_ratio),
            "hallucination_score": rounded_metric(hallucination_score),
            "extractive_bonus": rounded_metric(extractive_bonus),
            "bleu": rounded_metric(bleu),
            "rouge_l": rounded_metric(rouge_l),
            "meteor": rounded_metric(meteor),
            "bertscore_f1": rounded_metric(bert_score_value),
            "text_reference_source": text_reference_source,
            "answer_coverage": rounded_metric(answer_coverage),
            "aggregate_score": rounded_metric(aggregate_score),
        }

    def _evaluate_overall(
        self,
        payload: RAGEvaluationPayload,
        retrieval_metrics: Mapping[str, Any],
        generation_metrics: Mapping[str, Any],
        question_aspects: Sequence[str],
        *,
        supporting_chunks: Sequence[str],
    ) -> dict[str, Any]:
        normalized_answer = " ".join(tokenize(payload.generated_answer))
        reference_text, reference_source = self._best_overlap_reference_text(payload, supporting_chunks or payload.retrieved_chunks)
        normalized_reference = " ".join(tokenize(reference_text))
        exact_match = (
            1.0
            if normalized_reference and normalized_answer == normalized_reference
            else 0.0
        )
        exact_match_metric = exact_match if normalized_reference else 0.0

        semantic_similarity = (
            self.similarity_backend.score(payload.generated_answer, reference_text)
            if reference_text
            else self.similarity_backend.score(payload.question, payload.generated_answer)
        )
        answer_correctness = safe_mean(
            [
                semantic_similarity,
                exact_match_metric,
                generation_metrics.get("faithfulness"),
                generation_metrics.get("exact_grounding_ratio"),
                generation_metrics.get("answer_coverage")
                if question_aspects
                else generation_metrics.get("answer_relevance"),
            ]
        )
        noise_ratio = 1.0 - float(retrieval_metrics.get("context_precision") or 0.0)
        hallucination_score = float(generation_metrics.get("hallucination_score") or 0.0)
        noise_sensitivity = clamp(noise_ratio * hallucination_score)

        return {
            "exact_match": rounded_metric(exact_match_metric),
            "semantic_similarity": rounded_metric(semantic_similarity),
            "reference_source": reference_source if reference_text else "none",
            "answer_correctness": rounded_metric(answer_correctness),
            "latency": {
                "retrieval_time": rounded_metric(payload.retrieval_time),
                "generation_time": rounded_metric(payload.generation_time),
                "total_time": rounded_metric(
                    (payload.retrieval_time or 0.0) + (payload.generation_time or 0.0)
                    if payload.retrieval_time is not None or payload.generation_time is not None
                    else None
                ),
            },
            "answer_coverage": generation_metrics.get("answer_coverage"),
            "noise_sensitivity": rounded_metric(noise_sensitivity),
        }

    def _build_scores(
        self,
        retrieval_metrics: Mapping[str, Any],
        generation_metrics: Mapping[str, Any],
        overall_metrics: Mapping[str, Any],
    ) -> dict[str, Any]:
        retrieval_score = float(retrieval_metrics.get("aggregate_score") or 0.0)
        generation_score = float(generation_metrics.get("aggregate_score") or 0.0)
        semantic_accuracy_score = safe_mean(
            [
                overall_metrics.get("semantic_similarity"),
                overall_metrics.get("answer_correctness"),
                overall_metrics.get("exact_match"),
                generation_metrics.get("exact_grounding_ratio"),
            ]
        )
        rag_score = (
            0.30 * retrieval_score
            + 0.50 * generation_score
            + 0.20 * semantic_accuracy_score
        )

        return {
            "retrieval_score": rounded_metric(retrieval_score),
            "generation_score": rounded_metric(generation_score),
            "semantic_accuracy_score": rounded_metric(semantic_accuracy_score),
            "rag_score": rounded_metric(rag_score),
        }

    def _log_metrics(
        self,
        payload: RAGEvaluationPayload,
        retrieval_metrics: Mapping[str, Any],
        generation_metrics: Mapping[str, Any],
        overall_metrics: Mapping[str, Any],
        scores: Mapping[str, Any],
    ) -> None:
        question_preview = payload.question[:180]
        chunk_count = len(payload.retrieved_chunks)

        for section_name, metric_group in (
            ("retrieval", retrieval_metrics),
            ("generation", generation_metrics),
            ("overall", overall_metrics),
            ("scores", scores),
        ):
            for metric_name, metric_value in metric_group.items():
                if isinstance(metric_value, Mapping):
                    for nested_name, nested_value in metric_value.items():
                        log_event(
                            "RAG_EVALUATION_METRIC",
                            section=section_name,
                            metric=f"{metric_name}.{nested_name}",
                            value=nested_value,
                            question_preview=question_preview,
                            chunk_count=chunk_count,
                        )
                    continue

                log_event(
                    "RAG_EVALUATION_METRIC",
                    section=section_name,
                    metric=metric_name,
                    value=metric_value,
                    question_preview=question_preview,
                    chunk_count=chunk_count,
                )

        logger.info(
            "RAG evaluation completed for %r with rag_score=%s",
            question_preview,
            scores.get("rag_score"),
        )


@lru_cache(maxsize=1)
def get_rag_evaluator() -> RAGEvaluator:
    return RAGEvaluator()


def evaluate_rag_payload(payload: Mapping[str, Any] | RAGEvaluationPayload) -> dict[str, Any]:
    return get_rag_evaluator().evaluate(payload)

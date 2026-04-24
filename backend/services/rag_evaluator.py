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

    def evaluate(self, payload: Mapping[str, Any] | RAGEvaluationPayload) -> dict[str, Any]:
        evaluation_payload = RAGEvaluationPayload.from_input(payload)
        retrieved_chunks = unique_non_empty_texts(evaluation_payload.retrieved_chunks)
        top_k = max(
            1,
            min(
                len(retrieved_chunks) or 1,
                evaluation_payload.top_k or self.default_top_k or len(retrieved_chunks) or 1,
            ),
        )
        top_chunks = retrieved_chunks[:top_k]
        question_aspects = extract_question_aspects(evaluation_payload.question)
        reference_units = self._build_reference_units(evaluation_payload, question_aspects)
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
            retrieved_chunks,
            question_aspects,
        )
        overall_metrics = self._evaluate_overall(
            evaluation_payload,
            retrieval_metrics,
            generation_metrics,
            question_aspects,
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
            "retrieval": retrieval_metrics,
            "generation": generation_metrics,
            "overall": overall_metrics,
            "scores": scores,
        }

    def _build_reference_units(
        self,
        payload: RAGEvaluationPayload,
        question_aspects: Sequence[str],
    ) -> list[str]:
        if payload.relevant_chunks:
            return unique_non_empty_texts(payload.relevant_chunks)

        if payload.ground_truth.strip():
            return unique_non_empty_texts(split_sentences(payload.ground_truth))

        if question_aspects:
            return list(question_aspects)

        return unique_non_empty_texts(split_sentences(payload.generated_answer))

    def _score_retrieved_chunks(
        self,
        question: str,
        generated_answer: str,
        chunks: Sequence[str],
        reference_units: Sequence[str],
    ) -> list[dict[str, float]]:
        reference_text = generated_answer.strip() or question.strip()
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
        recall_at_k = coverage_ratio(
            reference_units,
            top_chunks,
            self.similarity_backend,
        )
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
        context_recall = coverage_ratio(
            reference_units,
            retrieved_chunks,
            self.similarity_backend,
        )
        context_sufficiency = clamp(
            0.65 * context_recall
            + 0.35 * safe_mean(
                score["combined_score"] for score in scored_chunks[: min(3, len(scored_chunks))]
            )
        )

        aggregate_score = safe_mean(
            [
                precision_at_k,
                recall_at_k,
                f1_score,
                reciprocal_rank,
                mean_average_precision,
                context_relevance,
                context_sufficiency,
                context_recall,
                context_precision,
            ]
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
        retrieved_chunks: Sequence[str],
        question_aspects: Sequence[str],
    ) -> dict[str, Any]:
        answer_relevance = self.similarity_backend.score(
            payload.question,
            payload.generated_answer,
        )
        answer_sentences = split_sentences(payload.generated_answer)
        answer_support_scores = coverage_scores(
            answer_sentences,
            retrieved_chunks,
            self.similarity_backend,
        )
        faithfulness = safe_mean(answer_support_scores)
        hallucination_score = clamp(1.0 - faithfulness)
        answer_coverage = coverage_ratio(
            question_aspects,
            answer_sentences,
            self.similarity_backend,
        )

        bleu = bleu_score(payload.ground_truth, payload.generated_answer)
        rouge_l = rouge_l_score(payload.ground_truth, payload.generated_answer)
        meteor = meteor_score(payload.ground_truth, payload.generated_answer)
        bert_score_value = bertscore_f1(
            payload.ground_truth,
            payload.generated_answer,
            model_name=self.bertscore_model_name,
            disabled=not self.enable_bertscore,
        )

        aggregate_inputs = [
            answer_relevance,
            faithfulness,
            1.0 - hallucination_score,
            answer_coverage,
        ]
        aggregate_inputs.extend(
            metric
            for metric in (bleu, rouge_l, meteor, bert_score_value)
            if metric is not None
        )
        aggregate_score = safe_mean(aggregate_inputs)

        return {
            "answer_relevance": rounded_metric(answer_relevance),
            "faithfulness": rounded_metric(faithfulness),
            "hallucination_score": rounded_metric(hallucination_score),
            "bleu": rounded_metric(bleu),
            "rouge_l": rounded_metric(rouge_l),
            "meteor": rounded_metric(meteor),
            "bertscore_f1": rounded_metric(bert_score_value),
            "answer_coverage": rounded_metric(answer_coverage),
            "aggregate_score": rounded_metric(aggregate_score),
        }

    def _evaluate_overall(
        self,
        payload: RAGEvaluationPayload,
        retrieval_metrics: Mapping[str, Any],
        generation_metrics: Mapping[str, Any],
        question_aspects: Sequence[str],
    ) -> dict[str, Any]:
        normalized_answer = " ".join(tokenize(payload.generated_answer))
        normalized_ground_truth = " ".join(tokenize(payload.ground_truth))
        exact_match = (
            1.0
            if normalized_ground_truth and normalized_answer == normalized_ground_truth
            else 0.0
        )

        semantic_similarity = (
            self.similarity_backend.score(payload.generated_answer, payload.ground_truth)
            if payload.ground_truth.strip()
            else self.similarity_backend.score(payload.question, payload.generated_answer)
        )
        answer_correctness = safe_mean(
            [
                semantic_similarity,
                exact_match if payload.ground_truth.strip() else None,
                generation_metrics.get("faithfulness"),
                generation_metrics.get("answer_coverage")
                if question_aspects
                else generation_metrics.get("answer_relevance"),
            ]
        )
        noise_ratio = 1.0 - float(retrieval_metrics.get("context_precision") or 0.0)
        hallucination_score = float(generation_metrics.get("hallucination_score") or 0.0)
        noise_sensitivity = clamp(noise_ratio * hallucination_score)

        return {
            "exact_match": rounded_metric(exact_match),
            "semantic_similarity": rounded_metric(semantic_similarity),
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
            ]
        )
        rag_score = (
            0.4 * retrieval_score
            + 0.4 * generation_score
            + 0.2 * semantic_accuracy_score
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

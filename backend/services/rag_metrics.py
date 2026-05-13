from __future__ import annotations

import logging
import math
import os
import re
from collections import Counter
from functools import lru_cache
from threading import RLock
from typing import Iterable, Sequence

logger = logging.getLogger(__name__)

try:  # pragma: no cover - optional dependency path
    from bert_score import score as bert_score_function
except Exception:  # pragma: no cover - optional dependency path
    bert_score_function = None

try:  # pragma: no cover - optional dependency path
    from nltk.translate.meteor_score import meteor_score as nltk_meteor_score
except Exception:  # pragma: no cover - optional dependency path
    nltk_meteor_score = None

try:  # pragma: no cover - optional dependency path
    from rouge_score import rouge_scorer
except Exception:  # pragma: no cover - optional dependency path
    rouge_scorer = None

try:  # pragma: no cover - optional dependency path
    from sentence_transformers import SentenceTransformer
except Exception:  # pragma: no cover - optional dependency path
    SentenceTransformer = None

try:  # pragma: no cover - optional dependency path
    from sklearn.metrics.pairwise import cosine_similarity as sklearn_cosine_similarity
except Exception:  # pragma: no cover - optional dependency path
    sklearn_cosine_similarity = None


WORD_RE = re.compile(r"[a-z0-9]+")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
CLAUSE_SPLIT_RE = re.compile(r"\s*(?:,|;|\band\b|\bor\b|\?|/)\s*", re.IGNORECASE)
STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "do",
    "does",
    "for",
    "from",
    "how",
    "if",
    "in",
    "is",
    "it",
    "me",
    "of",
    "on",
    "or",
    "please",
    "should",
    "tell",
    "that",
    "the",
    "their",
    "them",
    "there",
    "these",
    "this",
    "to",
    "us",
    "was",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "with",
    "you",
    "your",
}


def clamp(value: float, lower: float = 0.0, upper: float = 1.0) -> float:
    return max(lower, min(upper, float(value)))


def safe_divide(numerator: float, denominator: float) -> float:
    if not denominator:
        return 0.0
    return float(numerator) / float(denominator)


def safe_mean(values: Iterable[float]) -> float:
    numeric_values = [float(value) for value in values if value is not None]
    if not numeric_values:
        return 0.0
    return sum(numeric_values) / len(numeric_values)


def rounded_metric(value, digits: int = 4):
    if value is None:
        return None
    return round(float(value), digits)


def normalize_text(text: str) -> str:
    return " ".join(WORD_RE.findall(str(text or "").lower()))


def tokenize(text: str) -> list[str]:
    return WORD_RE.findall(str(text or "").lower())


def split_sentences(text: str) -> list[str]:
    raw_sentences = [
        sentence.strip()
        for sentence in SENTENCE_SPLIT_RE.split(str(text or "").strip())
        if sentence.strip()
    ]
    return raw_sentences or ([str(text).strip()] if str(text or "").strip() else [])


def unique_non_empty_texts(values: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []

    for value in values:
        text = str(value or "").strip()
        if not text or text in seen:
            continue
        seen.add(text)
        ordered.append(text)

    return ordered


def extract_question_aspects(question: str) -> list[str]:
    text = str(question or "").strip()

    if not text:
        return []

    clauses = [part.strip() for part in CLAUSE_SPLIT_RE.split(text) if part.strip()]
    aspects: list[str] = []

    for clause in clauses:
        keywords = [
            token
            for token in tokenize(clause)
            if token not in STOPWORDS and len(token) > 2
        ]
        if keywords:
            aspects.append(" ".join(keywords))

    if not aspects:
        aspects.append(" ".join(tokenize(text)))

    return unique_non_empty_texts(aspects)


def jaccard_similarity(left: str, right: str) -> float:
    left_terms = set(tokenize(left))
    right_terms = set(tokenize(right))

    if not left_terms or not right_terms:
        return 0.0

    return safe_divide(len(left_terms & right_terms), len(left_terms | right_terms))


def token_f1_score(left: str, right: str) -> float:
    left_counts = Counter(tokenize(left))
    right_counts = Counter(tokenize(right))

    if not left_counts or not right_counts:
        return 0.0

    overlap = sum(min(count, right_counts[token]) for token, count in left_counts.items())
    precision = safe_divide(overlap, sum(left_counts.values()))
    recall = safe_divide(overlap, sum(right_counts.values()))

    if not precision and not recall:
        return 0.0

    return safe_divide(2 * precision * recall, precision + recall)


def lexical_similarity(left: str, right: str) -> float:
    normalized_left = normalize_text(left)
    normalized_right = normalize_text(right)

    if not normalized_left or not normalized_right:
        return 0.0

    if normalized_left == normalized_right:
        return 1.0

    if normalized_left in normalized_right or normalized_right in normalized_left:
        return 0.92

    return clamp(
        0.55 * token_f1_score(normalized_left, normalized_right)
        + 0.45 * jaccard_similarity(normalized_left, normalized_right)
    )


def keyword_overlap_ratio(reference_text: str, candidate_text: str) -> float:
    reference_terms = {
        token
        for token in tokenize(reference_text)
        if token not in STOPWORDS and (len(token) > 2 or token.isdigit())
    }
    candidate_terms = {
        token
        for token in tokenize(candidate_text)
        if token not in STOPWORDS and (len(token) > 2 or token.isdigit())
    }

    if not reference_terms or not candidate_terms:
        return 0.0

    return safe_divide(len(reference_terms & candidate_terms), len(reference_terms))


class SimilarityBackend:
    def __init__(self, *, model_name: str | None = None, disable_embeddings: bool = False):
        self.model_name = model_name or os.getenv(
            "EMBEDDING_MODEL_NAME",
            "sentence-transformers/all-MiniLM-L6-v2",
        )
        self.disable_embeddings = disable_embeddings or os.getenv(
            "RAG_EVALUATOR_DISABLE_EMBEDDINGS",
            "0",
        ) == "1"
        self._embedding_cache: dict[str, object] = {}
        self._embedding_failed = False
        self._lock = RLock()

    @staticmethod
    @lru_cache(maxsize=2)
    def _load_model(model_name: str):
        if SentenceTransformer is None:
            raise RuntimeError("sentence-transformers is not installed.")

        try:
            return SentenceTransformer(model_name, local_files_only=True)
        except Exception:
            return SentenceTransformer(model_name)

    def _prepare_embeddings(self, texts: Sequence[str]) -> None:
        if self.disable_embeddings or self._embedding_failed:
            return

        pending_texts = unique_non_empty_texts(
            text for text in texts if text and text not in self._embedding_cache
        )

        if not pending_texts:
            return

        with self._lock:
            pending_texts = [
                text for text in pending_texts if text not in self._embedding_cache
            ]

            if not pending_texts or self._embedding_failed:
                return

            try:
                model = self._load_model(self.model_name)
                vectors = model.encode(
                    pending_texts,
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
                for text, vector in zip(pending_texts, vectors):
                    self._embedding_cache[text] = vector
            except Exception as exc:  # pragma: no cover - depends on local model state
                self._embedding_failed = True
                logger.warning(
                    "RAG evaluator falling back to lexical similarity because the embedding model "
                    "could not be loaded: %s",
                    exc,
                )

    def score(self, left: str, right: str) -> float:
        left_text = str(left or "").strip()
        right_text = str(right or "").strip()

        if not left_text or not right_text:
            return 0.0

        self._prepare_embeddings((left_text, right_text))

        left_embedding = self._embedding_cache.get(left_text)
        right_embedding = self._embedding_cache.get(right_text)

        if left_embedding is not None and right_embedding is not None:
            try:
                if sklearn_cosine_similarity is not None:
                    similarity = sklearn_cosine_similarity(
                        [left_embedding],
                        [right_embedding],
                    )[0][0]
                else:
                    numerator = sum(
                        float(left_value) * float(right_value)
                        for left_value, right_value in zip(left_embedding, right_embedding)
                    )
                    left_norm = math.sqrt(
                        sum(float(value) * float(value) for value in left_embedding)
                    )
                    right_norm = math.sqrt(
                        sum(float(value) * float(value) for value in right_embedding)
                    )
                    similarity = safe_divide(numerator, left_norm * right_norm)
                return clamp(similarity)
            except Exception:
                logger.debug(
                    "RAG evaluator cosine similarity failed, using lexical fallback.",
                    exc_info=True,
                )

        return lexical_similarity(left_text, right_text)


def support_score(claim: str, evidence: str, similarity_backend: SimilarityBackend) -> float:
    normalized_claim = normalize_text(claim)
    normalized_evidence = normalize_text(evidence)

    if not normalized_claim or not normalized_evidence:
        return 0.0

    if normalized_claim == normalized_evidence:
        return 1.0

    if normalized_claim in normalized_evidence:
        return 0.98

    lexical_score = lexical_similarity(normalized_claim, normalized_evidence)
    semantic_score = similarity_backend.score(normalized_claim, normalized_evidence)
    return clamp(0.55 * semantic_score + 0.45 * lexical_score)


def coverage_scores(
    units: Sequence[str],
    evidences: Sequence[str],
    similarity_backend: SimilarityBackend,
) -> list[float]:
    if not units:
        return []

    if not evidences:
        return [0.0 for _ in units]

    scores: list[float] = []
    for unit in units:
        scores.append(
            max(
                (support_score(unit, evidence, similarity_backend) for evidence in evidences),
                default=0.0,
            )
        )
    return scores


def coverage_ratio(
    units: Sequence[str],
    evidences: Sequence[str],
    similarity_backend: SimilarityBackend,
    *,
    threshold: float | None = None,
) -> float:
    """Fraction of *units* that are covered by at least one *evidence*.

    When *threshold* is ``None`` (the default) an adaptive threshold is
    used: if the reference units are short keyword fragments (avg < 6
    tokens) the threshold drops to **0.30** because short phrases
    naturally produce lower ``support_score`` values when compared
    against long evidence texts due to token-count asymmetry in the
    Jaccard / F1 components.  For longer, sentence-level units the
    classic 0.50 threshold is used.
    """
    scores = coverage_scores(units, evidences, similarity_backend)
    if not scores:
        return 0.0

    if threshold is None:
        avg_unit_tokens = safe_divide(
            sum(len(tokenize(u)) for u in units), len(units)
        )
        # Short keyword fragments (< 6 tokens) get a relaxed threshold
        # because Jaccard/F1 are structurally low for short-vs-long
        # comparisons.  Sentence-length units keep the strict threshold.
        threshold = 0.30 if avg_unit_tokens < 6 else 0.50

    return safe_divide(sum(1 for score in scores if score >= threshold), len(scores))


def ngrams(tokens: Sequence[str], size: int) -> list[tuple[str, ...]]:
    if size <= 0 or len(tokens) < size:
        return []
    return [tuple(tokens[index:index + size]) for index in range(len(tokens) - size + 1)]


def bleu_score(reference: str, candidate: str, *, max_order: int = 4) -> float | None:
    reference_tokens = tokenize(reference)
    candidate_tokens = tokenize(candidate)

    if not reference_tokens or not candidate_tokens:
        return None

    precisions: list[float] = []
    max_effective_order = min(max_order, len(candidate_tokens), len(reference_tokens))
    for order in range(1, max_effective_order + 1):
        candidate_ngrams = Counter(ngrams(candidate_tokens, order))
        reference_ngrams = Counter(ngrams(reference_tokens, order))

        overlap = sum(
            min(count, reference_ngrams.get(gram, 0))
            for gram, count in candidate_ngrams.items()
        )
        precisions.append((overlap + 1.0) / (sum(candidate_ngrams.values()) + 1.0))

    if not any(precisions):
        return 0.0

    brevity_penalty = 1.0
    if len(candidate_tokens) < len(reference_tokens):
        brevity_penalty = math.exp(
            1.0 - safe_divide(len(reference_tokens), len(candidate_tokens))
        )

    return clamp(
        brevity_penalty * math.exp(safe_mean(math.log(value) for value in precisions))
    )


def longest_common_subsequence(left_tokens: Sequence[str], right_tokens: Sequence[str]) -> int:
    if not left_tokens or not right_tokens:
        return 0

    previous_row = [0] * (len(right_tokens) + 1)
    for left_token in left_tokens:
        current_row = [0]
        for index, right_token in enumerate(right_tokens, start=1):
            if left_token == right_token:
                current_row.append(previous_row[index - 1] + 1)
            else:
                current_row.append(max(previous_row[index], current_row[-1]))
        previous_row = current_row
    return previous_row[-1]


def rouge_l_score(reference: str, candidate: str) -> float | None:
    if not str(reference or "").strip() or not str(candidate or "").strip():
        return None

    if rouge_scorer is not None:  # pragma: no branch - fast path when installed
        scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
        return clamp(scorer.score(reference, candidate)["rougeL"].fmeasure)

    reference_tokens = tokenize(reference)
    candidate_tokens = tokenize(candidate)

    if not reference_tokens or not candidate_tokens:
        return None

    lcs = longest_common_subsequence(reference_tokens, candidate_tokens)
    precision = safe_divide(lcs, len(candidate_tokens))
    recall = safe_divide(lcs, len(reference_tokens))

    if not precision and not recall:
        return 0.0

    beta_square = 1.2 ** 2
    return clamp(
        safe_divide((1 + beta_square) * precision * recall, recall + beta_square * precision)
    )


def _fragmentation_penalty(reference_tokens: list[str], candidate_tokens: list[str]) -> float:
    if not reference_tokens or not candidate_tokens:
        return 0.0

    reference_positions: dict[str, list[int]] = {}
    for index, token in enumerate(reference_tokens):
        reference_positions.setdefault(token, []).append(index)

    matched_positions: list[int] = []
    last_position = -1
    for token in candidate_tokens:
        positions = reference_positions.get(token, [])
        next_position = next(
            (position for position in positions if position > last_position),
            None,
        )
        if next_position is None and positions:
            next_position = positions[0]
        if next_position is None:
            continue
        matched_positions.append(next_position)
        last_position = next_position

    matches = len(matched_positions)
    if matches == 0:
        return 1.0

    chunks = 1
    for index in range(1, matches):
        if matched_positions[index] != matched_positions[index - 1] + 1:
            chunks += 1

    return 0.5 * ((chunks / matches) ** 3)


def meteor_score(reference: str, candidate: str) -> float | None:
    reference_tokens = tokenize(reference)
    candidate_tokens = tokenize(candidate)

    if not reference_tokens or not candidate_tokens:
        return None

    if nltk_meteor_score is not None:  # pragma: no branch - optional dependency path
        try:
            return clamp(nltk_meteor_score([reference_tokens], candidate_tokens))
        except LookupError:
            logger.warning(
                "NLTK METEOR resources are unavailable, using the built-in fallback scorer."
            )
        except Exception:
            logger.debug("NLTK METEOR scoring failed, using fallback.", exc_info=True)

    reference_counts = Counter(reference_tokens)
    candidate_counts = Counter(candidate_tokens)
    matches = sum(
        min(count, candidate_counts.get(token, 0))
        for token, count in reference_counts.items()
    )

    if not matches:
        return 0.0

    precision = safe_divide(matches, len(candidate_tokens))
    recall = safe_divide(matches, len(reference_tokens))
    harmonic_mean = safe_divide(10 * precision * recall, recall + 9 * precision)
    penalty = _fragmentation_penalty(reference_tokens, candidate_tokens)
    return clamp(harmonic_mean * (1.0 - penalty))


def bertscore_f1(
    reference: str,
    candidate: str,
    *,
    model_name: str | None = None,
    disabled: bool = False,
) -> float | None:
    if disabled or bert_score_function is None:
        return None

    if not str(reference or "").strip() or not str(candidate or "").strip():
        return None

    score_model_name = model_name or os.getenv(
        "RAG_EVALUATOR_BERTSCORE_MODEL",
        "distilbert-base-uncased",
    )

    try:  # pragma: no cover - requires optional dependency and model availability
        _, _, f1_values = bert_score_function(
            [candidate],
            [reference],
            lang="en",
            model_type=score_model_name,
            verbose=False,
            rescale_with_baseline=False,
        )
        return clamp(float(f1_values[0]))
    except Exception as exc:  # pragma: no cover - depends on model availability
        logger.warning("BERTScore unavailable for this evaluation run: %s", exc)
        return None

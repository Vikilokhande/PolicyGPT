from __future__ import annotations

import math
import re
from collections import Counter
from functools import lru_cache

from . import config
from .bm25_index import accessible_bm25_documents, bm25_index_doc_count, bm25_index_status, rebuild_bm25_index
from .context_utils import trace_log
from .logging_utils import log_event
from .normalization import cached_normalize_text, chunk_id_key, document_text, document_text_hash, normalize_document_id
from .query_processing import build_query_profile
from .request_cache import cache_miss_sentinel, get_cached, set_cached
from .scoring import raw_score_relevance

_WORD_RE = re.compile(r"[a-z0-9]+")
_SHORT_TERM_ALLOWLIST = {"hr", "it"}
_EXACT_TERM_STOPWORDS = {
    *config.QUERY_STOPWORDS,
    *config.GENERIC_RELEVANCE_TERMS,
    "policy",
    "rule",
    "rules",
}


def _clamp_score(value: float) -> float:
    return max(0.0, min(1.0, float(value or 0.0)))


@lru_cache(maxsize=16384)
def _tokenize_text(text: str) -> tuple[str, ...]:
    return tuple(_WORD_RE.findall(cached_normalize_text(text or "")))


def _candidate_text(document) -> str:
    metadata = getattr(document, "metadata", {}) or {}
    return " ".join(
        part
        for part in (
            str(metadata.get("source_name") or metadata.get("source") or "").strip(),
            str(metadata.get("section_title") or metadata.get("section") or metadata.get("heading") or "").strip(),
            document_text(document),
        )
        if part
    ).strip()


def _candidate_key(document) -> tuple[str, object, str]:
    metadata = getattr(document, "metadata", {}) or {}
    return (
        normalize_document_id(metadata.get("document_id")),
        metadata.get("page"),
        chunk_id_key(document) or document_text_hash(document)[:24],
    )


def _query_terms(profile) -> tuple[str, ...]:
    selected_terms = []
    seen_terms = set()
    for term in (
        profile.get("specific_focus_terms")
        or profile.get("grounding_query_terms")
        or profile.get("original_focus_terms")
        or profile.get("query_terms")
        or ()
    ):
        normalized_term = str(term or "").strip().lower()
        if not normalized_term:
            continue
        if normalized_term in _EXACT_TERM_STOPWORDS:
            continue
        if len(normalized_term) <= 2 and normalized_term not in _SHORT_TERM_ALLOWLIST:
            continue
        if normalized_term in seen_terms:
            continue
        selected_terms.append(normalized_term)
        seen_terms.add(normalized_term)
    return tuple(selected_terms[:10])


def _phrase_terms(profile) -> tuple[str, ...]:
    phrases = []
    seen_phrases = set()
    normalized_question = " ".join(str(profile.get("normalized_question") or "").lower().split()).strip()
    if 1 < len(normalized_question.split()) <= 6:
        phrases.append(normalized_question)
        seen_phrases.add(normalized_question)
    for phrase in (
        profile.get("priority_phrases")
        or profile.get("focus_phrases")
        or ()
    ):
        normalized_phrase = " ".join(str(phrase or "").lower().split()).strip()
        if not normalized_phrase or normalized_phrase in seen_phrases:
            continue
        phrases.append(normalized_phrase)
        seen_phrases.add(normalized_phrase)
    return tuple(phrases[:10])


def _exact_query_hits(text: str, query_terms) -> int:
    normalized_text = cached_normalize_text(text or "")
    if not normalized_text:
        return 0

    hit_count = 0
    for term in query_terms or ():
        if " " in term:
            if term in normalized_text:
                hit_count += 1
        elif re.search(rf"\b{re.escape(term)}\b", normalized_text):
            hit_count += 1
    return hit_count


def _exact_phrase_hits(text: str, phrases) -> int:
    normalized_text = cached_normalize_text(text or "")
    return sum(1 for phrase in (phrases or ()) if phrase and phrase in normalized_text)


def _policy_keyword_hits(text: str) -> int:
    tokens = set(_tokenize_text(text))
    return sum(1 for token in tokens if token in config.POLICY_PRIORITY_TERMS)


def _context_completeness(text: str) -> float:
    normalized_text = " ".join(str(text or "").split()).strip()
    if not normalized_text:
        return 0.0

    token_count = len(_tokenize_text(normalized_text))
    sentence_count = len([sentence for sentence in re.split(r"(?<=[.!?])\s+|\n+", normalized_text) if sentence.strip()])
    completeness = min(1.0, token_count / 80.0)
    if sentence_count >= 2:
        completeness += 0.12
    if normalized_text[-1:] in {".", "!", "?"}:
        completeness += 0.1
    if token_count >= 18:
        completeness += 0.08
    return _clamp_score(completeness)


def _normalize_scores(values: dict[tuple[str, object, str], float]) -> dict[tuple[str, object, str], float]:
    if not values:
        return {}
    numeric_values = [float(value) for value in values.values()]
    max_value = max(numeric_values)
    min_value = min(numeric_values)
    if math.isclose(max_value, min_value):
        return {key: _clamp_score(max_value) for key in values}
    return {
        key: _clamp_score((float(value) - min_value) / (max_value - min_value))
        for key, value in values.items()
    }


def _annotate_metadata(document, **metadata_updates):
    metadata = dict(getattr(document, "metadata", {}) or {})
    metadata.update(metadata_updates)
    document.metadata = metadata
    return document


def _candidate_signature(candidates) -> tuple[tuple[str, object, str, float | None], ...]:
    signature = []
    for document, score in list(candidates or []):
        metadata = getattr(document, "metadata", {}) or {}
        signature.append(
            (
                normalize_document_id(metadata.get("document_id")),
                metadata.get("page"),
                chunk_id_key(document) or document_text_hash(document)[:24],
                None if score is None else round(float(score or 0.0), 6),
            )
        )
    return tuple(signature)


def score_bm25_candidates(question: str, documents, *, limit: int | None = None):
    profile = build_query_profile(question)
    query_terms = _query_terms(profile)
    candidate_documents = [document for document in documents or [] if document is not None and document_text(document)]
    phrase_terms = _phrase_terms(profile)
    scoped_doc_count = len(candidate_documents)
    if not query_terms:
        log_event(
            "BM25_RETRIEVAL_DEBUG",
            question=str(question or "")[:200],
            bm25_doc_count=scoped_doc_count,
            bm25_query_tokens=[],
            bm25_top_scores=[],
            detail="no_query_terms",
        )
        return []

    if not candidate_documents:
        log_event(
            "BM25_RETRIEVAL_DEBUG",
            question=str(question or "")[:200],
            bm25_doc_count=0,
            bm25_query_tokens=list(query_terms),
            bm25_top_scores=[],
            detail="no_candidate_documents",
        )
        return []

    candidate_tokens = {
        _candidate_key(document): _tokenize_text(_candidate_text(document))
        for document in candidate_documents
    }
    document_lengths = {
        key: max(1, len(tokens))
        for key, tokens in candidate_tokens.items()
    }
    average_length = max(1.0, sum(document_lengths.values()) / max(1, len(document_lengths)))

    document_frequency = Counter()
    for term in query_terms:
        for tokens in candidate_tokens.values():
            if term in tokens:
                document_frequency[term] += 1

    bm25_scores = {}
    for document in candidate_documents:
        key = _candidate_key(document)
        tokens = candidate_tokens.get(key) or ()
        if not tokens:
            continue
        token_counter = Counter(tokens)
        bm25_score = 0.0
        for term in query_terms:
            term_frequency = token_counter.get(term, 0)
            if term_frequency <= 0:
                continue
            df = max(0, int(document_frequency.get(term, 0)))
            idf = math.log(1.0 + ((len(candidate_documents) - df + 0.5) / (df + 0.5)))
            numerator = term_frequency * (config.HYBRID_BM25_K1 + 1.0)
            denominator = term_frequency + config.HYBRID_BM25_K1 * (
                1.0 - config.HYBRID_BM25_B + config.HYBRID_BM25_B * (document_lengths[key] / average_length)
            )
            bm25_score += idf * (numerator / max(denominator, 1e-6))

        candidate_text = _candidate_text(document)
        exact_hits = _exact_query_hits(candidate_text, query_terms)
        phrase_hits = _exact_phrase_hits(candidate_text, phrase_terms)
        full_query_phrase_hit = int(bool(phrase_terms and phrase_terms[0] in cached_normalize_text(candidate_text)))
        policy_hits = _policy_keyword_hits(candidate_text)
        completeness = _context_completeness(candidate_text)
        bm25_score += min(0.65, exact_hits * 0.10)
        bm25_score += min(0.50, phrase_hits * 0.12)
        bm25_score += full_query_phrase_hit * 0.14
        # NOTE: policy_hits boost removed — generic policy term counting
        # was inflating BM25 scores for semantically unrelated chunks.
        bm25_score += completeness * 0.08
        bm25_scores[key] = bm25_score

    normalized_bm25_scores = _normalize_scores(bm25_scores)
    ranked_candidates = []
    for document in candidate_documents:
        key = _candidate_key(document)
        normalized_score = normalized_bm25_scores.get(key, 0.0)
        if normalized_score <= 0.0:
            continue
        candidate_text = _candidate_text(document)
        annotated_document = _annotate_metadata(
            document,
            raw_vector_score=(getattr(document, "metadata", {}) or {}).get("raw_vector_score"),
            bm25_raw_score=round(float(bm25_scores.get(key, 0.0) or 0.0), 6),
            bm25_score=round(float(normalized_score), 6),
            normalized_bm25_score=round(float(normalized_score), 6),
            keyword_score=round(
                max(
                    float((getattr(document, "metadata", {}) or {}).get("keyword_score", 0.0) or 0.0),
                    min(0.15, float(normalized_score) * 0.15),
                ),
                6,
            ),
            exact_query_term_hits=int(_exact_query_hits(candidate_text, query_terms)),
            exact_phrase_hits=int(_exact_phrase_hits(candidate_text, phrase_terms)),
            policy_keyword_hits=int(_policy_keyword_hits(candidate_text)),
            full_query_phrase_hit=int(bool(phrase_terms and phrase_terms[0] in cached_normalize_text(candidate_text))),
            context_completeness=round(float(_context_completeness(candidate_text)), 4),
            retrieval_channels=tuple(sorted({*(getattr(document, "metadata", {}) or {}).get("retrieval_channels", ()), "bm25"})),
            hybrid_seed_score=max(
                float((getattr(document, "metadata", {}) or {}).get("hybrid_seed_score") or 0.0),
                float(normalized_score),
            ),
        )
        ranked_candidates.append((annotated_document, float(normalized_score)))

    ranked_candidates.sort(
        key=lambda item: (
            -float(item[1] or 0.0),
            _candidate_key(item[0]),
        ),
    )
    log_event(
        "BM25_RETRIEVAL_DEBUG",
        question=str(question or "")[:200],
        bm25_doc_count=scoped_doc_count,
        bm25_query_tokens=list(query_terms),
        bm25_top_scores=[
            {
                "document_id": normalize_document_id((getattr(document, "metadata", {}) or {}).get("document_id")),
                "page": (getattr(document, "metadata", {}) or {}).get("page"),
                "bm25_raw_score": round(float((getattr(document, "metadata", {}) or {}).get("bm25_raw_score") or 0.0), 4),
                "normalized_bm25_score": round(float((getattr(document, "metadata", {}) or {}).get("normalized_bm25_score") or 0.0), 4),
            }
            for document, _score in ranked_candidates[: min(5, len(ranked_candidates))]
        ],
    )
    return ranked_candidates[: int(limit or len(ranked_candidates))]


def retrieve_bm25_candidates(
    question: str,
    tenant_id: str,
    scope: str,
    document_id: str = "",
    user_id: str = "",
    *,
    limit: int | None = None,
    force_rebuild_on_empty: bool = True,
):
    cache_key = (
        f"bm25:{cached_normalize_text(question)}:"
        f"{str(tenant_id or '').strip()}:{str(scope or '').strip()}:"
        f"{str(document_id or '').strip()}:{str(user_id or '').strip()}:{int(limit or 0)}"
    )
    cache_miss = cache_miss_sentinel()
    cached_value = get_cached(cache_key, cache_miss)
    if cached_value is not cache_miss:
        return list(cached_value)
    documents = accessible_bm25_documents(tenant_id, scope, document_id, user_id)
    ranked_candidates = score_bm25_candidates(question, documents, limit=limit)
    if not ranked_candidates and force_rebuild_on_empty:
        total_doc_count = bm25_index_doc_count()
        if documents or total_doc_count <= 0:
            log_event(
                "BM25_ZERO_RESULTS_REBUILD",
                question=str(question or "")[:200],
                tenant_id=str(tenant_id or "").strip(),
                scope=str(scope or "").strip(),
                document_id=str(document_id or "").strip(),
                user_id=str(user_id or "").strip(),
                bm25_doc_count=len(documents),
                bm25_index_status=bm25_index_status(),
            )
            rebuild_bm25_index(reason="zero_results_rebuild")
            documents = accessible_bm25_documents(tenant_id, scope, document_id, user_id)
            ranked_candidates = score_bm25_candidates(question, documents, limit=limit)
    set_cached(cache_key, tuple(ranked_candidates))
    return ranked_candidates


def fuse_retrieval_candidates(question: str, vector_candidates, lexical_candidates, *, limit: int | None = None):
    cache_key = (
        f"hybrid_fusion:{cached_normalize_text(question)}:{int(limit or 0)}:"
        f"{_candidate_signature(vector_candidates)}:{_candidate_signature(lexical_candidates)}"
    )
    cache_miss = cache_miss_sentinel()
    cached_value = get_cached(cache_key, cache_miss)
    if cached_value is not cache_miss:
        return list(cached_value)
    profile = build_query_profile(question)
    query_terms = _query_terms(profile)
    phrase_terms = _phrase_terms(profile)
    merged_candidates = {}
    vector_scores = {}
    lexical_scores = {}
    rrf_scores = {}

    for vector_rank, (document, raw_score) in enumerate(list(vector_candidates or []), start=1):
        if document is None:
            continue
        key = _candidate_key(document)
        entry = merged_candidates.setdefault(
            key,
            {
                "document": document,
                "raw_vector_score": raw_score,
                "vector_rank": None,
                "lexical_rank": None,
            },
        )
        if entry["raw_vector_score"] is None or float(raw_score or 0.0) > float(entry["raw_vector_score"] or 0.0):
            entry["raw_vector_score"] = raw_score
        entry["vector_rank"] = min(entry["vector_rank"] or vector_rank, vector_rank)
        vector_scores[key] = max(float(vector_scores.get(key, 0.0) or 0.0), raw_score_relevance(raw_score))
        rrf_scores[key] = float(rrf_scores.get(key, 0.0) or 0.0) + (1.0 / (60.0 + vector_rank))

    for lexical_rank, (document, lexical_score) in enumerate(list(lexical_candidates or []), start=1):
        if document is None:
            continue
        key = _candidate_key(document)
        entry = merged_candidates.setdefault(
            key,
            {
                "document": document,
                "raw_vector_score": None,
                "vector_rank": None,
                "lexical_rank": None,
            },
        )
        entry["lexical_rank"] = min(entry["lexical_rank"] or lexical_rank, lexical_rank)
        lexical_scores[key] = max(float(lexical_scores.get(key, 0.0) or 0.0), _clamp_score(lexical_score))
        rrf_scores[key] = float(rrf_scores.get(key, 0.0) or 0.0) + (1.0 / (60.0 + lexical_rank))

    normalized_vector_scores = _normalize_scores(vector_scores)
    normalized_lexical_scores = _normalize_scores(lexical_scores)
    normalized_rrf_scores = _normalize_scores(rrf_scores)

    fused_candidates = []
    for key, entry in merged_candidates.items():
        document = entry["document"]
        candidate_text = _candidate_text(document)
        exact_hits = max(
            int((getattr(document, "metadata", {}) or {}).get("exact_query_term_hits") or 0),
            _exact_query_hits(candidate_text, query_terms),
        )
        phrase_hits = max(
            int((getattr(document, "metadata", {}) or {}).get("exact_phrase_hits") or 0),
            _exact_phrase_hits(candidate_text, phrase_terms),
        )
        policy_hits = max(
            int((getattr(document, "metadata", {}) or {}).get("policy_keyword_hits") or 0),
            _policy_keyword_hits(candidate_text),
        )
        completeness = max(
            float((getattr(document, "metadata", {}) or {}).get("context_completeness") or 0.0),
            _context_completeness(candidate_text),
        )

        vector_component = normalized_vector_scores.get(key, 0.0)
        lexical_component = normalized_lexical_scores.get(key, 0.0)
        rrf_component = normalized_rrf_scores.get(key, 0.0)
        fusion_score = _clamp_score(
            (config.HYBRID_VECTOR_WEIGHT * vector_component)
            + (config.HYBRID_BM25_WEIGHT * lexical_component)
            + (config.HYBRID_RRF_WEIGHT * rrf_component)
            + (config.HYBRID_EXACT_MATCH_WEIGHT * min(1.0, ((exact_hits * 0.18) + (phrase_hits * 0.24))))
            + (config.HYBRID_POLICY_BOOST_WEIGHT * min(1.0, policy_hits / 5.0))
            + (config.HYBRID_COMPLETENESS_WEIGHT * completeness)
        )
        retrieval_channels = set((getattr(document, "metadata", {}) or {}).get("retrieval_channels", ()))
        if entry.get("raw_vector_score") is not None:
            retrieval_channels.add("vector")
        if lexical_component > 0.0:
            retrieval_channels.add("bm25")
        seed_score = fusion_score
        if vector_component <= 0.0 and lexical_component > 0.0:
            seed_score = min(seed_score, 0.55)

        annotated_document = _annotate_metadata(
            document,
            raw_vector_score=entry.get("raw_vector_score"),
            normalized_vector_score=round(float(vector_component), 6),
            normalized_bm25_score=round(float(lexical_component), 6),
            keyword_score=round(
                max(
                    float((getattr(document, "metadata", {}) or {}).get("keyword_score", 0.0) or 0.0),
                    float(lexical_component),
                ),
                6,
            ),
            hybrid_rrf_score=round(float(rrf_component), 6),
            hybrid_fusion_score=round(float(fusion_score), 6),
            hybrid_seed_score=round(float(seed_score), 6),
            exact_query_term_hits=int(exact_hits),
            exact_phrase_hits=int(phrase_hits),
            policy_keyword_hits=int(policy_hits),
            context_completeness=round(float(completeness), 4),
            retrieval_channels=tuple(sorted(retrieval_channels)),
        )
        fused_candidates.append((annotated_document, float(seed_score)))

    fused_candidates.sort(
        key=lambda item: (
            -float(item[1] or 0.0),
            _candidate_key(item[0]),
        ),
    )

    # ── Dual-gate filter ─────────────────────────────────────────────
    # Reject candidates where BOTH keyword and vector signals are weak.
    # This prevents "pollution" from chunks that only matched through
    # weak lexical overlap or a noisy vector embedding.
    keyword_gate = float(config.MIN_KEYWORD_SCORE_THRESHOLD)
    vector_gate = float(config.MIN_VECTOR_SIMILARITY_THRESHOLD)
    gated_candidates = []
    rejected_by_gate = 0
    for document, score in fused_candidates:
        metadata = getattr(document, "metadata", {}) or {}
        kw_score = max(
            float(metadata.get("keyword_score") or 0.0),
            float(metadata.get("normalized_bm25_score") or 0.0),
        )
        vec_score = float(
            metadata.get("vector_similarity", metadata.get("normalized_vector_score", 0.0)) or 0.0
        )
        decision = "passed"
        if kw_score < keyword_gate and vec_score < vector_gate:
            rejected_by_gate += 1
            decision = "rejected"
        trace_log(
            "HYBRID_GATE",
            {
                "candidate_id": str(metadata.get("chunk_id") or chunk_id_key(document) or ""),
                "keyword_score": round(float(kw_score), 4),
                "vector_similarity": round(float(vec_score), 4),
                "decision": decision,
            },
            stage="fusion",
        )
        if decision == "rejected":
            continue
        gated_candidates.append((document, score))
    if rejected_by_gate:
        log_event(
            "HYBRID_DUAL_GATE_FILTER",
            question=str(question or "")[:200],
            rejected_count=rejected_by_gate,
            keyword_gate=keyword_gate,
            vector_gate=vector_gate,
            survivors=len(gated_candidates),
        )
    limited_candidates = gated_candidates[: int(limit or len(gated_candidates))]
    log_event(
        "HYBRID_RETRIEVAL_FUSION",
        question=str(question or "")[:200],
        vector_count=len(list(vector_candidates or [])),
        lexical_count=len(list(lexical_candidates or [])),
        fused_count=len(limited_candidates),
        gated_rejected=rejected_by_gate,
        selected=[
            {
                "document_id": normalize_document_id((getattr(document, "metadata", {}) or {}).get("document_id")),
                "page": (getattr(document, "metadata", {}) or {}).get("page"),
                "seed_score": round(float(score or 0.0), 4),
                "vector_score": round(float((getattr(document, "metadata", {}) or {}).get("normalized_vector_score") or 0.0), 4),
                "bm25_score": round(float((getattr(document, "metadata", {}) or {}).get("normalized_bm25_score") or 0.0), 4),
                "fusion_score": round(float((getattr(document, "metadata", {}) or {}).get("hybrid_fusion_score") or 0.0), 4),
                "exact_hits": int((getattr(document, "metadata", {}) or {}).get("exact_query_term_hits") or 0),
                "policy_hits": int((getattr(document, "metadata", {}) or {}).get("policy_keyword_hits") or 0),
                "channels": list((getattr(document, "metadata", {}) or {}).get("retrieval_channels") or ()),
            }
            for document, score in limited_candidates[: min(config.TOP_K_RESULTS, 5)]
        ],
    )
    set_cached(cache_key, tuple(limited_candidates))
    return limited_candidates


def build_retry_queries(question: str) -> tuple[str, ...]:
    # Temporarily disabled: expansion terms were crossing policy domains and
    # weakening otherwise-good retrieval results.
    expanded_terms = []
    return tuple(expanded_terms)

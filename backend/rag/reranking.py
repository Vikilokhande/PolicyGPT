from __future__ import annotations

import logging
import math
import re
from collections import defaultdict
from functools import lru_cache
from threading import RLock

from . import config
from .diversity import collapse_items, collapse_page_items
from .logging_utils import log_event
from .normalization import candidate_sort_key, document_text_hash, normalize_document_id
from .query_processing import build_query_profile
from .scoring import title_keyword_boost as _compute_title_boost

logger = logging.getLogger(__name__)
_RERANK_SCORE_CACHE_MAX_ITEMS = 2048
_RERANK_SCORE_CACHE: dict[tuple[str, tuple[str, object, str]], float] = {}
_RERANK_SCORE_CACHE_LOCK = RLock()

try:  # pragma: no cover - optional dependency path
    from sentence_transformers import CrossEncoder
except Exception:  # pragma: no cover - optional dependency path
    CrossEncoder = None


def _clamp_score(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _normalize_cross_encoder_scores(values) -> list[float]:
    numeric_values = [float(value) for value in values]
    if not numeric_values:
        return []
    if any(value < 0.0 or value > 1.0 for value in numeric_values):
        return [_clamp_score(1.0 / (1.0 + math.exp(-max(-15.0, min(15.0, value))))) for value in numeric_values]
    return [_clamp_score(value) for value in numeric_values]


_GENERIC_SECTION_TERMS = ("purpose", "scope", "introduction")
_GENERIC_SECTION_PHRASES = ("purpose of policy", "high level statement")
_SHORT_TERM_ALLOWLIST = {"hr", "it"}
_KEYWORD_INTENT_TERMS = {
    "responsibilities",
    "responsibility",
    "roles",
    "role",
    "policy",
}
_BOOSTED_POLICY_TERMS = ("violated", "disciplinary")
_BOOSTED_POLICY_PHRASES = ("non compliance", "non-compliance", "security policy")
_SECURITY_PRINCIPLE_TERMS = ("confidentiality", "integrity", "availability")


def _document_metadata(document) -> dict:
    return getattr(document, "metadata", {}) or {}


def _document_text(document) -> str:
    return " ".join(str(getattr(document, "page_content", "") or "").split()).strip()


def _document_search_text(document) -> str:
    return _normalized_text(
        " ".join(
            filter(
                None,
                (
                    str(_document_metadata(document).get("section_title") or "").strip(),
                    str(_document_metadata(document).get("section") or "").strip(),
                    str(_document_metadata(document).get("heading") or "").strip(),
                    _document_text(document),
                ),
            )
        )
    )


def _normalized_text(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(value or "").lower()).strip()


def _query_keywords(profile) -> tuple[str, ...]:
    prioritized_groups = (
        profile.get("specific_focus_terms") or (),
        profile.get("original_focus_terms") or (),
        profile.get("grounding_query_terms") or (),
        profile.get("query_terms") or (),
    )
    keywords = []
    seen_keywords = set()

    for group in prioritized_groups:
        for term in group:
            normalized_term = _normalized_text(term)
            if not normalized_term:
                continue
            if normalized_term in config.QUERY_STOPWORDS or normalized_term in config.GENERIC_RELEVANCE_TERMS:
                continue
            if len(normalized_term) <= 2 and normalized_term not in _SHORT_TERM_ALLOWLIST:
                continue
            if normalized_term in seen_keywords:
                continue
            seen_keywords.add(normalized_term)
            keywords.append(normalized_term)

    return tuple(keywords[:8])


def _keyword_intent_multiplier(profile=None) -> float:
    profile = profile or {}
    normalized_question = _normalized_text(profile.get("normalized_question") or "")
    query_terms = {
        _normalized_text(term)
        for term in (
            profile.get("specific_focus_terms")
            or profile.get("original_focus_terms")
            or profile.get("query_terms")
            or ()
        )
    }
    if any(term in query_terms for term in _KEYWORD_INTENT_TERMS):
        return 1.10
    if any(term in normalized_question for term in _KEYWORD_INTENT_TERMS):
        return 1.05
    if profile.get("is_policy_query"):
        return 1.02
    return 1.0


def _keyword_match(term: str, normalized_text: str, text_tokens: tuple[str, ...]) -> bool:
    if not term or not normalized_text:
        return False

    if " " in term:
        return term in normalized_text

    if re.search(rf"\b{re.escape(term)}\b", normalized_text) is not None:
        return True

    if len(term) >= 6:
        prefix = term[:5]
        return any(token.startswith(prefix) for token in text_tokens if len(token) >= 5)

    return False


def _matched_keywords(document, keywords) -> tuple[str, ...]:
    normalized_text = _document_search_text(document)
    if not normalized_text:
        return ()

    text_tokens = tuple(re.findall(r"[a-z0-9]+", normalized_text))
    return tuple(term for term in keywords if _keyword_match(term, normalized_text, text_tokens))


def query_requests_security_principles(profile=None) -> bool:
    del profile
    return False


def entry_security_principle_matches(entry) -> tuple[str, ...]:
    del entry
    return ()


def entry_keyword_boost(entry, profile=None, *, keywords=None) -> float:
    del entry, profile, keywords
    return 0.0


def entry_domain_keyword_boost(entry, profile=None) -> float:
    del entry, profile
    return 0.0


def entry_section_penalty(entry, profile=None) -> float:
    del entry, profile
    return 0.0


def _entry_base_score(entry) -> float:
    return _clamp_score(
        float(
            entry.get(
                "final_score",
                entry.get(
                    "selection_score",
                    entry.get(
                        "cross_encoder_score",
                        entry.get(
                            "rerank_score",
                            entry.get("hybrid_score", entry.get("combined_relevance", entry.get("similarity", 0.0))),
                        ),
                    ),
                ),
            )
            or 0.0
        )
    )


def _fallback_rank_score(entry) -> float:
    vector_similarity = _clamp_score(
        max(
            float(entry.get("vector_similarity", 0.0) or 0.0),
            float(entry.get("question_semantic_similarity", 0.0) or 0.0),
        )
    )
    bm25_score = _clamp_score(float(entry.get("normalized_bm25_score", entry.get("bm25_score", 0.0)) or 0.0))
    keyword_score = _clamp_score(float(entry.get("keyword_score", 0.0) or 0.0))
    exact_signal = _clamp_score(
        min(
            1.0,
            (0.35 * int(entry.get("full_query_phrase_hit", 0) or 0))
            + (0.25 * min(2, int(entry.get("exact_phrase_hits", 0) or 0)))
            + (0.20 * int(entry.get("phrase_match", 0) or 0))
            + (0.10 * min(3, int(entry.get("bigram_match", 0) or 0))),
        )
    )
    return _clamp_score(
        (0.82 * vector_similarity)
        + (0.06 * bm25_score)
        + (0.04 * keyword_score)
        + (0.08 * exact_signal)
    )


def _entry_dedupe_key(entry) -> tuple[str, object, str]:
    metadata = _document_metadata(entry["document"])
    document_id = normalize_document_id(metadata.get("document_id"))
    page = metadata.get("page")
    content_hash = document_text_hash(entry["document"])[:24]
    return (document_id, page, content_hash)


def _dedupe_entries(entries):
    page_collapsed_entries, page_dedupe_info = collapse_page_items(
        entries,
        document_getter=lambda entry: entry["document"],
        score_getter=_entry_base_score,
    )
    deduped_entries, dedupe_info = collapse_items(
        page_collapsed_entries,
        document_getter=lambda entry: entry["document"],
        score_getter=_entry_base_score,
    )
    dedupe_info["removed_page_duplicates"] = int(page_dedupe_info.get("removed_page_duplicates", 0) or 0) + int(
        dedupe_info.get("removed_page_duplicates", 0) or 0
    )
    dedupe_info["deduplicated"] = bool(page_dedupe_info.get("deduplicated") or dedupe_info.get("deduplicated"))
    return list(deduped_entries), dedupe_info


def _entry_log_payload(entries, *, limit: int = 5) -> list[dict[str, object]]:
    payload = []
    seen_document_ids = set()
    for entry in list(entries or []):
        metadata = _document_metadata(entry["document"])
        document_id = normalize_document_id(metadata.get("document_id"))
        if document_id and document_id in seen_document_ids:
            continue
        if document_id:
            seen_document_ids.add(document_id)
        payload.append(
            {
                "document_id": document_id,
                "page": metadata.get("page"),
                "chunk_id": str(metadata.get("chunk_id") or metadata.get("section_id") or metadata.get("id") or "").strip(),
                "score": round(float(entry.get("final_score", entry.get("selection_score", entry.get("rerank_score", 0.0))) or 0.0), 4),
                "cross_encoder_score": round(float(entry.get("cross_encoder_score", 0.0) or 0.0), 4),
                "deduplicated": bool(entry.get("deduplicated", False)),
                "diversity_score": (
                    round(float(entry.get("diversity_score") or 0.0), 4)
                    if entry.get("diversity_score") is not None
                    else None
                ),
            }
        )
        if len(payload) >= limit:
            break
    return payload


def _entry_ranking_key(entry):
    return (
        -float(
            entry.get(
                "final_score",
                entry.get(
                    "selection_score",
                    entry.get("cross_encoder_score", entry.get("rerank_score", entry.get("hybrid_score", entry.get("combined_relevance", entry.get("similarity", 0.0))))),
                ),
            )
            or 0.0
        ),
        -float(entry.get("cross_encoder_score", 0.0) or 0.0),
        candidate_sort_key(entry["document"]),
    )


def _metadata_boost_score(entry) -> float:
    del entry
    return 0.0


def _get_cached_cross_scores(question: str, entries):
    normalized_question = _normalized_text(question)[:400]
    cached_scores = {}
    cache_misses = []
    with _RERANK_SCORE_CACHE_LOCK:
        for entry in entries:
            cache_key = (normalized_question, _entry_dedupe_key(entry))
            cached_score = _RERANK_SCORE_CACHE.get(cache_key)
            if cached_score is None:
                cache_misses.append((cache_key, entry))
                continue
            cached_scores[cache_key[1]] = cached_score
    return cached_scores, cache_misses


def _store_cached_cross_scores(scored_entries):
    if not scored_entries:
        return
    with _RERANK_SCORE_CACHE_LOCK:
        for cache_key, score in scored_entries:
            _RERANK_SCORE_CACHE[cache_key] = float(score)
        while len(_RERANK_SCORE_CACHE) > _RERANK_SCORE_CACHE_MAX_ITEMS:
            oldest_key = next(iter(_RERANK_SCORE_CACHE))
            _RERANK_SCORE_CACHE.pop(oldest_key, None)


def post_retrieval_rank_entries(question: str, entries, *, model=None, profile=None):
    candidate_entries = list(entries or [])
    if not candidate_entries:
        return []

    profile = profile or build_query_profile(question)
    before_dedup_count = len(candidate_entries)
    candidate_entries, dedupe_info = _dedupe_entries(candidate_entries)
    after_dedup_count = len(candidate_entries)
    candidate_entries.sort(key=_entry_ranking_key)

    max_candidates = min(len(candidate_entries), config.MAX_RERANK_CANDIDATES, config.TOP_K_CANDIDATES)
    rerank_candidates = list(candidate_entries[:max_candidates])
    cross_scores = {}
    rerank_applied = bool(model is not None and rerank_candidates)

    if model is not None and rerank_candidates:
        try:  # pragma: no cover - depends on local model state
            cross_scores, cache_misses = _get_cached_cross_scores(question, rerank_candidates)
            if cache_misses:
                pairs = [
                    (
                        question,
                        _document_text(entry["document"]),
                    )
                    for _cache_key, entry in cache_misses
                ]
                raw_scores = model.predict(
                    pairs,
                    show_progress_bar=False,
                    batch_size=min(8, len(pairs)),
                )
                normalized_scores = _normalize_cross_encoder_scores(raw_scores)
                _store_cached_cross_scores(
                    [
                        (cache_key, normalized_scores[index])
                        for index, (cache_key, _entry) in enumerate(cache_misses)
                    ]
                )
                cross_scores.update(
                    {
                        _entry_dedupe_key(entry): normalized_scores[index]
                        for index, (_cache_key, entry) in enumerate(cache_misses)
                    }
                )
            rerank_applied = bool(cross_scores)
            log_event(
                "RERANKER_CACHE",
                question=str(question or "")[:200],
                candidate_count=len(rerank_candidates),
                cache_hits=len(cross_scores) - len(cache_misses),
                cache_misses=len(cache_misses),
            )
        except Exception as exc:
            rerank_applied = False
            logger.warning(
                "Cross-encoder reranking failed for this request, using original ranking instead: %s",
                exc,
            )

    reranked_entries = []
    score_changes = []
    for entry in candidate_entries:
        updated_entry = dict(entry)
        base_score = _entry_base_score(updated_entry)
        cross_score = cross_scores.get(_entry_dedupe_key(updated_entry))
        cross_encoder_score = _clamp_score(cross_score) if cross_score is not None else 0.0
        final_score = cross_encoder_score if cross_score is not None else base_score
        updated_entry["base_rank_score"] = base_score
        updated_entry["original_base_score"] = base_score
        updated_entry["keyword_boost"] = 0.0
        updated_entry["domain_keyword_boost"] = 0.0
        updated_entry["section_penalty"] = 0.0
        updated_entry["context_completeness"] = _clamp_score(float(updated_entry.get("context_completeness", 0.0) or 0.0))
        updated_entry["completeness_bonus"] = 0.0
        updated_entry["exact_phrase_bonus"] = 0.0
        updated_entry["exact_match_signal"] = 0.0
        updated_entry["cross_encoder_score"] = cross_encoder_score
        updated_entry["metadata_boost"] = 0.0
        updated_entry["keyword_signal"] = 0.0
        updated_entry["density_penalty"] = 0.0
        updated_entry["final_score"] = final_score
        updated_entry["rerank_score"] = final_score
        updated_entry["selection_score"] = final_score
        updated_entry["combined_relevance"] = final_score
        updated_entry["similarity"] = final_score
        updated_entry["score"] = final_score
        updated_entry["rerank_applied"] = bool(cross_score is not None)
        updated_entry["deduplicated"] = bool(updated_entry.get("deduplicated", False) or dedupe_info.get("deduplicated"))
        updated_entry["diversity_score"] = None
        updated_entry["_dedupe_done"] = True
        metadata = _document_metadata(updated_entry["document"])
        if isinstance(metadata, dict):
            metadata["final_score"] = final_score
            metadata["score"] = final_score
            metadata["rerank_score"] = final_score
            metadata["cross_encoder_score"] = cross_encoder_score
            metadata["deduplicated"] = updated_entry["deduplicated"]
        reranked_entries.append(updated_entry)
        score_changes.append(
            {
                "document_id": normalize_document_id(metadata.get("document_id")),
                "page": metadata.get("page"),
                "before": round(float(base_score or 0.0), 4),
                "after": round(float(final_score or 0.0), 4),
                "cross_encoder_score": round(float(cross_encoder_score or 0.0), 4),
            }
        )

    reranked_entries.sort(key=_entry_ranking_key)
    stable_top_k = False
    stable_margin = 0.0
    result_window = max(1, int(config.TOP_K_RESULTS))
    if len(reranked_entries) > result_window:
        stable_margin = float(reranked_entries[result_window - 1].get("final_score", 0.0) or 0.0) - float(
            reranked_entries[result_window].get("final_score", 0.0) or 0.0
        )
        stable_top_k = stable_margin >= float(config.RERANK_STABLE_MARGIN)
    log_event(
        "POST_RETRIEVAL_RERANKING",
        question=str(question or "")[:200],
        before_dedup_count=before_dedup_count,
        after_dedup_count=after_dedup_count,
        deduplicated=bool(dedupe_info.get("deduplicated")),
        removed_page_duplicates=int(dedupe_info.get("removed_page_duplicates", 0) or 0),
        removed_near_duplicates=int(dedupe_info.get("removed_near_duplicates", 0) or 0),
        rerank_applied=rerank_applied,
        rerank_candidate_count=max_candidates,
        stable_top_k=stable_top_k,
        stable_margin=round(float(stable_margin), 4),
        keyword_terms=[],
        score_changes=score_changes[: min(5, len(score_changes))],
        reranked_docs=_entry_log_payload(reranked_entries, limit=min(config.TOP_K_RESULTS, 5)),
    )
    return reranked_entries


class CandidateReranker:
    def __init__(self) -> None:
        self._model = None
        self._load_attempted = False
        self._load_failed = False
        self._lock = RLock()

    def _load_model(self):
        if self._load_attempted:
            return self._model

        with self._lock:
            if self._load_attempted:
                return self._model

            self._load_attempted = True
            if not config.RERANKER_ENABLED:
                self._load_failed = True
                logger.info("Cross-encoder reranker is disabled.")
                return None
            if CrossEncoder is None:
                self._load_failed = True
                logger.info("Cross-encoder unavailable.")
                return None

            try:
                if config.RERANKER_MODEL_PATH:
                    self._model = CrossEncoder(
                        config.RERANKER_MODEL_PATH,
                        local_files_only=True,
                    )
                    logger.info(
                        "Cross-encoder model loaded successfully: %s",
                        config.RERANKER_MODEL_PATH,
                    )
                    return self._model
                self._model = CrossEncoder(
                    config.RERANKER_MODEL_NAME,
                    local_files_only=True,
                )
                logger.info(
                    "Cross-encoder model loaded successfully: %s",
                    config.RERANKER_MODEL_NAME,
                )
                return self._model
            except Exception as exc:
                self._load_failed = True
                logger.info("Cross-encoder unavailable: %s", exc)
                return None

    def rerank_entries(self, question: str, entries, *, profile=None):
        model = self._load_model()
        reranked_entries = post_retrieval_rank_entries(question, entries, model=model, profile=profile)
        log_event(
            "RERANKING_STAGE",
            question=str(question or "")[:200],
            candidate_count=len(list(entries or [])),
            reranked_count=len(reranked_entries),
            cross_encoder_used=bool(model is not None and reranked_entries),
            profile_terms=list((profile or {}).get("specific_focus_terms") or ()),
        )
        return reranked_entries


@lru_cache(maxsize=1)
def get_candidate_reranker() -> CandidateReranker:
    return CandidateReranker()

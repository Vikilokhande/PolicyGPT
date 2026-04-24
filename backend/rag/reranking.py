from __future__ import annotations

import logging
import math
import re
from collections import defaultdict
from functools import lru_cache
from threading import RLock

from . import config
from .diversity import collapse_items
from .logging_utils import log_event
from .normalization import candidate_sort_key, document_text_hash, normalize_document_id
from .query_processing import build_query_profile

logger = logging.getLogger(__name__)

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
_SHORT_TERM_ALLOWLIST = {"hr", "it"}
_KEYWORD_INTENT_TERMS = {
    "responsibilities",
    "responsibility",
    "roles",
    "role",
    "policy",
}


def _document_metadata(document) -> dict:
    return getattr(document, "metadata", {}) or {}


def _document_text(document) -> str:
    return " ".join(str(getattr(document, "page_content", "") or "").split()).strip()


def _normalized_text(value: str) -> str:
    return " ".join(str(value or "").lower().split()).strip()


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
        return 1.35
    if any(term in normalized_question for term in _KEYWORD_INTENT_TERMS):
        return 1.25
    if profile.get("is_policy_query"):
        return 1.1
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
    normalized_text = _normalized_text(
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
    if not normalized_text:
        return ()

    text_tokens = tuple(re.findall(r"[a-z0-9]+", normalized_text))
    return tuple(term for term in keywords if _keyword_match(term, normalized_text, text_tokens))


def entry_keyword_boost(entry, profile=None, *, keywords=None) -> float:
    if not profile:
        return 0.0

    document = entry["document"]
    matched_terms = _matched_keywords(document, keywords or _query_keywords(profile))
    hit_count = len(matched_terms)
    if hit_count <= 0:
        return 0.0
    if hit_count == 1:
        base_boost = 0.03
    elif hit_count == 2:
        base_boost = 0.05
    elif hit_count == 3:
        base_boost = 0.07
    else:
        base_boost = 0.08
    return min(0.12, base_boost * _keyword_intent_multiplier(profile))


def entry_section_penalty(entry, profile=None) -> float:
    profile = profile or {}
    normalized_question = _normalized_text(profile.get("normalized_question") or "")
    ignored_terms = set()
    if profile.get("asks_objective") or profile.get("asks_reason"):
        ignored_terms.add("purpose")
        ignored_terms.add("introduction")
    if profile.get("asks_applicability"):
        ignored_terms.add("scope")
    if "introduction" in normalized_question or "overview" in normalized_question:
        ignored_terms.add("introduction")

    metadata = _document_metadata(entry["document"])
    heading_text = _normalized_text(
        " ".join(
            filter(
                None,
                (
                    str(metadata.get("section_title") or "").strip(),
                    str(metadata.get("section") or "").strip(),
                    str(metadata.get("heading") or "").strip(),
                ),
            )
        )
    )
    content_lead = _normalized_text(_document_text(entry["document"])[:180])

    heading_hits = {
        term
        for term in _GENERIC_SECTION_TERMS
        if term not in ignored_terms and re.search(rf"\b{re.escape(term)}\b", heading_text)
    }
    if heading_hits:
        return min(0.06, 0.04 + (0.01 * max(0, len(heading_hits) - 1)))

    lead_hits = {
        term
        for term in _GENERIC_SECTION_TERMS
        if term not in ignored_terms and re.search(rf"\b{re.escape(term)}\b", content_lead)
    }
    if lead_hits:
        return min(0.05, 0.03 + (0.01 * max(0, len(lead_hits) - 1)))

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
    vector_similarity = _clamp_score(float(entry.get("vector_similarity", 0.0) or 0.0))
    keyword_score = _clamp_score(float(entry.get("keyword_score", 0.0) or 0.0))
    title_boost = _clamp_score(float(entry.get("title_boost", 0.0) or 0.0))
    raw_score = entry.get("raw_score")
    if raw_score is None:
        return _clamp_score((0.8 * keyword_score) + (0.2 * title_boost))
    return _clamp_score(
        (0.6 * vector_similarity)
        + (0.25 * keyword_score)
        + (0.15 * title_boost)
    )


def _entry_dedupe_key(entry) -> tuple[str, object, str]:
    metadata = _document_metadata(entry["document"])
    document_id = normalize_document_id(metadata.get("document_id"))
    page = metadata.get("page")
    content_hash = document_text_hash(entry["document"])[:24]
    return (document_id, page, content_hash)


def _dedupe_entries(entries):
    deduped_entries, dedupe_info = collapse_items(
        entries,
        document_getter=lambda entry: entry["document"],
        score_getter=_entry_base_score,
    )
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
                "diversity_score": round(float(entry.get("diversity_score", 0.0) or 0.0), 4),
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
        -float(entry.get("keyword_boost", 0.0) or 0.0),
        float(entry.get("section_penalty", 0.0) or 0.0),
        -float(entry.get("hybrid_score", entry.get("combined_relevance", entry.get("similarity", 0.0))) or 0.0),
        -float(entry.get("section_intent_boost", 0.0) or 0.0),
        -int(entry.get("exact_term_matches", 0) or 0),
        -float(entry.get("phrase_boost", 0.0) or 0.0),
        candidate_sort_key(entry["document"]),
    )


def post_retrieval_rank_entries(question: str, entries, *, model=None, profile=None):
    candidate_entries = list(entries or [])
    if not candidate_entries:
        return []

    profile = profile or build_query_profile(question)
    keywords = _query_keywords(profile)
    before_dedup_count = len(candidate_entries)
    candidate_entries, dedupe_info = _dedupe_entries(candidate_entries)
    after_dedup_count = len(candidate_entries)
    candidate_entries.sort(key=_entry_ranking_key)

    max_candidates = min(len(candidate_entries), config.MAX_RERANK_CANDIDATES, config.TOP_K_CANDIDATES, 10)
    rerank_candidates = list(candidate_entries[:max_candidates])
    cross_scores = {}
    rerank_applied = False

    if model is not None and rerank_candidates:
        try:  # pragma: no cover - depends on local model state
            pairs = [
                (
                    question,
                    _document_text(entry["document"]),
                )
                for entry in rerank_candidates
            ]
            raw_scores = model.predict(
                pairs,
                show_progress_bar=False,
                batch_size=min(8, len(pairs)),
            )
            normalized_scores = _normalize_cross_encoder_scores(raw_scores)
            cross_scores = {
                _entry_dedupe_key(entry): normalized_scores[index]
                for index, entry in enumerate(rerank_candidates)
            }
            rerank_applied = bool(cross_scores)
        except Exception as exc:
            logger.warning(
                "Cross-encoder reranking failed for this request, using original ranking instead: %s",
                exc,
            )

    reranked_entries = []
    for entry in candidate_entries:
        updated_entry = dict(entry)
        original_base_score = _entry_base_score(updated_entry)
        fallback_base_score = _fallback_rank_score(updated_entry)
        if updated_entry.get("vector_similarity") is None and updated_entry.get("keyword_score") is None:
            fallback_base_score = max(fallback_base_score, original_base_score)
        cross_score = cross_scores.get(_entry_dedupe_key(updated_entry))
        keyword_boost = entry_keyword_boost(updated_entry, profile=profile, keywords=keywords)
        section_penalty = entry_section_penalty(updated_entry, profile=profile)
        context_completeness = _clamp_score(float(updated_entry.get("context_completeness", 0.0) or 0.0))
        completeness_bonus = min(0.08, context_completeness * 0.08)
        cross_encoder_score = _clamp_score(cross_score) if cross_score is not None else fallback_base_score
        rerank_score = cross_encoder_score if cross_score is not None else fallback_base_score
        if cross_score is not None:
            final_score = _clamp_score(
                (0.7 * cross_encoder_score)
                + (0.3 * fallback_base_score)
                + keyword_boost
                + completeness_bonus
                - section_penalty
            )
        else:
            final_score = _clamp_score(fallback_base_score + keyword_boost + completeness_bonus - section_penalty)

        updated_entry["base_rank_score"] = fallback_base_score
        updated_entry["original_base_score"] = original_base_score
        updated_entry["keyword_boost"] = keyword_boost
        updated_entry["section_penalty"] = section_penalty
        updated_entry["context_completeness"] = context_completeness
        updated_entry["completeness_bonus"] = completeness_bonus
        updated_entry["cross_encoder_score"] = cross_encoder_score
        updated_entry["final_score"] = final_score
        updated_entry["rerank_score"] = rerank_score
        updated_entry["selection_score"] = final_score
        updated_entry["combined_relevance"] = final_score
        updated_entry["similarity"] = final_score
        updated_entry["score"] = final_score
        updated_entry["rerank_applied"] = rerank_applied
        updated_entry["deduplicated"] = bool(updated_entry.get("deduplicated", False) or dedupe_info.get("deduplicated"))
        updated_entry["diversity_score"] = float(updated_entry.get("diversity_score", 0.0) or 0.0)

        metadata = _document_metadata(updated_entry["document"])
        if isinstance(metadata, dict):
            metadata["score"] = final_score
            metadata["final_score"] = final_score
            metadata["rerank_score"] = rerank_score
            metadata["cross_encoder_score"] = cross_encoder_score
            metadata["deduplicated"] = updated_entry["deduplicated"]
        reranked_entries.append(updated_entry)

    reranked_entries.sort(key=_entry_ranking_key)
    per_document_counts = defaultdict(int)
    score_changes = []
    for updated_entry in reranked_entries:
        metadata = _document_metadata(updated_entry["document"])
        document_id = normalize_document_id(metadata.get("document_id"))
        repeat_index = per_document_counts[document_id]
        repetition_penalty = min(0.18, repeat_index * config.DOCUMENT_REPEAT_PENALTY)
        updated_entry["document_repeat_penalty"] = repetition_penalty
        updated_entry["final_score"] = _clamp_score(float(updated_entry.get("final_score", 0.0) or 0.0) - repetition_penalty)
        updated_entry["selection_score"] = updated_entry["final_score"]
        updated_entry["combined_relevance"] = updated_entry["final_score"]
        updated_entry["score"] = updated_entry["final_score"]
        if isinstance(metadata, dict):
            metadata["document_repeat_penalty"] = repetition_penalty
            metadata["final_score"] = updated_entry["final_score"]
            metadata["score"] = updated_entry["final_score"]
        score_changes.append(
            {
                "document_id": document_id,
                "page": metadata.get("page"),
                "before": round(float(updated_entry.get("original_base_score", 0.0) or 0.0), 4),
                "after": round(float(updated_entry.get("final_score", 0.0) or 0.0), 4),
                "cross_encoder_score": round(float(updated_entry.get("cross_encoder_score", 0.0) or 0.0), 4),
                "keyword_boost": round(float(updated_entry.get("keyword_boost", 0.0) or 0.0), 4),
                "completeness_bonus": round(float(updated_entry.get("completeness_bonus", 0.0) or 0.0), 4),
                "repeat_penalty": round(float(repetition_penalty or 0.0), 4),
            }
        )
        per_document_counts[document_id] += 1

    reranked_entries.sort(key=_entry_ranking_key)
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
        keyword_terms=list(keywords),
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
            if not config.RERANKER_ENABLED or CrossEncoder is None:
                self._load_failed = True
                return None

            try:
                self._model = CrossEncoder(
                    config.RERANKER_MODEL_NAME,
                    local_files_only=True,
                )
                return self._model
            except Exception as exc:
                if config.RERANKER_ALLOW_DOWNLOAD:
                    try:  # pragma: no cover - network/model availability path
                        self._model = CrossEncoder(config.RERANKER_MODEL_NAME)
                        return self._model
                    except Exception as retry_exc:
                        exc = retry_exc

                self._load_failed = True
                logger.warning(
                    "RAG reranker falling back to heuristic ranking because the cross-encoder "
                    "could not be loaded: %s",
                    exc,
                )
                return None

    def rerank_entries(self, question: str, entries, *, profile=None):
        model = self._load_model()
        reranked_entries = post_retrieval_rank_entries(question, entries, model=model, profile=profile)
        log_event(
            "RERANKING_STAGE",
            question=str(question or "")[:200],
            candidate_count=len(list(entries or [])),
            reranked_count=len(reranked_entries),
            cross_encoder_used=any(entry.get("cross_encoder_score") is not None for entry in reranked_entries),
            profile_terms=list((profile or {}).get("specific_focus_terms") or ()),
        )
        return reranked_entries


@lru_cache(maxsize=1)
def get_candidate_reranker() -> CandidateReranker:
    return CandidateReranker()

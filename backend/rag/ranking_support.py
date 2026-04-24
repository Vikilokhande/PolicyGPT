import re

from . import config
from .normalization import chunk_id_key, normalize_document_id, source_name
from .query_processing import build_query_profile
from .ranking_entries import scored_candidate_entries


def _normalize_preview(text: str, limit: int = 180) -> str:
    normalized = re.sub(r"\s+", " ", text or "").strip()
    if len(normalized) <= limit:
        return normalized
    return f"{normalized[:limit].rstrip()}..."


def candidate_debug_payload(candidates, *, include_scores: bool = True, limit: int = config.RAW_VECTOR_LOG_LIMIT):
    payload = []

    for item in list(candidates)[:limit]:
        if include_scores:
            document, score = item
        else:
            document, score = item, None

        payload.append(
            {
                "score": round(float(score), 6) if score is not None else None,
                "document_id": normalize_document_id(document.metadata.get("document_id")),
                "document_name": document.metadata.get("source_name") or source_name(document.metadata.get("source")),
                "source": document.metadata.get("source"),
                "scope": document.metadata.get("document_scope"),
                "access": document.metadata.get("access"),
                "access_type": type(document.metadata.get("access")).__name__,
                "page": document.metadata.get("page"),
                "user_id": normalize_document_id(document.metadata.get("user_id")),
                "user_id_type": type(document.metadata.get("user_id")).__name__,
                "uploaded_by": normalize_document_id(document.metadata.get("uploaded_by")),
                "uploaded_by_type": type(document.metadata.get("uploaded_by")).__name__,
                "document_id_type": type(document.metadata.get("document_id")).__name__,
                "text_preview": _normalize_preview(document.page_content),
            }
        )

    return payload


def merge_retrieved_documents(question: str, vector_matches, lexical_matches):
    from .scoring import keyword_score

    ranked_candidates = {}

    for document, score in vector_matches:
        key = chunk_id_key(document) or f"missing:{id(document)}"
        entry = ranked_candidates.setdefault(key, {"document": document, "vector_score": None, "keyword_score": 0})
        entry["vector_score"] = float(score) if entry["vector_score"] is None else min(entry["vector_score"], float(score))
        entry["keyword_score"] = max(entry["keyword_score"], keyword_score(question, document))

    for document in lexical_matches:
        key = chunk_id_key(document) or f"missing:{id(document)}"
        entry = ranked_candidates.setdefault(key, {"document": document, "vector_score": None, "keyword_score": 0})
        entry["keyword_score"] = max(entry["keyword_score"], keyword_score(question, document))

    ranked = sorted(
        ranked_candidates.values(),
        key=lambda item: (-item["keyword_score"], item["vector_score"] if item["vector_score"] is not None else 1_000_000.0),
    )
    return [item["document"] for item in ranked[:config.TOP_K_RESULTS]]


def scored_snapshot_candidates(documents, *, base_score: float):
    from .ranking_entries import dedupe_vector_candidates

    return dedupe_vector_candidates(
        [(document, base_score + index) for index, document in enumerate(documents[:config.TOP_K_RESULTS])]
    )


def merge_snapshot_documents(*document_groups):
    merged_documents = {}

    for document_group in document_groups:
        for document in document_group or []:
            key = chunk_id_key(document) or f"missing:{id(document)}"
            if key not in merged_documents:
                merged_documents[key] = document
            if len(merged_documents) >= config.TOP_K_RESULTS:
                return list(merged_documents.values())

    return list(merged_documents.values())


def best_entry_similarity(entries) -> float:
    if not entries:
        return 0.0
    return max(float(entry["similarity"]) for entry in entries)


def matches_required_policy_context(question: str, candidates) -> bool:
    profile = build_query_profile(question)
    if not profile["required_policy_domains"]:
        return True
    entries = scored_candidate_entries(question, candidates, apply_rerank=False)
    return any(entry.get("matched_policy_domains") for entry in entries)


def has_sufficient_topic_match(question: str, candidates, *, minimum_similarity: float = config.MIN_CANDIDATE_SIMILARITY) -> bool:
    if not candidates:
        return False

    profile = build_query_profile(question)
    entries = scored_candidate_entries(question, candidates, apply_rerank=False)
    if not entries:
        return False
    if best_entry_similarity(entries) >= minimum_similarity:
        return True

    return any(
        float(entry.get("vector_similarity") or 0.0) > 0.0
        or float(entry.get("keyword_score") or 0.0) > 0.0
        for entry in entries
    )


def ensure_required_policy_context(question: str, candidates, *fallback_groups):
    return list(candidates)

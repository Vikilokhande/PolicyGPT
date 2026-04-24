from __future__ import annotations

from . import config
from .normalization import (
    candidate_sort_key,
    document_page_key,
    document_section_key,
    document_text,
    document_text_hash,
    normalize_document_id,
)

try:  # pragma: no cover - optional vector dependency path
    from .vector_adapter import text_similarity as _embedding_text_similarity
except Exception:  # pragma: no cover - optional vector dependency path
    _embedding_text_similarity = None


def _safe_float(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _has_page_identity(page_key: tuple[str, object]) -> bool:
    return bool(page_key[0]) and page_key[1] is not None


def _document_id(document) -> str:
    metadata = getattr(document, "metadata", {}) or {}
    return normalize_document_id(metadata.get("document_id"))


def _token_similarity(left_text: str, right_text: str) -> float:
    left_tokens = set(str(left_text or "").lower().split())
    right_tokens = set(str(right_text or "").lower().split())
    if not left_tokens or not right_tokens:
        return 0.0
    intersection = len(left_tokens & right_tokens)
    union = len(left_tokens | right_tokens)
    if union <= 0:
        return 0.0
    return max(0.0, min(1.0, intersection / union))


def text_similarity(left_text: str, right_text: str) -> float:
    if _embedding_text_similarity is not None:
        return _embedding_text_similarity(left_text, right_text)
    return _token_similarity(left_text, right_text)


def collapse_items(
    items,
    *,
    document_getter,
    score_getter,
    similarity_threshold: float = config.NEAR_DUPLICATE_SIMILARITY_THRESHOLD,
):
    ranked_items = sorted(
        list(items or []),
        key=lambda item: (
            -_safe_float(score_getter(item)),
            candidate_sort_key(document_getter(item)),
        ),
    )
    kept_items = []
    kept_documents = []
    seen_page_documents = {}
    seen_text_hashes = set()
    removed_count = 0
    removed_page_duplicates = 0
    removed_near_duplicates = 0

    for item in ranked_items:
        document = document_getter(item)
        if document is None:
            continue
        text = document_text(document)
        if not text:
            removed_count += 1
            removed_near_duplicates += 1
            continue

        page_key = document_page_key(document)
        text_hash = document_text_hash(document)
        if text_hash and text_hash in seen_text_hashes:
            removed_count += 1
            removed_near_duplicates += 1
            continue

        if _has_page_identity(page_key):
            duplicate_page_document = False
            for kept_document in seen_page_documents.get(page_key, ()):
                kept_text = document_text(kept_document)
                if not kept_text:
                    continue
                if text_hash and text_hash == document_text_hash(kept_document):
                    duplicate_page_document = True
                    break
                if text_similarity(text, kept_text) >= similarity_threshold:
                    duplicate_page_document = True
                    break
            if duplicate_page_document:
                removed_count += 1
                removed_page_duplicates += 1
                continue

        duplicate_found = False
        for kept_document in kept_documents:
            if text_similarity(text, document_text(kept_document)) >= similarity_threshold:
                duplicate_found = True
                break
        if duplicate_found:
            removed_count += 1
            removed_near_duplicates += 1
            continue

        kept_items.append(item)
        kept_documents.append(document)
        if _has_page_identity(page_key):
            seen_page_documents.setdefault(page_key, []).append(document)
        if text_hash:
            seen_text_hashes.add(text_hash)

    dedupe_info = {
        "input_count": len(ranked_items),
        "output_count": len(kept_items),
        "removed_count": removed_count,
        "removed_page_duplicates": removed_page_duplicates,
        "removed_near_duplicates": removed_near_duplicates,
        "deduplicated": bool(removed_count > 0),
    }
    return kept_items, dedupe_info


def select_diverse_items(
    items,
    *,
    document_getter,
    relevance_getter,
    max_results: int,
    min_results: int = 1,
):
    ranked_items = sorted(
        list(items or []),
        key=lambda item: (
            -_safe_float(relevance_getter(item)),
            candidate_sort_key(document_getter(item)),
        ),
    )
    if not ranked_items:
        return []

    selected_items = []
    while ranked_items and len(selected_items) < max_results:
        best_index = None
        best_mmr_score = float("-inf")
        best_diversity_score = 0.0

        for index, item in enumerate(ranked_items):
            document = document_getter(item)
            relevance = max(0.0, min(1.0, _safe_float(relevance_getter(item))))
            if document is None:
                continue

            if not selected_items:
                diversity_score = 1.0
                mmr_score = relevance
            else:
                page_key = document_page_key(document)
                section_key = document_section_key(document)
                document_id = _document_id(document)
                normalized_text = document_text(document)

                max_similarity = 0.0
                same_document_penalty = 0.0
                same_page_penalty = 0.0
                same_section_penalty = 0.0
                seen_document = False
                seen_page = False
                seen_section = False

                for selected_item in selected_items:
                    selected_document = document_getter(selected_item)
                    if selected_document is None:
                        continue
                    max_similarity = max(
                        max_similarity,
                        text_similarity(normalized_text, document_text(selected_document)),
                    )
                    if _document_id(selected_document) == document_id and document_id:
                        seen_document = True
                        same_document_penalty = max(same_document_penalty, 0.08)
                    if document_page_key(selected_document) == page_key and _has_page_identity(page_key):
                        seen_page = True
                        same_page_penalty = max(same_page_penalty, 0.18)
                    if document_section_key(selected_document) == section_key and section_key[2]:
                        seen_section = True
                        same_section_penalty = max(same_section_penalty, 0.10)

                diversity_bonus = 0.0
                if not seen_document:
                    diversity_bonus += 0.18
                if not seen_page:
                    diversity_bonus += 0.16
                if not seen_section:
                    diversity_bonus += 0.10

                diversity_score = max(
                    0.0,
                    min(
                        1.0,
                        (1.0 - max_similarity)
                        + diversity_bonus
                        - same_document_penalty
                        - same_page_penalty
                        - same_section_penalty,
                    ),
                )
                mmr_score = (
                    (config.DIVERSITY_MMR_LAMBDA * relevance)
                    + ((1.0 - config.DIVERSITY_MMR_LAMBDA) * diversity_score)
                    - same_document_penalty
                    - same_page_penalty
                )

            if mmr_score > best_mmr_score:
                best_index = index
                best_mmr_score = mmr_score
                best_diversity_score = diversity_score

        if best_index is None:
            break

        selected_item = ranked_items.pop(best_index)
        selected_items.append(selected_item)
        if isinstance(selected_item, dict):
            selected_item["diversity_score"] = round(best_diversity_score, 4)
            selected_item["mmr_score"] = round(best_mmr_score, 4)

    if len(selected_items) >= min_results:
        return selected_items

    remaining_items = [
        item
        for item in ranked_items
        if item not in selected_items
    ]
    selected_items.extend(remaining_items[: max(0, min_results - len(selected_items))])
    return selected_items[:max_results]

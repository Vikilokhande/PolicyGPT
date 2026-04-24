import time
from concurrent.futures import Executor

from .query_processing import build_query_profile
from .logging_utils import log_pipeline_trace
from .scoring import keyword_overlap_score, normalized_source_name


def _group_sources(documents):
    grouped = {}
    ordered_keys = []

    for document in documents or []:
        metadata = dict(getattr(document, "metadata", {}) or {})
        source_name = metadata.get("source_name") or metadata.get("source") or "Unknown source"
        page = metadata.get("page")
        page_label = str(page + 1) if isinstance(page, int) else "unknown"
        group_key = (str(source_name).strip(), page_label)
        if group_key not in grouped:
            grouped[group_key] = {
                "source_name": str(source_name).strip(),
                "page_label": page_label,
                "documents": [],
            }
            ordered_keys.append(group_key)

        grouped[group_key]["documents"].append(document)

    return [grouped[key] for key in ordered_keys]


def _safe_float(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _document_group_rank(document, profile) -> tuple[float, float]:
    metadata = getattr(document, "metadata", {}) or {}
    rerank_score = metadata.get("final_score", metadata.get("selection_score", metadata.get("rerank_score", metadata.get("cross_encoder_score"))))
    score = metadata.get("score", metadata.get("final_score", metadata.get("combined_relevance", metadata.get("cross_encoder_score", 0.0))))
    lexical_score = keyword_overlap_score(profile, document)
    return (
        _safe_float(rerank_score) if rerank_score is not None else -1.0,
        max(_safe_float(score), float(lexical_score)),
    )


def resolve_question_sources(question: str, documents, *, max_sources: int = 1) -> dict[str, object]:
    started = time.perf_counter()
    profile = build_query_profile(question)
    ranked_groups = []

    for index, group in enumerate(_group_sources(documents), start=1):
        rerank_score = -1.0
        score = 0.0
        for document in group["documents"]:
            document_rerank_score, document_score = _document_group_rank(document, profile)
            rerank_score = max(rerank_score, document_rerank_score)
            score = max(score, document_score)

        normalized_name = normalized_source_name(group["documents"][0]) if group["documents"] else ""
        if normalized_name and any(term in normalized_name for term in profile.get("ranked_terms", ())):
            score += 0.25

        ranked_groups.append((rerank_score, score, index, group))

    ranked_groups.sort(key=lambda item: (-item[0], -item[1], item[2]))
    lines = [
        f"{group['source_name']} - Page {group['page_label']}"
        for _rerank_score, _score, _index, group in ranked_groups[:max_sources]
    ]
    log_pipeline_trace(
        stage="source_resolve",
        input_count=len(list(documents or [])),
        output_count=len(lines),
    )

    return {
        "lines": lines,
        "elapsed_ms": round((time.perf_counter() - started) * 1000, 2),
    }


def resolve_question_sources_async(question: str, documents, *, executor: Executor):
    return executor.submit(resolve_question_sources, question, documents)

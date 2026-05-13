from __future__ import annotations

import re

from . import config
from .normalization import normalize_document_id

try:  # pragma: no cover - optional embedding-backed similarity
    from .vector_adapter import semantic_similarity as _query_text_similarity
    from .vector_adapter import text_similarity as _text_similarity
except Exception:  # pragma: no cover - lexical fallback path
    _query_text_similarity = None
    _text_similarity = None

_WORD_RE = re.compile(r"[a-z0-9]+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_METADATA_LINE_RE = re.compile(r"^(?:\[[^\]]+\]|document id:|chunk id:|content:)\s*", re.IGNORECASE)
_TOC_RE = re.compile(
    r"\b(table of contents|contents|index|navigation|chapter\s+\d+)\b",
    re.IGNORECASE,
)
_PAGE_NAV_RE = re.compile(r"\bpage\s+\d+\s+(?:of|/)\s+\d+\b", re.IGNORECASE)
_NAV_CONTROL_RE = re.compile(r"^(?:previous|next|home|back)\b(?:\s*[:>\-].*)?$", re.IGNORECASE)
_POLICY_SIGNAL_RE = re.compile(
    r"\b("
    r"allow|allowed|applies|apply|approval|benefit|contact|definition|definitions|"
    r"eligible|eligibility|entitlement|entitlements|limit|maximum|minimum|must|"
    r"policy|request|requests|require|required|requires|reset|responsibility|"
    r"responsibilities|reimbursement|rule|rules|shall|should|submit|support|tracked|used"
    r")\b",
    re.IGNORECASE,
)
_LOW_INFO_LINE_RE = re.compile(
    r"^(?:page\s+\d+|continued|confidential|copyright|all rights reserved)$",
    re.IGNORECASE,
)
_STOPWORDS = {
    *config.QUERY_STOPWORDS,
    "all",
    "and",
    "chapter",
    "content",
    "contents",
    "document",
    "footer",
    "header",
    "page",
    "pages",
    "policy",
    "section",
    "table",
}


def _normalize_text(value: str) -> str:
    return " ".join(str(value or "").split()).strip()


def _document_metadata(document) -> dict:
    return getattr(document, "metadata", {}) or {}


def chunk_text(document_or_text) -> str:
    if isinstance(document_or_text, str):
        return _normalize_text(document_or_text)
    return _normalize_text(getattr(document_or_text, "page_content", "") or "")


def chunk_heading(document) -> str:
    metadata = _document_metadata(document)
    return _normalize_text(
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


def chunk_source_name(document) -> str:
    metadata = _document_metadata(document)
    return _normalize_text(
        metadata.get("document_name")
        or metadata.get("source_name")
        or metadata.get("source")
        or metadata.get("title")
        or metadata.get("document_filename")
        or metadata.get("filename")
        or ""
    )


def chunk_page(document):
    return _document_metadata(document).get("page")


def chunk_document_id(document) -> str:
    return normalize_document_id(_document_metadata(document).get("document_id"))


def chunk_subsection_key(document) -> str:
    metadata = _document_metadata(document)
    return str(metadata.get("parent_section") or metadata.get("section_id") or "").strip()


def chunk_identifier(document) -> str:
    metadata = _document_metadata(document)
    return str(metadata.get("chunk_id") or metadata.get("section_id") or "").strip()


def _meaningful_tokens(text: str) -> list[str]:
    return [
        token
        for token in _WORD_RE.findall(str(text or "").lower())
        if (len(token) > 2 or token.isdigit()) and token not in _STOPWORDS
    ]


def meaningful_token_count(text: str) -> int:
    return len(_meaningful_tokens(text))


def semantic_density(text: str) -> float:
    tokens = _meaningful_tokens(text)
    if not tokens:
        return 0.0
    unique_ratio = len(set(tokens)) / max(1, len(tokens))
    sentence_count = len([sentence for sentence in _SENTENCE_SPLIT_RE.split(_normalize_text(text)) if sentence.strip()])
    sentence_bonus = min(0.12, 0.03 * sentence_count)
    return max(0.0, min(1.0, unique_ratio + sentence_bonus))


def looks_like_navigation_chunk(text: str) -> bool:
    normalized_text = _normalize_text(text)
    if not normalized_text:
        return True
    lowered_text = normalized_text.lower()
    if _TOC_RE.search(normalized_text) or _PAGE_NAV_RE.search(normalized_text):
        return True
    if _NAV_CONTROL_RE.fullmatch(normalized_text) and len(normalized_text.split()) <= 3:
        return True
    if lowered_text.count("....") > 0 or lowered_text.count(" . . . ") > 0:
        return True

    lines = [line for line in str(text or "").splitlines() if _normalize_text(line)]
    short_lines = 0
    numeric_lines = 0
    for line in lines:
        cleaned_line = _normalize_text(line)
        if len(cleaned_line.split()) <= 5:
            short_lines += 1
        if re.search(r"\b\d+\b", cleaned_line):
            numeric_lines += 1
    return bool(lines and short_lines >= max(3, len(lines) * 0.6) and numeric_lines >= max(2, len(lines) // 3))


def has_repeated_headers(text: str) -> bool:
    lines = [_normalize_text(line).lower() for line in str(text or "").splitlines() if _normalize_text(line)]
    if len(lines) < 3:
        return False

    seen = {}
    duplicate_lines = 0
    for line in lines:
        if len(line.split()) > 10:
            continue
        seen[line] = seen.get(line, 0) + 1
        if seen[line] > 1:
            duplicate_lines += 1
    return duplicate_lines >= max(2, len(lines) // 3)


def has_complete_metadata(document) -> bool:
    metadata = _document_metadata(document)
    if not chunk_document_id(document):
        return False
    if chunk_page(document) is None:
        return False
    if not chunk_source_name(document):
        return False
    if not chunk_identifier(document):
        return False
    return True


def _is_high_value_short_chunk(document, text: str, meaningful_tokens: int) -> bool:
    normalized_text = _normalize_text(text)
    if not normalized_text:
        return False
    minimum_short_chunk_tokens = max(4, int(config.CHUNK_MIN_MEANINGFUL_TOKENS) // 4)
    if meaningful_tokens < minimum_short_chunk_tokens:
        return False

    if re.search(r"\b\d+(?:\.\d+)?\b", normalized_text):
        return True
    if _POLICY_SIGNAL_RE.search(normalized_text):
        return True

    heading_text = chunk_heading(document)
    if heading_text and _POLICY_SIGNAL_RE.search(heading_text):
        return True

    sentence_count = len(
        [sentence for sentence in _SENTENCE_SPLIT_RE.split(normalized_text) if sentence.strip()]
    )
    return sentence_count >= 2 and len(set(_meaningful_tokens(normalized_text))) >= max(5, meaningful_tokens - 2)


def chunk_quality_report(document) -> dict[str, object]:
    text = chunk_text(document)
    reasons = []
    meaningful_tokens = meaningful_token_count(text)
    density = semantic_density(text)
    metadata_complete = has_complete_metadata(document)

    if not metadata_complete:
        reasons.append("metadata_incomplete")
    if looks_like_navigation_chunk(text):
        reasons.append("navigation_or_toc")
    if has_repeated_headers(text):
        reasons.append("repeated_headers")
    if (
        meaningful_tokens < int(config.CHUNK_MIN_MEANINGFUL_TOKENS)
        and not _is_high_value_short_chunk(document, text, meaningful_tokens)
    ):
        reasons.append("too_few_meaningful_tokens")
    if density < float(config.CHUNK_MIN_SEMANTIC_DENSITY) and not _POLICY_SIGNAL_RE.search(text):
        reasons.append("low_semantic_density")

    return {
        "accepted": not reasons,
        "reasons": tuple(reasons),
        "meaningful_tokens": meaningful_tokens,
        "semantic_density": round(float(density), 4),
        "metadata_complete": metadata_complete,
    }


def is_quality_chunk(document) -> bool:
    return bool(chunk_quality_report(document).get("accepted"))


def _line_is_high_value(line: str) -> bool:
    normalized_line = _normalize_text(line)
    if not normalized_line:
        return False
    if re.search(r"\b\d+(?:\.\d+)?\b", normalized_line):
        return True
    if _POLICY_SIGNAL_RE.search(normalized_line):
        return True
    return False


def _line_is_low_information(line: str) -> bool:
    normalized_line = _normalize_text(line)
    if not normalized_line:
        return True
    if _METADATA_LINE_RE.match(normalized_line):
        return True
    if _LOW_INFO_LINE_RE.match(normalized_line):
        return True
    if looks_like_navigation_chunk(normalized_line):
        return True
    return len(_meaningful_tokens(normalized_line)) <= 1 and not _line_is_high_value(normalized_line)


def _dedupe_sentences(text: str) -> str:
    seen = set()
    selected = []
    for sentence in _SENTENCE_SPLIT_RE.split(_normalize_text(text)):
        cleaned_sentence = _normalize_text(sentence)
        if not cleaned_sentence:
            continue
        sentence_key = cleaned_sentence.lower()
        if sentence_key in seen:
            continue
        seen.add(sentence_key)
        selected.append(cleaned_sentence)
    return " ".join(selected).strip()


def compress_chunk_text(text: str) -> str:
    selected_lines = []
    seen_lines = set()
    for raw_line in str(text or "").splitlines():
        cleaned_line = _normalize_text(raw_line)
        if not cleaned_line:
            continue
        lowered_line = cleaned_line.lower()
        if lowered_line in seen_lines:
            continue
        if _line_is_low_information(cleaned_line) and not _line_is_high_value(cleaned_line):
            continue
        seen_lines.add(lowered_line)
        selected_lines.append(cleaned_line)

    if not selected_lines:
        return _dedupe_sentences(text)
    return _dedupe_sentences("\n".join(selected_lines))


def _lexical_similarity(left_text: str, right_text: str) -> float:
    left_terms = set(_meaningful_tokens(left_text))
    right_terms = set(_meaningful_tokens(right_text))
    if not left_terms or not right_terms:
        return 0.0
    return len(left_terms & right_terms) / max(1, len(left_terms | right_terms))


def semantic_chunk_similarity(left, right) -> float:
    left_text = chunk_text(left)
    right_text = chunk_text(right)
    if not left_text or not right_text:
        return 0.0

    heading_left = chunk_heading(left) if not isinstance(left, str) else ""
    heading_right = chunk_heading(right) if not isinstance(right, str) else ""
    body_similarity = _text_similarity(left_text, right_text) if _text_similarity is not None else _lexical_similarity(left_text, right_text)
    if not heading_left or not heading_right:
        return max(0.0, min(1.0, body_similarity))
    heading_similarity = _text_similarity(heading_left, heading_right) if _text_similarity is not None else _lexical_similarity(heading_left, heading_right)
    return max(0.0, min(1.0, (0.8 * body_similarity) + (0.2 * heading_similarity)))


def question_chunk_similarity(question: str, document) -> float:
    text = chunk_text(document)
    if not question or not text:
        return 0.0
    if _query_text_similarity is not None:
        try:
            return max(
                float(_query_text_similarity(question, text) or 0.0),
                float(_query_text_similarity(question, f"{chunk_heading(document)} {text}") or 0.0),
            )
        except Exception:  # pragma: no cover - fallback path
            pass
    return _lexical_similarity(question, text)


def _question_term_overlap_count(question: str, document) -> int:
    question_terms = {
        token
        for token in _WORD_RE.findall(_normalize_text(question).lower())
        if len(token) > 2 and token not in _STOPWORDS
    }
    document_terms = {
        token
        for token in _WORD_RE.findall(chunk_text(document).lower())
        if len(token) > 2 and token not in _STOPWORDS
    }
    return len(question_terms & document_terms)


def same_page_or_section(left, right) -> bool:
    if chunk_document_id(left) and chunk_document_id(left) == chunk_document_id(right):
        if chunk_page(left) is not None and chunk_page(left) == chunk_page(right):
            return True
        if chunk_subsection_key(left) and chunk_subsection_key(left) == chunk_subsection_key(right):
            return True
    left_heading = chunk_heading(left)
    right_heading = chunk_heading(right)
    return bool(left_heading and right_heading and left_heading == right_heading)


def semantically_coherent_neighbor(anchor, candidate, *, threshold: float | None = None) -> bool:
    required_threshold = float(threshold if threshold is not None else config.REFINEMENT_SEMANTIC_SIMILARITY)
    if not same_page_or_section(anchor, candidate):
        return False
    if chunk_heading(anchor) and chunk_heading(candidate) and chunk_heading(anchor) != chunk_heading(candidate):
        return False
    if chunk_subsection_key(anchor) and chunk_subsection_key(candidate) and chunk_subsection_key(anchor) != chunk_subsection_key(candidate):
        return False
    return semantic_chunk_similarity(anchor, candidate) >= required_threshold


def _document_relevance_density(document) -> float:
    metadata = _document_metadata(document)
    try:
        return float(metadata.get("relevance_density", 0.0) or 0.0)
    except (TypeError, ValueError):
        return 0.0


def select_semantic_cluster(
    question: str,
    documents,
    *,
    limit: int,
    min_similarity: float | None = None,
    anchor_document=None,
    strict_intent: bool = True,
):
    candidate_documents = [document for document in list(documents or []) if document is not None]
    if not candidate_documents:
        return [], []

    cluster_threshold = float(min_similarity if min_similarity is not None else config.SEMANTIC_CHUNK_GROUP_SIMILARITY)
    ranked_documents = [
        item["document"]
        for item in sorted(
            [
                {
                    "document": document,
                    "index": index,
                    "question_similarity": question_chunk_similarity(question, document),
                    "score": float(
                        (
                            _document_metadata(document).get("final_context_score")
                            or _document_metadata(document).get("final_score")
                            or _document_metadata(document).get("score")
                            or 0.0
                        )
                        or 0.0
                    ),
                }
                for index, document in enumerate(candidate_documents)
            ],
            key=lambda item: (
                -item["question_similarity"],
                -item["score"],
                item["index"],
                chunk_document_id(item["document"]),
                chunk_identifier(item["document"]),
            ),
        )
    ]
    anchor = anchor_document if anchor_document in candidate_documents else None
    if anchor is None:
        anchor = next(
            (document for document in ranked_documents if bool(chunk_quality_report(document).get("accepted"))),
            ranked_documents[0],
        )
    anchor_question_similarity = question_chunk_similarity(question, anchor)
    selected = []
    rejected = []

    for document in ranked_documents:
        report = chunk_quality_report(document)
        similarity_to_anchor = semantic_chunk_similarity(anchor, document)
        similarity_to_question = question_chunk_similarity(question, document)
        question_term_overlap = _question_term_overlap_count(question, document)
        relevance_density = _document_relevance_density(document)
        same_scope = same_page_or_section(anchor, document)
        same_document = bool(
            chunk_document_id(anchor)
            and chunk_document_id(anchor) == chunk_document_id(document)
        )
        strong_exact_support = bool(
            int((_document_metadata(document).get("exact_phrase_hits", 0) or 0)) > 0
            or int((_document_metadata(document).get("exact_term_matches", 0) or 0)) >= 2
            or int((_document_metadata(document).get("focus_phrase_match_count", 0) or 0)) > 0
        )
        if not selected and bool(report["accepted"]):
            selected.append(document)
            continue
        if not report["accepted"]:
            rejected.append(
                {
                    "document_id": chunk_document_id(document),
                    "page": chunk_page(document),
                    "chunk_id": chunk_identifier(document),
                    "reason": ",".join(report["reasons"]),
                    "similarity_to_anchor": round(float(similarity_to_anchor), 4),
                }
            )
            continue
        if same_scope and similarity_to_anchor >= max(0.58, cluster_threshold - 0.12):
            selected.append(document)
        elif (
            similarity_to_anchor >= max(0.68, cluster_threshold)
            and similarity_to_question >= max(0.5, anchor_question_similarity - 0.12)
        ):
            selected.append(document)
        elif (
            same_document
            and relevance_density >= float(config.RELEVANCE_DENSITY_RELAXED_MIN)
            and strong_exact_support
            and similarity_to_question >= max(0.5, anchor_question_similarity - 0.10)
            and (not strict_intent or similarity_to_anchor >= max(0.45, cluster_threshold - 0.28))
        ):
            selected.append(document)
        elif (
            same_document
            and question_term_overlap >= 2
            and float(
                (
                    _document_metadata(document).get("final_context_score")
                    or _document_metadata(document).get("final_score")
                    or _document_metadata(document).get("score")
                    or 0.0
                )
                or 0.0
            ) >= 0.65
        ):
            selected.append(document)
        elif (
            not strict_intent
            and similarity_to_anchor >= max(0.62, cluster_threshold - 0.08)
            and similarity_to_question >= max(0.48, cluster_threshold - 0.18)
        ):
            selected.append(document)
        else:
            rejected.append(
                {
                    "document_id": chunk_document_id(document),
                    "page": chunk_page(document),
                    "chunk_id": chunk_identifier(document),
                    "reason": "semantic_mismatch",
                    "similarity_to_anchor": round(float(similarity_to_anchor), 4),
                    "question_similarity": round(float(similarity_to_question), 4),
                    "relevance_density": round(float(relevance_density), 4),
                }
            )
        if len(selected) >= limit:
            break

    if not selected and ranked_documents:
        selected.append(anchor)

    return selected[:limit], rejected

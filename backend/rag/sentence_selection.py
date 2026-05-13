"""Sentence-level selection engine for extractive-first grounded QA.

After chunk-level retrieval (which is already high-quality), this module
splits retrieved chunks into individual sentences and selects the best
supporting sentence(s) using a hybrid scoring approach:
  - Semantic similarity (MiniLM-L6-v2 cosine)
  - Token overlap with the question
  - Numeric/entity preservation bonus
  - Question-intent detection (numeric vs. descriptive)

This prevents the common failure mode where the correct chunk is retrieved
but the wrong adjacent sentence is selected for the final answer.
"""

from __future__ import annotations

import re
from functools import lru_cache

from .context_utils import (
    _cosine_similarity,
    _grounding_embedding,
    _grounding_model,
    _normalized_text,
    split_sentences,
)
from .logging_utils import log_event

# ── Regex patterns ────────────────────────────────────────────────────

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_METADATA_LINE_RE = re.compile(
    r"^(?:\[[^\]]+\]|document id:|chunk id:|content:)\s*",
    re.IGNORECASE,
)
_LIST_MARKER_RE = re.compile(r"^(?:[-*]+|\d+[.)]?)$")
# Terminal punctuation that marks a complete sentence
_TERMINAL_PUNCT_RE = re.compile(r"[.!?:;]$")
# Trailing words that indicate mid-sentence truncation
_TRAILING_INCOMPLETE_RE = re.compile(
    r"\b(?:the|a|an|of|for|in|to|by|at|on|with|from|and|or|but|is|are|was|were|not|as|that|this|which)\s*$",
    re.IGNORECASE,
)

# Question patterns that signal a NUMERIC answer is expected
_NUMERIC_QUESTION_RE = re.compile(
    r"\b(?:how many|how much|number of|maximum|minimum|entitlement|entitled|"
    r"limit|allowed|days|count|total|percentage|salary|amount|quota)\b",
    re.IGNORECASE,
)

# Question patterns for action/process answers
_ACTION_QUESTION_RE = re.compile(
    r"\b(?:what must|what should|what do|what happens|what type|how to|"
    r"procedure|process|what is used|when should)\b",
    re.IGNORECASE,
)

# Multi-word question phrases to match in answers (order matters: longer first)
_KEY_PHRASES_TO_EXTRACT = [
    "carry forward", "carried forward", "without pay", "leave without",
    "prior approval", "prior consent", "leave application",
    "leave without pay", "application system", "casual leave", "sick leave", "privilege leave",
    "leave encashment", "basic salary",
    "earned leave", "maternity leave", "paternity leave",
    "bereavement leave", "medical certificate", "line manager",
]

_STOP_TERMS = {
    "about", "after", "again", "also", "because", "been", "being",
    "between", "could", "does", "from", "have", "into", "must",
    "only", "over", "same", "should", "such", "than", "that",
    "their", "them", "there", "these", "they", "this", "those",
    "under", "what", "when", "where", "which", "while", "with", "would",
}

# Policy-specific entity terms that MUST be preserved in answers
_ENTITY_LABELS = {
    "casual", "sick", "privilege", "maternity", "paternity",
    "bereavement", "relocation", "earned", "carry", "forward",
    "encashment", "reimbursement", "conveyance", "travel",
    "security", "password", "compliance", "governance",
    "hr", "without", "pay", "lapse", "lapses", "unused",
    "prior", "approval", "consent", "application",
    "exhausted", "unplanned", "unwell", "basic", "salary",
    "holiday", "holidays", "combine", "combined", "prefix",
    "prefixed", "suffix", "suffixed",
}

_ACTION_ANSWER_MARKERS = (
    "apply", "application", "approval", "approve", "approved",
    "can", "carry", "carried", "combined", "consent", "lapse",
    "lapses", "leave without pay", "must", "may", "obtain",
    "prefixed", "prior approval", "prior consent", "required",
    "require", "submit", "submitted", "suffixed", "system",
    "use", "used", "will", "without pay",
)

_HIGH_PRECISION_ENTITY_TERMS = {
    "application", "approval", "basic", "carry", "casual", "combined",
    "consent", "encashment", "forward", "holiday", "holidays", "lapse",
    "lapses", "pay", "prefix", "prefixed", "prior", "privilege",
    "salary", "sick", "suffix", "suffixed", "unplanned", "unused",
    "without",
}


# ── Token helpers ─────────────────────────────────────────────────────

@lru_cache(maxsize=512)
def _extract_tokens(text: str) -> frozenset[str]:
    """Extract meaningful lowercase tokens from text (cached)."""
    return frozenset(
        token
        for token in _TOKEN_RE.findall(str(text or "").lower())
        if len(token) > 2 and token not in _STOP_TERMS
    )


@lru_cache(maxsize=512)
def _extract_numbers(text: str) -> frozenset[str]:
    """Extract all numeric values from text (cached)."""
    return frozenset(_NUMBER_RE.findall(str(text or "")))


@lru_cache(maxsize=512)
def _extract_entity_labels(text: str) -> frozenset[str]:
    """Extract policy-specific entity labels present in text (cached)."""
    text_lower = str(text or "").lower()
    return frozenset(label for label in _ENTITY_LABELS if label in text_lower)


def _extract_key_phrases(text: str) -> set[str]:
    """Extract multi-word key phrases present in text."""
    text_lower = str(text or "").lower()
    return {phrase for phrase in _KEY_PHRASES_TO_EXTRACT if phrase in text_lower}


def _is_numeric_question(question: str) -> bool:
    """Detect if the question expects a numeric or quantitative answer."""
    return bool(_NUMERIC_QUESTION_RE.search(question))


def _is_action_question(question: str) -> bool:
    """Detect if the question asks about processes or consequences."""
    return bool(_ACTION_QUESTION_RE.search(question))


# ── Sentence extraction ──────────────────────────────────────────────

def extract_candidate_sentences(chunk_text: str) -> list[str]:
    """Split a chunk into clean, non-metadata sentences.

    Also produces *merged* candidates: short data sentences (like
    "Entitlement: 12 Days per annum") are merged with their preceding
    sentence to produce more complete answer candidates.

    Filters out:
    - Empty strings
    - Metadata lines (document ID, chunk ID, etc.)
    - List markers only
    """
    raw_sentences = []
    for sentence in split_sentences(chunk_text):
        cleaned = _normalized_text(sentence)
        if not cleaned:
            continue
        if _METADATA_LINE_RE.match(cleaned):
            continue
        if _LIST_MARKER_RE.fullmatch(cleaned):
            continue
        # Keep short policy labels (for example "Privilege Leave") so they can
        # merge with adjacent entitlement/value lines into a complete candidate.
        word_count = len(cleaned.split())
        has_number = bool(_NUMBER_RE.search(cleaned))
        has_policy_signal = bool(_extract_entity_labels(cleaned) or _extract_key_phrases(cleaned))
        if word_count < 3 and not has_number and not has_policy_signal:
            continue
        raw_sentences.append(cleaned)

    # Build merged candidates: merge short data lines with preceding sentence
    candidates = []
    for idx, sent in enumerate(raw_sentences):
        candidates.append(sent)
        word_count = len(sent.split())
        # Merge short data sentences (like "Entitlement: 12 Days per annum")
        # with the preceding sentence to form a complete answer
        if idx > 0 and (word_count < 8 or ":" in sent):
            prev = raw_sentences[idx - 1]
            merged = f"{prev} {sent}"
            # Don't add duplicates of very long merges
            if len(merged.split()) < 35:
                candidates.append(merged)
        # Also merge with NEXT sentence if current is short
        if idx < len(raw_sentences) - 1 and word_count < 8:
            next_sent = raw_sentences[idx + 1]
            merged = f"{sent} {next_sent}"
            if len(merged.split()) < 35:
                candidates.append(merged)

    return candidates


def _contains_marker(text: str, markers) -> bool:
    text_lower = str(text or "").lower()
    if not text_lower:
        return False

    sentence_tokens = set(_TOKEN_RE.findall(text_lower))
    for marker in markers:
        normalized_marker = str(marker or "").strip().lower()
        if not normalized_marker:
            continue
        if " " in normalized_marker:
            if normalized_marker in text_lower:
                return True
            continue
        if normalized_marker in sentence_tokens:
            return True
    return False


def validate_extractive_candidate(
    question: str,
    sentence: str,
    *,
    context: str = "",
) -> dict[str, object]:
    """Decide whether a candidate sentence is complete enough to answer directly.

    This is intentionally stricter than ranking alone. It prevents the
    extractive fast path from returning a grounded but wrong adjacent sentence
    when the retrieved page contains multiple related leave-policy facts.
    """
    normalized_question = _normalized_text(question)
    normalized_sentence = _normalized_text(sentence)
    if not normalized_sentence:
        return {"passed": False, "reason": "empty_candidate", "score": 0.0}

    q_tokens = _extract_tokens(normalized_question)
    s_tokens = _extract_tokens(normalized_sentence)
    overlap_ratio = (
        len(q_tokens & s_tokens) / max(1, len(q_tokens))
        if q_tokens else 0.0
    )
    entity_validation = validate_numeric_entity_overlap(
        normalized_question,
        normalized_sentence,
        context=context,
    )
    entity_score = float(entity_validation.get("score", 0.0) or 0.0)
    q_numbers = _extract_numbers(normalized_question)
    s_numbers = _extract_numbers(normalized_sentence)
    q_entities = _extract_entity_labels(normalized_question)
    s_entities = _extract_entity_labels(normalized_sentence)
    entity_overlap = q_entities & s_entities
    critical_entities = q_entities & _HIGH_PRECISION_ENTITY_TERMS
    q_phrases = _extract_key_phrases(normalized_question)
    s_phrases = _extract_key_phrases(normalized_sentence)
    phrase_overlap = q_phrases & s_phrases
    sem_score = semantic_sentence_score(normalized_question, normalized_sentence)
    is_numeric_q = _is_numeric_question(normalized_question)
    is_action_q = _is_action_question(normalized_question)
    has_action_marker = _contains_marker(normalized_sentence, _ACTION_ANSWER_MARKERS)
    requires_action_marker = bool(
        normalized_question.lower().startswith(("what must", "what happens", "how to"))
        or re.search(r"\b(?:before|procedure|process)\b", normalized_question, re.IGNORECASE)
    )

    if is_truncated_sentence(normalized_sentence):
        return {
            "passed": False,
            "reason": "truncated_candidate",
            "score": entity_score,
            "semantic_score": round(sem_score, 4),
            "overlap_ratio": round(overlap_ratio, 4),
        }

    if is_numeric_q:
        if not s_numbers:
            return {
                "passed": False,
                "reason": "numeric_answer_missing_number",
                "score": entity_score,
                "semantic_score": round(sem_score, 4),
                "overlap_ratio": round(overlap_ratio, 4),
            }
        if q_numbers and not (q_numbers & s_numbers):
            return {
                "passed": False,
                "reason": "question_number_not_preserved",
                "score": entity_score,
                "semantic_score": round(sem_score, 4),
                "overlap_ratio": round(overlap_ratio, 4),
            }
        if critical_entities and not (entity_overlap or phrase_overlap):
            return {
                "passed": False,
                "reason": "missing_critical_numeric_entity",
                "score": entity_score,
                "semantic_score": round(sem_score, 4),
                "overlap_ratio": round(overlap_ratio, 4),
            }
        if q_phrases and not phrase_overlap and not entity_overlap and overlap_ratio < 0.34:
            return {
                "passed": False,
                "reason": "missing_numeric_phrase_match",
                "score": entity_score,
                "semantic_score": round(sem_score, 4),
                "overlap_ratio": round(overlap_ratio, 4),
            }
        passed = bool(
            sem_score >= 0.18
            and (
                entity_score >= 0.34
                or overlap_ratio >= 0.30
                or bool(phrase_overlap)
                or bool(entity_overlap)
            )
        )
        reason = "numeric_candidate_verified" if passed else "numeric_candidate_too_weak"
    elif is_action_q:
        if requires_action_marker and not has_action_marker:
            return {
                "passed": False,
                "reason": "missing_action_marker",
                "score": entity_score,
                "semantic_score": round(sem_score, 4),
                "overlap_ratio": round(overlap_ratio, 4),
            }
        if q_phrases and not phrase_overlap and overlap_ratio < 0.28 and sem_score < 0.38:
            return {
                "passed": False,
                "reason": "missing_action_phrase_match",
                "score": entity_score,
                "semantic_score": round(sem_score, 4),
                "overlap_ratio": round(overlap_ratio, 4),
            }
        if len(critical_entities) >= 2 and not entity_overlap and overlap_ratio < 0.45 and sem_score < 0.45:
            return {
                "passed": False,
                "reason": "missing_critical_action_entities",
                "score": entity_score,
                "semantic_score": round(sem_score, 4),
                "overlap_ratio": round(overlap_ratio, 4),
            }
        passed = bool(
            (sem_score >= 0.18 or overlap_ratio >= 0.18 or phrase_overlap or entity_overlap)
            and (
                has_action_marker
                or bool(phrase_overlap)
                or bool(entity_overlap)
                or overlap_ratio >= 0.45
                or sem_score >= 0.45
            )
        )
        reason = "action_candidate_verified" if passed else "action_candidate_too_weak"
    else:
        if q_phrases and not phrase_overlap and overlap_ratio < 0.30 and sem_score < 0.35:
            return {
                "passed": False,
                "reason": "missing_default_phrase_match",
                "score": entity_score,
                "semantic_score": round(sem_score, 4),
                "overlap_ratio": round(overlap_ratio, 4),
            }
        if critical_entities and not entity_overlap and entity_score < 0.20 and sem_score < 0.45:
            return {
                "passed": False,
                "reason": "missing_critical_entities",
                "score": entity_score,
                "semantic_score": round(sem_score, 4),
                "overlap_ratio": round(overlap_ratio, 4),
            }
        passed = bool(
            sem_score >= 0.22
            or overlap_ratio >= 0.30
            or entity_score >= 0.34
            or bool(phrase_overlap)
        )
        reason = "default_candidate_verified" if passed else "default_candidate_too_weak"

    return {
        "passed": passed,
        "reason": reason,
        "score": round(entity_score, 4),
        "semantic_score": round(sem_score, 4),
        "overlap_ratio": round(overlap_ratio, 4),
        "entity_overlap": sorted(entity_overlap),
        "phrase_overlap": sorted(phrase_overlap),
        "has_action_marker": has_action_marker,
    }


# ── Semantic scoring ──────────────────────────────────────────────────

def semantic_sentence_score(question: str, sentence: str) -> float:
    """Compute semantic similarity between question and sentence.

    Uses MiniLM-L6-v2 cosine similarity when available,
    falls back to token Jaccard overlap.
    """
    q_emb = _grounding_embedding(question)
    s_emb = _grounding_embedding(sentence)
    if q_emb and s_emb:
        return _cosine_similarity(q_emb, s_emb)
    # Fallback: token Jaccard
    q_tokens = _extract_tokens(question)
    s_tokens = _extract_tokens(sentence)
    if not q_tokens or not s_tokens:
        return 0.0
    return len(q_tokens & s_tokens) / max(1, len(q_tokens | s_tokens))


# ── Entity/numeric validation ────────────────────────────────────────

def validate_numeric_entity_overlap(
    question: str,
    sentence: str,
    *,
    context: str = "",
) -> dict[str, object]:
    """Validate that key numeric values and entity labels from
    the question and context are preserved in the candidate sentence.

    Returns a dict with:
      - question_numbers_in_sentence: bool
      - context_numbers_in_sentence: set of numbers found
      - entity_labels_preserved: set of matching labels
      - score: float 0.0–1.0
    """
    q_numbers = _extract_numbers(question)
    ctx_numbers = _extract_numbers(context)
    s_numbers = _extract_numbers(sentence)

    q_entities = _extract_entity_labels(question)
    s_entities = _extract_entity_labels(sentence)

    # Numbers from either question or context that appear in sentence
    relevant_numbers = (q_numbers | ctx_numbers) & s_numbers
    # Entity labels from question that appear in sentence
    preserved_entities = q_entities & s_entities

    # Score: ratio of preserved items
    total_expected = len(q_numbers) + len(q_entities)
    total_found = len(q_numbers & s_numbers) + len(preserved_entities)

    return {
        "question_numbers_in_sentence": bool(q_numbers & s_numbers) or not q_numbers,
        "context_numbers_in_sentence": relevant_numbers,
        "entity_labels_preserved": preserved_entities,
        "score": total_found / max(1, total_expected),
    }


# ── Main sentence selection ──────────────────────────────────────────

def select_best_supporting_sentence(
    question: str,
    documents,
    *,
    top_k: int = 1,
) -> list[str]:
    """Select the best supporting sentence(s) from retrieved documents.

    Scoring formula per sentence (question-intent-adaptive):
      Base:
        sem_score    = MiniLM cosine similarity
        overlap      = question token overlap ratio
        entity_score = numeric/entity preservation score
        position     = earlier sentences get small bonus

      Intent-adaptive weights:
        Numeric questions (how many, entitlement, maximum):
          → Heavy weight on numeric content (has_numbers bonus)
          → Boost for sentences with data patterns ("Entitlement: X")
        Action/process questions (what must, what happens):
          → Heavy weight on matching key phrases

    Args:
        question: The user's question.
        documents: Retrieved document objects (with .page_content).
        top_k: Number of best sentences to return.

    Returns:
        List of best supporting sentence strings, ordered by score.
    """
    all_candidates: list[dict] = []
    q_tokens = _extract_tokens(question)
    q_numbers = _extract_numbers(question)
    q_entities = _extract_entity_labels(question)
    q_phrases = _extract_key_phrases(question)
    is_numeric_q = _is_numeric_question(question)
    is_action_q = _is_action_question(question)

    for doc_idx, document in enumerate(documents or []):
        page_content = _normalized_text(
            getattr(document, "page_content", "") or ""
        )
        if not page_content:
            continue

        sentences = extract_candidate_sentences(page_content)
        for sent_idx, sentence in enumerate(sentences):
            # 1. Semantic similarity
            sem_score = semantic_sentence_score(question, sentence)

            # 2. Token overlap ratio
            s_tokens = _extract_tokens(sentence)
            overlap = len(q_tokens & s_tokens)
            overlap_ratio = overlap / max(1, len(q_tokens)) if q_tokens else 0.0

            # 3. Numeric/entity preservation
            entity_validation = validate_numeric_entity_overlap(
                question, sentence, context=page_content,
            )
            entity_score = float(entity_validation["score"])

            # 4. Position bonus — prefer earlier sentences in first chunk
            position_bonus = max(0.0, 1.0 - (doc_idx * 0.3) - (sent_idx * 0.03))

            # ── Adaptive scoring based on question intent ─────────────
            s_numbers = _extract_numbers(sentence)
            s_entities = _extract_entity_labels(sentence)
            s_phrases = _extract_key_phrases(sentence)

            if is_numeric_q:
                # For numeric questions, heavily prioritize sentences with numbers
                # Semantic similarity is LESS important for "how many" questions
                combined = (
                    (0.25 * sem_score)
                    + (0.25 * overlap_ratio)
                    + (0.30 * entity_score)
                    + (0.05 * position_bonus)
                )
                # Large bonus for sentences containing any numbers
                if s_numbers:
                    combined += 0.15
                # Extra bonus for sentences with data patterns (e.g. "Entitlement: 12")
                if re.search(r"(?:entitlement|entitled|maximum|minimum|limit).*\d", sentence, re.IGNORECASE):
                    combined += 0.15
                # Penalize sentences with NO numbers for numeric questions
                if not s_numbers:
                    combined -= 0.15
            elif is_action_q:
                # For action questions, prioritize phrase matching
                combined = (
                    (0.30 * sem_score)
                    + (0.30 * overlap_ratio)
                    + (0.20 * entity_score)
                    + (0.05 * position_bonus)
                )
            else:
                # Default balanced scoring
                combined = (
                    (0.35 * sem_score)
                    + (0.25 * overlap_ratio)
                    + (0.25 * entity_score)
                    + (0.05 * position_bonus)
                )

            # ── Universal bonuses ──────────────────────────────────────

            # Bonus: exact number match from question
            if q_numbers and q_numbers & s_numbers:
                combined += 0.10

            # Bonus: entity label preservation
            entity_overlap = q_entities & s_entities
            if q_entities and entity_overlap:
                combined += 0.05 * min(len(entity_overlap), 3)

            # Bonus: key phrase matching (strong signal for factual questions)
            phrase_overlap = q_phrases & s_phrases
            if phrase_overlap:
                combined += 0.12 * min(len(phrase_overlap), 2)

            # Penalty: truncated sentences
            if is_truncated_sentence(sentence):
                combined -= 0.20

            # Penalty: metadata-heavy or boilerplate sentences
            if sentence.lower().startswith(("document ", "page ", "section", "content:")):
                combined -= 0.15

            all_candidates.append({
                "sentence": sentence,
                "semantic_score": round(sem_score, 4),
                "overlap_ratio": round(overlap_ratio, 4),
                "entity_score": round(entity_score, 4),
                "combined_score": round(combined, 4),
                "doc_index": doc_idx,
                "sent_index": sent_idx,
            })

    if not all_candidates:
        return []

    # Sort by combined score descending, then by shorter sentence (more precise)
    all_candidates.sort(
        key=lambda c: (-c["combined_score"], len(c["sentence"])),
    )

    log_event(
        "SENTENCE_SELECTION_RANKING",
        question=question[:200],
        top_candidates=[
            {
                "sentence": c["sentence"][:150],
                "combined_score": c["combined_score"],
                "semantic_score": c["semantic_score"],
            }
            for c in all_candidates[:5]
        ],
    )

    selected = []
    seen = set()
    for candidate in all_candidates:
        sentence = candidate["sentence"]
        # Avoid selecting a sentence that is a substring of an already selected one
        normalized_key = sentence.lower().strip()
        if normalized_key in seen:
            continue
        # Skip if this is a subset of an already selected (longer) sentence
        is_subset = any(normalized_key in s for s in seen)
        is_superset = any(s in normalized_key for s in seen)
        if is_subset:
            continue
        if is_superset:
            # Replace the shorter one with this longer (more complete) one
            seen = {s for s in seen if s not in normalized_key}
            selected = [s for s in selected if s.lower().strip() not in normalized_key]
        seen.add(normalized_key)
        selected.append(sentence)
        if len(selected) >= top_k:
            break

    return selected


# ── Truncation detection and repair ───────────────────────────────────

def is_truncated_sentence(text: str) -> bool:
    """Detect if text ends mid-sentence (truncated).

    A sentence is considered truncated if:
    1. It does not end with terminal punctuation (.!?:;)
    2. AND it ends with a function word (preposition, article, conjunction)
       OR it has fewer than 3 words after the last punctuation mark.
    """
    cleaned = _normalized_text(text)
    if not cleaned:
        return False

    # If it ends with proper punctuation, it's complete
    if _TERMINAL_PUNCT_RE.search(cleaned):
        return False

    # Ends with a function word → definitely truncated
    if _TRAILING_INCOMPLETE_RE.search(cleaned):
        return True

    # Short text without punctuation is likely truncated
    words = cleaned.split()
    if len(words) >= 3 and not any(c in cleaned for c in ".!?"):
        return True

    return False


def complete_truncated_answer(
    truncated_answer: str,
    context: str,
) -> str:
    """Attempt to find the full sentence in context when answer is truncated.

    Searches for the truncated text as a prefix within context sentences
    and returns the complete sentence if found.
    """
    cleaned_answer = _normalized_text(truncated_answer)
    if not cleaned_answer:
        return truncated_answer

    cleaned_context = _normalized_text(context)
    if not cleaned_context:
        return truncated_answer

    # Try to find the truncated text in context and extend to sentence boundary
    answer_lower = cleaned_answer.lower()
    context_lower = cleaned_context.lower()

    pos = context_lower.find(answer_lower)
    if pos < 0:
        # Try partial match (first 80% of answer)
        partial_len = max(20, int(len(answer_lower) * 0.8))
        partial = answer_lower[:partial_len]
        pos = context_lower.find(partial)

    if pos < 0:
        return truncated_answer

    # Extend from pos to the next sentence-ending punctuation
    remaining = cleaned_context[pos:]
    end_match = re.search(r"[.!?](?:\s|$)", remaining)
    if end_match:
        complete = remaining[:end_match.end()].strip()
        if len(complete) > len(cleaned_answer) and len(complete) < len(cleaned_answer) * 3:
            log_event(
                "TRUNCATION_REPAIR",
                original=cleaned_answer[:200],
                repaired=complete[:200],
            )
            return complete

    return truncated_answer


def validate_answer_completeness(
    question: str,
    answer: str,
    context: str,
    documents,
) -> str:
    """Final validation gate: check answer for truncation and entity loss.

    If truncated, attempt repair from context.
    If key entities from question are missing from answer, attempt
    to find a better sentence from the documents.

    Returns the validated (possibly repaired) answer.
    """
    if not answer or not answer.strip():
        return answer

    # 1. Truncation repair
    if is_truncated_sentence(answer):
        repaired = complete_truncated_answer(answer, context)
        if repaired != answer:
            answer = repaired

    # 2. Entity validation — warn but don't replace
    # (replacement is handled by the extractive-first flow)
    q_entities = _extract_entity_labels(question)
    a_entities = _extract_entity_labels(answer)
    missing_entities = q_entities - a_entities
    if missing_entities:
        log_event(
            "ANSWER_ENTITY_WARNING",
            question=question[:200],
            answer=answer[:200],
            missing_entities=list(missing_entities),
        )

    return answer

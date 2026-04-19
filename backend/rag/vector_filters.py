import json
import logging

from backend.config import config

from .logging_utils import log_event
from .vector_runtime import _timed_similarity_search_with_score

logger = logging.getLogger(__name__)


class FilteredVectorQueryError(RuntimeError):
    pass


class StrictFilterEnforcementError(RuntimeError):
    """
    Raised when a strict (my-document) search fails its filter.
    We MUST NOT fall back to global search in this case.
    """
    pass


def is_vector_id_lookup_error(exc: Exception) -> bool:
    return "error finding id" in str(exc).lower()


def _matches_filter_condition(metadata_value, expected_value) -> bool:
    if isinstance(expected_value, dict):
        for operator, operand in expected_value.items():
            if operator == "$eq":
                if metadata_value != operand:
                    return False
                continue
            return False
        return True
    return metadata_value == expected_value


def _metadata_matches_filter(metadata: dict, filter_payload) -> bool:
    if not filter_payload:
        return True
    if not isinstance(filter_payload, dict):
        return False

    for key, value in filter_payload.items():
        if key == "$or":
            return any(_metadata_matches_filter(metadata, item) for item in value or [])
        if key == "$and":
            return all(_metadata_matches_filter(metadata, item) for item in value or [])
        if key.startswith("$"):
            return False
        if not _matches_filter_condition(metadata.get(key), value):
            return False

    return True


def _filter_similarity_results(candidates, filter_payload):
    if not filter_payload:
        return list(candidates or [])
    return [
        (document, score)
        for document, score in candidates or []
        if _metadata_matches_filter(document.metadata or {}, filter_payload)
    ]


def _dedupe_filter_clauses(clauses):
    unique_clauses = []
    seen_clauses = set()

    for clause in clauses or []:
        if not clause:
            continue
        encoded_clause = json.dumps(clause, sort_keys=True, separators=(",", ":"), default=str)
        if encoded_clause in seen_clauses:
            continue
        seen_clauses.add(encoded_clause)
        unique_clauses.append(clause)

    return unique_clauses


def extract_filter_keys(filter_payload) -> list[str]:
    keys = set()

    def visit(value):
        if isinstance(value, dict):
            for key, nested in value.items():
                if key in {"must", "should", "must_not", "$and", "$or"}:
                    visit(nested)
                    continue
                if key == "key" and isinstance(nested, str):
                    keys.add(str(nested))
                    continue
                if key == "match":
                    visit(nested)
                    continue
                if isinstance(key, str) and not key.startswith("$"):
                    keys.add(key)
                visit(nested)
        elif isinstance(value, list):
            for item in value:
                visit(item)

    visit(filter_payload)
    return sorted(keys)


def extract_filter_types(filter_payload) -> dict[str, list[str]]:
    field_types = {}

    def visit(value):
        if isinstance(value, dict):
            if "key" in value and "match" in value and isinstance(value["match"], dict):
                key_name = str(value["key"])
                raw_value = value["match"].get("value")
                field_types.setdefault(key_name, set()).add(type(raw_value).__name__)
                return
            for key, nested in value.items():
                if key in {"must", "should", "must_not", "$and", "$or", "match"}:
                    visit(nested)
                    continue
                if isinstance(key, str) and not key.startswith("$"):
                    if key == "key":
                        continue
                    if not isinstance(nested, (dict, list)):
                        field_types.setdefault(key, set()).add(type(nested).__name__)
                visit(nested)
        elif isinstance(value, list):
            for item in value:
                visit(item)

    visit(filter_payload)
    return {key: sorted(value_types) for key, value_types in field_types.items()}


def similarity_search_with_optional_filter(
    vector_db,
    question: str,
    *,
    k: int,
    filter_payload=None,
    strict: bool = False,
    allow_unfiltered: bool = False,
):
    """
    Run a vector similarity search.

    STRICT MODE (strict=True, used for scope='my-document'):
    - filter_payload MUST be provided; raises StrictFilterEnforcementError if missing or failing.
    - NEVER falls back to global search. Prevents returning wrong documents.

    NORMAL MODE (strict=False):
    - filter_payload MUST be provided; returns [] if missing or failing.
    - NEVER runs unfiltered global search (prevents cross-document/cross-tenant leakage).
    """
    import logging
    _log = logging.getLogger(__name__)

    if not filter_payload:
        if strict:
            # In strict mode, we MUST have a filter
            raise StrictFilterEnforcementError(
                "Strict mode requires a filter but none was provided"
            )
        if allow_unfiltered:
            results = _timed_similarity_search_with_score(
                vector_db,
                question,
                k=k,
                filter_payload=None,
                allow_unfiltered=True,
            )
            log_event(
                "FILTER_STATUS",
                status="fallback_unfiltered",
                requested_k=k,
                strict=strict,
                fallback_triggered=True,
                result_count=len(results or []),
            )
            return results
        # FIX: Do NOT run an unfiltered global search — return empty.
        # An absent filter means no isolation context was built; surfacing all documents is wrong.
        _log.error(
            "[FILTER_MISSING] similarity_search called with no filter_payload in non-strict mode "
            "— returning empty to prevent cross-tenant leakage. question=%s", question[:200]
        )
        log_event(
            "FILTER_STATUS",
            status="aborted_no_filter",
            requested_k=k,
            detail="filter_payload is None in non-strict mode — refusing global unfiltered search",
            strict=strict,
        )
        return []

    filter_keys = extract_filter_keys(filter_payload)
    filter_types = extract_filter_types(filter_payload)

    try:
        results = _timed_similarity_search_with_score(
            vector_db,
            question,
            k=k,
            filter_payload=filter_payload,
            allow_unfiltered=allow_unfiltered,
        )
        log_event(
            "FILTER_STATUS",
            status="success",
            requested_k=k,
            filter_payload=filter_payload,
            filter_keys=filter_keys,
            filter_types=filter_types,
            result_count=len(results or []),
            strict=strict,
        )
        return results

    except Exception as exc:
        # NOTE: We do NOT set config.VECTOR_FILTERS_BROKEN here.
        # That permanent process-wide flag is managed per-request in retrieval_vector_search.py.
        failure_detail = str(exc)

        log_event(
            "FILTER_STATUS",
            status="failed",
            requested_k=k,
            detail=failure_detail,
            filter_payload=filter_payload,
            filter_keys=filter_keys,
            filter_types=filter_types,
            strict=strict,
        )

        if strict:
            # CRITICAL: Do NOT fall back. Raise to prevent wrong-document retrieval.
            raise StrictFilterEnforcementError(
                f"Filter failed in strict mode (scope=my-document): {failure_detail}"
            ) from exc

        # Non-strict: log and return empty — do NOT run unfiltered global search
        log_event(
            "FILTER_STATUS",
            status="raising_for_fallback",
            requested_k=k,
            detail=failure_detail,
            filter_payload=filter_payload,
            filter_keys=filter_keys,
        )
        raise FilteredVectorQueryError(failure_detail) from exc

import json

from backend.config import config

from .logging_utils import log_event
from .vector_runtime import _timed_similarity_search_with_score


class FilteredVectorQueryError(RuntimeError):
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


def _coerce_filter_scalar(field_name: str, value, metadata_types: dict[str, list[str]]):
    expected_types = set(metadata_types.get(str(field_name or "").strip(), []))
    normalized_value = value.strip() if isinstance(value, str) else value

    if not expected_types:
        return normalized_value
    if "bool" in expected_types and not isinstance(normalized_value, bool):
        lowered = str(normalized_value).strip().lower()
        if lowered in {"true", "1", "yes", "on"}:
            return True
        if lowered in {"false", "0", "no", "off"}:
            return False
    if "int" in expected_types and "str" not in expected_types:
        try:
            return int(str(normalized_value).strip())
        except (TypeError, ValueError, AttributeError):
            pass
    if "float" in expected_types and not {"str", "int"} & expected_types:
        try:
            return float(str(normalized_value).strip())
        except (TypeError, ValueError, AttributeError):
            pass
    if "str" in expected_types and not isinstance(normalized_value, str):
        return str(normalized_value).strip()
    return normalized_value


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


def _correct_filter_payload_types(filter_payload, metadata_types: dict[str, list[str]] | None = None):
    if not isinstance(filter_payload, dict):
        return filter_payload

    from .vector_snapshots import get_vector_metadata_types_snapshot

    resolved_metadata_types = metadata_types or get_vector_metadata_types_snapshot()

    def visit(value, *, field_name: str = ""):
        if isinstance(value, dict):
            corrected = {}
            for key, nested_value in value.items():
                if key in {"$and", "$or"}:
                    clauses = []
                    for item in nested_value or []:
                        corrected_item = visit(item)
                        if not corrected_item:
                            continue
                        if isinstance(corrected_item, dict) and key in corrected_item and len(corrected_item) == 1:
                            clauses.extend(corrected_item.get(key) or [])
                        else:
                            clauses.append(corrected_item)
                    deduped_clauses = _dedupe_filter_clauses(clauses)
                    if not deduped_clauses:
                        continue
                    if len(deduped_clauses) == 1 and isinstance(deduped_clauses[0], dict):
                        corrected.update(deduped_clauses[0])
                    else:
                        corrected[key] = deduped_clauses
                    continue

                corrected_nested = visit(nested_value, field_name=field_name if key.startswith("$") else key)
                if corrected_nested in (None, {}, []):
                    continue
                corrected[key] = corrected_nested
            return corrected

        if isinstance(value, list):
            return [item for item in (visit(item, field_name=field_name) for item in value) if item not in (None, {}, [])]

        return _coerce_filter_scalar(field_name, value, resolved_metadata_types)

    corrected_payload = visit(filter_payload)
    return corrected_payload or None


def similarity_search_with_optional_filter(vector_db, question: str, *, k: int, filter_payload=None):
    if not filter_payload:
        return _timed_similarity_search_with_score(vector_db, question, k=k)

    from .vector_snapshots import get_vector_metadata_types_snapshot

    metadata_types = get_vector_metadata_types_snapshot()
    try:
        results = _timed_similarity_search_with_score(vector_db, question, k=k, filter_payload=filter_payload)
        log_event(
            "FILTER_STATUS",
            status="success",
            requested_k=k,
            filter_payload=filter_payload,
            filter_keys=extract_filter_keys(filter_payload),
            filter_types=extract_filter_types(filter_payload),
            result_count=len(results or []),
        )
        return results
    except Exception as exc:
        config.VECTOR_FILTERS_BROKEN = True
        corrected_filter_payload = _correct_filter_payload_types(filter_payload, metadata_types=metadata_types)
        retry_filter_payload = corrected_filter_payload
        if retry_filter_payload == filter_payload:
            retry_filter_payload = None
        failure_detail = str(exc)
        log_event(
            "FILTER_STATUS",
            status="failed",
            requested_k=k,
            detail=failure_detail,
            filter_payload=filter_payload,
            corrected_filter_payload=corrected_filter_payload,
            filter_keys=extract_filter_keys(filter_payload),
            filter_types=extract_filter_types(filter_payload),
        )

        if retry_filter_payload:
            try:
                results = _timed_similarity_search_with_score(vector_db, question, k=k, filter_payload=retry_filter_payload)
                log_event(
                    "FILTER_STATUS",
                    status="retried",
                    requested_k=k,
                    detail=str(exc),
                    filter_payload=filter_payload,
                    corrected_filter_payload=retry_filter_payload,
                    filter_keys=extract_filter_keys(retry_filter_payload),
                    filter_types=extract_filter_types(retry_filter_payload),
                    result_count=len(results or []),
                )
                return results
            except Exception as retry_exc:
                failure_detail = str(retry_exc)
                log_event(
                    "FILTER_STATUS",
                    status="failed",
                    requested_k=k,
                    detail=failure_detail,
                    previous_error=str(exc),
                    filter_payload=filter_payload,
                    corrected_filter_payload=retry_filter_payload,
                    filter_keys=extract_filter_keys(retry_filter_payload),
                    filter_types=extract_filter_types(retry_filter_payload),
                )

        try:
            results = _timed_similarity_search_with_score(vector_db, question, k=k, filter_payload=None)
            log_event(
                "FILTER_STATUS",
                status="retried",
                requested_k=k,
                detail=failure_detail,
                filter_payload=filter_payload,
                corrected_filter_payload=corrected_filter_payload,
                filter_keys=extract_filter_keys(filter_payload),
                filter_types=extract_filter_types(filter_payload),
                retry_mode="unfiltered",
                result_count=len(results or []),
            )
            return results
        except Exception as unfiltered_exc:
            log_event(
                "FILTER_STATUS",
                status="failed",
                requested_k=k,
                detail=str(unfiltered_exc),
                previous_error=failure_detail,
                filter_payload=filter_payload,
                corrected_filter_payload=corrected_filter_payload,
                filter_keys=extract_filter_keys(filter_payload),
                filter_types=extract_filter_types(filter_payload),
                retry_mode="unfiltered",
            )
            raise FilteredVectorQueryError(str(unfiltered_exc))


def extract_filter_keys(filter_payload) -> list[str]:
    keys = set()

    def visit(value):
        if isinstance(value, dict):
            for key, nested in value.items():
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

    def add_type(key: str, value):
        if isinstance(value, dict):
            visit(value)
            return
        if isinstance(value, list):
            for item in value:
                visit(item)
            return
        field_types.setdefault(key, set()).add(type(value).__name__)

    def visit(value):
        if isinstance(value, dict):
            for key, nested in value.items():
                if isinstance(key, str) and not key.startswith("$"):
                    add_type(key, nested)
                else:
                    visit(nested)
        elif isinstance(value, list):
            for item in value:
                visit(item)

    visit(filter_payload)
    return {key: sorted(value_types) for key, value_types in field_types.items()}

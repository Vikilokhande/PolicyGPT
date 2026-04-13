import hashlib

from .normalization import (
    infer_access_from_source,
    normalize_access,
    normalize_document_id,
    normalize_document_type,
    normalize_optional_int,
    normalize_scope,
    normalize_storage_backend,
    source_name,
)


def _normalized_page_index(metadata: dict) -> int:
    page_value = metadata.get("page")
    if isinstance(page_value, int) and page_value >= 0:
        return page_value

    page_number = metadata.get("page_number")
    if isinstance(page_number, int) and page_number > 0:
        return page_number - 1

    return 0


def _normalize_level(value) -> str:
    normalized = str(value or "").strip().lower()
    if normalized in {"document", "section", "paragraph"}:
        return normalized
    return "paragraph"


def _stable_section_id(metadata: dict) -> str:
    document_id = normalize_document_id(metadata.get("document_id")) or "unknown-document"
    page_index = _normalized_page_index(metadata)
    section_title = str(
        metadata.get("section_title")
        or metadata.get("section")
        or metadata.get("heading")
        or metadata.get("source_name")
        or metadata.get("source")
        or f"page-{page_index + 1}"
    ).strip()
    digest = hashlib.sha1(
        f"{document_id}|{page_index}|{section_title}".encode("utf-8")
    ).hexdigest()[:12]
    return f"{document_id}:section:{digest}"


def _stable_chunk_id(page_content: str, metadata: dict) -> str:
    document_id = normalize_document_id(metadata.get("document_id")) or "unknown-document"
    source_value = str(
        metadata.get("source_name")
        or metadata.get("source")
        or metadata.get("filename")
        or ""
    ).strip()
    page_index = _normalized_page_index(metadata)
    content_preview = " ".join(str(page_content or "").split())[:240]
    digest = hashlib.sha1(
        f"{document_id}|{page_index}|{source_value}|{content_preview}".encode("utf-8")
    ).hexdigest()[:16]
    return f"{document_id}:{page_index}:{digest}"


def _normalize_chunk_common(document, *, assign_chunk_id: bool) -> None:
    metadata = document.metadata
    page_index = _normalized_page_index(metadata)
    metadata["page"] = page_index
    metadata["page_number"] = page_index + 1
    metadata["source_name"] = metadata.get("source_name") or source_name(metadata.get("source", ""))
    metadata["document_id"] = normalize_document_id(metadata.get("document_id"))
    metadata["level"] = _normalize_level(metadata.get("level"))
    metadata["section_id"] = str(metadata.get("section_id") or _stable_section_id(metadata)).strip()
    metadata["parent_section"] = str(metadata.get("parent_section") or "").strip()

    if metadata["level"] == "paragraph" and not metadata["parent_section"]:
        metadata["parent_section"] = metadata["section_id"]
    elif metadata["level"] != "paragraph":
        metadata["parent_section"] = metadata["parent_section"]

    if assign_chunk_id:
        metadata["chunk_id"] = str(
            metadata.get("chunk_id") or _stable_chunk_id(document.page_content or "", metadata)
        ).strip()
    elif metadata.get("chunk_id") is not None:
        metadata["chunk_id"] = str(metadata.get("chunk_id") or "").strip()

    deleted_value = metadata.get("is_deleted")
    metadata["is_deleted"] = str(deleted_value or "").strip().lower() in {"1", "true", "yes"}


def user_metadata_matches(chunk, user_id: str = "") -> bool:
    normalized_user_id = normalize_document_id(user_id)

    if not normalized_user_id:
        return False

    requested_user_id = normalize_optional_int(normalized_user_id)
    chunk_user_id = normalize_optional_int(chunk.metadata.get("user_id"))
    chunk_uploaded_by = normalize_optional_int(chunk.metadata.get("uploaded_by"))

    if requested_user_id is not None:
        return requested_user_id in {chunk_user_id, chunk_uploaded_by}

    chunk_user_value = normalize_document_id(chunk.metadata.get("user_id"))
    chunk_uploaded_value = normalize_document_id(chunk.metadata.get("uploaded_by"))
    return normalized_user_id in {chunk_user_value, chunk_uploaded_value}


def combine_filters(*filters):
    clauses = [item for item in filters if item]

    if not clauses:
        return None

    if len(clauses) == 1:
        return clauses[0]

    return {"$and": clauses}


def chunk_owner_id(chunk) -> str:
    return normalize_document_id(chunk.metadata.get("uploaded_by") or chunk.metadata.get("user_id"))


def company_visibility_reason(chunk) -> str:
    raw_scope = normalize_document_type(chunk.metadata.get("document_scope"))
    raw_document_type = normalize_document_type(chunk.metadata.get("document_type"))
    storage_backend = normalize_storage_backend(chunk.metadata.get("storage_backend"))
    owner_id = chunk_owner_id(chunk)

    if raw_scope in {"policy", "company"}:
        return raw_scope

    if raw_document_type in {"policy", "company"}:
        return f"document_type:{raw_document_type}"

    if storage_backend == "supabase" and not owner_id:
        return "supabase-embedded"

    return ""


def is_company_visible_chunk(chunk) -> bool:
    return bool(company_visibility_reason(chunk))


def annotate_documents(documents):
    for document in documents:
        source = document.metadata.get("source", "")
        document.metadata["source_name"] = document.metadata.get("source_name") or source_name(source)
        document.metadata["access"] = normalize_access(
            document.metadata.get("access") or infer_access_from_source(source)
        )
        document.metadata["filename"] = (
            document.metadata.get("filename")
            or document.metadata.get("document_filename")
            or source
        )
        document.metadata["document_id"] = normalize_document_id(document.metadata.get("document_id"))
        document.metadata["document_filename"] = document.metadata.get("document_filename") or source
        document.metadata["user_id"] = normalize_document_id(document.metadata.get("user_id"))
        document.metadata["uploaded_by"] = normalize_document_id(
            document.metadata.get("uploaded_by") or document.metadata.get("user_id")
        )
        document.metadata["document_scope"] = normalize_scope(document.metadata.get("document_scope"))
        normalized_document_type = normalize_document_type(document.metadata.get("document_type"))
        document.metadata["document_type"] = normalized_document_type or document.metadata["document_scope"]
        _normalize_chunk_common(document, assign_chunk_id=False)
    return documents


def add_access_metadata(chunks):
    for chunk in chunks:
        source = chunk.metadata.get("source", "")
        chunk.metadata["source_name"] = chunk.metadata.get("source_name") or source_name(source)
        chunk.metadata["access"] = normalize_access(
            chunk.metadata.get("access") or infer_access_from_source(source)
        )
        chunk.metadata["filename"] = (
            chunk.metadata.get("filename")
            or chunk.metadata.get("document_filename")
            or source
        )
        chunk.metadata["document_id"] = normalize_document_id(chunk.metadata.get("document_id"))
        chunk.metadata["document_filename"] = chunk.metadata.get("document_filename") or source
        chunk.metadata["user_id"] = normalize_document_id(chunk.metadata.get("user_id"))
        chunk.metadata["uploaded_by"] = normalize_document_id(
            chunk.metadata.get("uploaded_by") or chunk.metadata.get("user_id")
        )
        chunk.metadata["document_scope"] = normalize_scope(chunk.metadata.get("document_scope"))
        normalized_document_type = normalize_document_type(chunk.metadata.get("document_type"))
        chunk.metadata["document_type"] = normalized_document_type or chunk.metadata["document_scope"]
        _normalize_chunk_common(chunk, assign_chunk_id=True)
    return chunks

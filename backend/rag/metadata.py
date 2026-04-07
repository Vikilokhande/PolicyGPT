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
    return chunks

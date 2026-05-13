from collections import defaultdict
from functools import lru_cache

from langchain_core.documents import Document as LangChainDocument

from . import config
from .filters import matches_chunk_scope
from .logging_utils import logger, log_event
from .metadata import annotate_documents
from .normalization import candidate_sort_key, normalize_document_id
from .ranking import merge_snapshot_documents
from .scoring import document_group_key
from .vector_runtime import (
    get_retrieval_vector_db,
    is_active_document_id,
    vector_collection_count,
)


@lru_cache(maxsize=1)
def get_vector_documents_snapshot():
    vector_db = get_retrieval_vector_db()
    collection_count = vector_collection_count(vector_db)
    documents = []
    if collection_count <= 0:
        return tuple()

    offset = None
    while True:
        try:
            points, next_offset = vector_db.scroll(
                collection_name=config.VECTOR_COLLECTION_NAME,
                limit=config.VECTOR_SNAPSHOT_PAGE_SIZE,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            records = {
                "documents": [p.payload.get("text", "") for p in points],
                "metadatas": [p.payload for p in points]
            }
        except TimeoutError:
            log_event("vector_snapshot_timeout", offset=offset, collection_count=collection_count)
            break
        except Exception as e:
            logger.warning(f"Qdrant operation failed: {str(e)}")
            break

        raw_documents = records.get("documents", []) or []
        raw_metadatas = records.get("metadatas", []) or []
        for page_content, metadata in zip(raw_documents, raw_metadatas):
            if not page_content or not metadata:
                continue
            documents.append(LangChainDocument(page_content=page_content, metadata=dict(metadata)))

        if not raw_documents:
            break
        if next_offset is None or next_offset == offset:
            break
        offset = next_offset

    active_documents = [
        document
        for document in annotate_documents(documents)
        if is_active_document_id(document.metadata.get("document_id"))
    ]
    return tuple(sorted(active_documents, key=candidate_sort_key))


@lru_cache(maxsize=1)
def get_vector_hierarchy_index():
    vector_db = get_retrieval_vector_db()
    collection_count = vector_collection_count(vector_db)
    document_chunk_index = defaultdict(set)
    document_section_index = defaultdict(set)

    if collection_count <= 0:
        return {"document_chunks": {}, "document_sections": {}}

    offset = None
    while True:
        try:
            points, next_offset = vector_db.scroll(
                collection_name=config.VECTOR_COLLECTION_NAME,
                limit=config.VECTOR_SNAPSHOT_PAGE_SIZE,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            records = {
                "ids": [p.id for p in points],
                "metadatas": [p.payload for p in points]
            }
        except Exception as e:
            logger.warning(f"Qdrant operation failed: {str(e)}")
            break

        record_ids = records.get("ids", []) or []
        record_metadatas = records.get("metadatas", []) or []
        for record_id, metadata in zip(record_ids, record_metadatas):
            if not metadata:
                continue
            document_id = normalize_document_id(metadata.get("document_id"))
            if not document_id or not is_active_document_id(document_id):
                continue
            level = str(metadata.get("level") or "paragraph").strip().lower()
            section_id = str(metadata.get("section_id") or "").strip()
            if level == "paragraph":
                document_chunk_index[document_id].add(str(record_id))
            if level == "section" and section_id:
                document_section_index[document_id].add(section_id)
        if not record_metadatas or next_offset is None or next_offset == offset:
            break
        offset = next_offset

    return {
        "document_chunks": {document_id: tuple(sorted(chunk_ids)) for document_id, chunk_ids in document_chunk_index.items()},
        "document_sections": {document_id: tuple(sorted(section_ids)) for document_id, section_ids in document_section_index.items()},
    }


def get_document_chunk_index():
    return dict(get_vector_hierarchy_index()["document_chunks"])


def get_document_section_index():
    return dict(get_vector_hierarchy_index()["document_sections"])


@lru_cache(maxsize=1)
def get_vector_metadata_keys_snapshot():
    try:
        vector_db = get_retrieval_vector_db()
        points, _ = vector_db.scroll(
            collection_name=config.VECTOR_COLLECTION_NAME,
            limit=25,
            with_payload=True
        )
        records = {"metadatas": [p.payload for p in points]}
    except Exception as e:
        logger.warning(f"Qdrant operation failed: {str(e)}")
        return tuple()

    keys = {
        str(key)
        for metadata in records.get("metadatas", []) or []
        if metadata
        for key in metadata.keys()
    }
    return tuple(sorted(keys))


@lru_cache(maxsize=1)
def get_vector_metadata_types_snapshot():
    try:
        vector_db = get_retrieval_vector_db()
        points, _ = vector_db.scroll(
            collection_name=config.VECTOR_COLLECTION_NAME,
            limit=100,
            with_payload=True
        )
        records = {"metadatas": [p.payload for p in points]}
    except Exception as e:
        logger.warning(f"Qdrant operation failed: {str(e)}")
        return {}

    field_types = {}
    for metadata in records.get("metadatas", []) or []:
        if not metadata:
            continue
        for key, value in metadata.items():
            field_types.setdefault(str(key), set()).add(type(value).__name__)

    return {key: sorted(value_types) for key, value_types in field_types.items()}


def accessible_snapshot_documents(tenant_id: str, scope: str, document_id: str = "", user_id: str = ""):
    return [
        chunk
        for chunk in get_vector_documents_snapshot()
        if matches_chunk_scope(chunk, tenant_id, scope, document_id, user_id)
    ]


def safe_default_documents(tenant_id: str, scope: str, document_id: str = "", user_id: str = ""):
    accessible_documents = accessible_snapshot_documents(tenant_id, scope, document_id, user_id)
    deduped_accessible_documents = merge_snapshot_documents(accessible_documents)
    if deduped_accessible_documents:
        grouped_documents = {}
        for document in deduped_accessible_documents:
            grouped_documents.setdefault(document_group_key(document), []).append(document)

        selected_documents = []
        for group in grouped_documents.values():
            selected_documents.extend(group[:1])
            if len(selected_documents) >= config.TOP_K_RESULTS:
                break
        return selected_documents[:config.TOP_K_RESULTS]

    return merge_snapshot_documents(list(get_vector_documents_snapshot()))[:config.TOP_K_RESULTS]


def filter_vector_results(candidates, tenant_id: str, scope: str, document_id: str = "", user_id: str = ""):
    return [
        (document, score)
        for document, score in candidates
        if is_active_document_id(document.metadata.get("document_id"))
        and matches_chunk_scope(document, tenant_id, scope, document_id, user_id)
    ]

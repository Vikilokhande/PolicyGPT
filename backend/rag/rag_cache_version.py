from . import config
from .cache_utils import clear_answer_cache
from .chunking import get_policy_chunks
from .query_processing import build_query_profile
from .vector_store import (
    get_active_document_ids_snapshot,
    get_retrieval_vector_db,
    get_vector_db,
    get_vector_documents_snapshot,
    get_vector_hierarchy_index,
    get_vector_metadata_keys_snapshot,
    get_vector_metadata_types_snapshot,
    invalidate_vector_info_cache,
)
from backend.services.document_runtime_cache import invalidate_document_runtime_cache


def bump_vector_cache_version():
    from .rag_retrieval_flow import _retrieve_documents_cached

    config.VECTOR_CACHE_VERSION += 1
    config.VECTOR_SYNC_VALIDATED = False
    config.VECTOR_FILTERS_BROKEN = False
    clear_answer_cache()
    invalidate_document_runtime_cache()
    invalidate_vector_info_cache()
    build_query_profile.cache_clear()
    _retrieve_documents_cached.cache_clear()
    get_policy_chunks.cache_clear()
    get_vector_db.cache_clear()
    get_retrieval_vector_db.cache_clear()
    get_vector_documents_snapshot.cache_clear()
    get_active_document_ids_snapshot.cache_clear()
    get_vector_hierarchy_index.cache_clear()
    get_vector_metadata_keys_snapshot.cache_clear()
    get_vector_metadata_types_snapshot.cache_clear()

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


def _clear_cache_if_supported(cache_target):
    cache_clear = getattr(cache_target, "cache_clear", None)
    if callable(cache_clear):
        cache_clear()
        return

    clear = getattr(cache_target, "clear", None)
    if callable(clear):
        clear()


def bump_vector_cache_version():
    from .rag_retrieval_flow import _retrieve_documents_cached

    config.VECTOR_CACHE_VERSION += 1
    config.VECTOR_SYNC_VALIDATED = False
    config.VECTOR_FILTERS_BROKEN = False
    clear_answer_cache()
    invalidate_document_runtime_cache()
    invalidate_vector_info_cache()
    _clear_cache_if_supported(build_query_profile)
    _clear_cache_if_supported(_retrieve_documents_cached)
    _clear_cache_if_supported(get_policy_chunks)
    _clear_cache_if_supported(get_vector_db)
    _clear_cache_if_supported(get_retrieval_vector_db)
    _clear_cache_if_supported(get_vector_documents_snapshot)
    _clear_cache_if_supported(get_active_document_ids_snapshot)
    _clear_cache_if_supported(get_vector_hierarchy_index)
    _clear_cache_if_supported(get_vector_metadata_keys_snapshot)
    _clear_cache_if_supported(get_vector_metadata_types_snapshot)

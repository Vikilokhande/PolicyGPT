import unittest
from unittest.mock import patch

from backend.rag import rag_cache_version


class _CacheClearStub:
    def __init__(self):
        self.calls = 0

    def cache_clear(self):
        self.calls += 1


class _ClearStub:
    def __init__(self):
        self.calls = 0

    def clear(self):
        self.calls += 1


class RagCacheVersionTests(unittest.TestCase):
    def test_clear_cache_if_supported_prefers_cache_clear(self):
        cache_target = _CacheClearStub()

        rag_cache_version._clear_cache_if_supported(cache_target)

        self.assertEqual(cache_target.calls, 1)

    def test_clear_cache_if_supported_falls_back_to_clear(self):
        cache_target = _ClearStub()

        rag_cache_version._clear_cache_if_supported(cache_target)

        self.assertEqual(cache_target.calls, 1)

    def test_bump_vector_cache_version_skips_plain_function_targets(self):
        version_before = rag_cache_version.config.VECTOR_CACHE_VERSION
        sync_validated_before = rag_cache_version.config.VECTOR_SYNC_VALIDATED
        filters_broken_before = rag_cache_version.config.VECTOR_FILTERS_BROKEN

        build_query_profile = _CacheClearStub()
        get_policy_chunks = _CacheClearStub()
        get_vector_db = _CacheClearStub()
        get_retrieval_vector_db = _CacheClearStub()
        get_vector_documents_snapshot = _CacheClearStub()
        get_active_document_ids_snapshot = _CacheClearStub()
        get_vector_hierarchy_index = _CacheClearStub()
        get_vector_metadata_keys_snapshot = _CacheClearStub()
        get_vector_metadata_types_snapshot = _CacheClearStub()

        try:
            with (
                patch.object(rag_cache_version, "clear_answer_cache") as clear_answer_cache,
                patch.object(rag_cache_version, "invalidate_document_runtime_cache") as invalidate_document_runtime_cache,
                patch.object(rag_cache_version, "invalidate_vector_info_cache") as invalidate_vector_info_cache,
                patch.object(rag_cache_version, "build_query_profile", build_query_profile),
                patch.object(rag_cache_version, "get_policy_chunks", get_policy_chunks),
                patch.object(rag_cache_version, "get_vector_db", get_vector_db),
                patch.object(rag_cache_version, "get_retrieval_vector_db", get_retrieval_vector_db),
                patch.object(rag_cache_version, "get_vector_documents_snapshot", get_vector_documents_snapshot),
                patch.object(rag_cache_version, "get_active_document_ids_snapshot", get_active_document_ids_snapshot),
                patch.object(rag_cache_version, "get_vector_hierarchy_index", get_vector_hierarchy_index),
                patch.object(rag_cache_version, "get_vector_metadata_keys_snapshot", get_vector_metadata_keys_snapshot),
                patch.object(rag_cache_version, "get_vector_metadata_types_snapshot", get_vector_metadata_types_snapshot),
                patch("backend.rag.rag_retrieval_flow._retrieve_documents_cached", new=lambda *args, **kwargs: None),
            ):
                rag_cache_version.bump_vector_cache_version()

            self.assertEqual(rag_cache_version.config.VECTOR_CACHE_VERSION, version_before + 1)
            self.assertFalse(rag_cache_version.config.VECTOR_SYNC_VALIDATED)
            self.assertFalse(rag_cache_version.config.VECTOR_FILTERS_BROKEN)
            clear_answer_cache.assert_called_once_with()
            invalidate_document_runtime_cache.assert_called_once_with()
            invalidate_vector_info_cache.assert_called_once_with()
            self.assertEqual(build_query_profile.calls, 1)
            self.assertEqual(get_policy_chunks.calls, 1)
            self.assertEqual(get_vector_db.calls, 1)
            self.assertEqual(get_retrieval_vector_db.calls, 1)
            self.assertEqual(get_vector_documents_snapshot.calls, 1)
            self.assertEqual(get_active_document_ids_snapshot.calls, 1)
            self.assertEqual(get_vector_hierarchy_index.calls, 1)
            self.assertEqual(get_vector_metadata_keys_snapshot.calls, 1)
            self.assertEqual(get_vector_metadata_types_snapshot.calls, 1)
        finally:
            rag_cache_version.config.VECTOR_CACHE_VERSION = version_before
            rag_cache_version.config.VECTOR_SYNC_VALIDATED = sync_validated_before
            rag_cache_version.config.VECTOR_FILTERS_BROKEN = filters_broken_before


if __name__ == "__main__":
    unittest.main()

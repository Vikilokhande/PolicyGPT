import unittest
from unittest.mock import patch

import backend.core.system_runtime as system_runtime


class SystemRuntimeStartupTests(unittest.TestCase):
    def test_warm_runtime_dependencies_runs_sequenced_startup(self):
        order = []

        def marker(name):
            def _record(*args, **kwargs):
                order.append(name)
                if name == "validation":
                    return {
                        "db_ready": True,
                        "vector_ready": True,
                        "embedding_ready": True,
                        "supabase_ready": True,
                        "tables_ready": True,
                        "missing_tables": [],
                        "vector_collection": "documents",
                        "embedding_model": "test-model",
                    }
                if name == "retry":
                    return [1, 2]
                return None

            return _record

        with (
            patch.object(system_runtime, "_STARTUP_COMPLETED", False),
            patch.object(system_runtime, "_STARTUP_STATUS", {}),
            patch.object(system_runtime, "disable_queue_processing", side_effect=marker("disable_queue")),
            patch.object(system_runtime, "ensure_policy_documents_schema", side_effect=marker("schema")),
            patch.object(system_runtime.Base.metadata, "create_all", side_effect=marker("create_all")),
            patch.object(system_runtime, "refresh_document_runtime_cache", side_effect=marker("refresh_cache")),
            patch("backend.rag.qdrant_resilience.get_qdrant_resilience") as get_qdrant_resilience,
            patch.object(system_runtime, "get_vector_db", side_effect=marker("vector_db")),
            patch("backend.rag.vector_store.get_embeddings", side_effect=marker("embeddings")),
            patch.object(system_runtime, "list_pdfs", side_effect=marker("list_pdfs")),
            patch.object(system_runtime, "synchronize_document_services", side_effect=marker("sync")),
            patch.object(system_runtime, "clean_orphan_embeddings", side_effect=marker("orphan_cleanup")),
            patch.object(system_runtime, "retry_failed_indexing_documents", side_effect=marker("retry")),
            patch.object(system_runtime, "start_queue_worker", side_effect=marker("queue_worker")),
            patch.object(system_runtime, "enable_queue_processing", side_effect=marker("queue_enable")),
            patch("backend.rag.vector_store.get_active_document_ids_snapshot", side_effect=marker("active_snapshot")),
            patch("backend.rag.vector_store.get_vector_documents_snapshot", side_effect=marker("vector_snapshot")),
            patch.object(system_runtime, "ensure_bm25_index_loaded", side_effect=marker("bm25")),
            patch.object(system_runtime, "start_background_maintenance_jobs", side_effect=marker("maintenance")),
            patch.object(system_runtime, "validate_system", side_effect=marker("validation")),
            patch.object(system_runtime, "log_event"),
        ):
            get_qdrant_resilience.return_value.initialize_collection.side_effect = marker("qdrant_init")
            status = system_runtime.warm_runtime_dependencies()

        self.assertTrue(status["db_ready"])
        self.assertTrue(status["vector_ready"])
        self.assertTrue(status["embedding_ready"])
        self.assertTrue(status["sync_ready"])
        self.assertTrue(status["queue_worker_ready"])
        self.assertTrue(status["queue_processing_enabled"])
        self.assertEqual(status["queued_document_count"], 2)

        self.assertLess(order.index("schema"), order.index("qdrant_init"))
        self.assertLess(order.index("qdrant_init"), order.index("embeddings"))
        self.assertLess(order.index("embeddings"), order.index("sync"))
        self.assertLess(order.index("sync"), order.index("retry"))
        self.assertLess(order.index("retry"), order.index("queue_worker"))
        self.assertLess(order.index("queue_worker"), order.index("queue_enable"))


if __name__ == "__main__":
    unittest.main()

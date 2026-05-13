import unittest
from types import SimpleNamespace
from unittest.mock import patch


class DummyCountResult:
    def __init__(self, count):
        self.count = count


class DummyVectorDb:
    def __init__(self, count):
        self._count = count

    def count(self, *, collection_name, exact):
        return DummyCountResult(self._count)


class VectorRuntimeSnapshotTests(unittest.TestCase):
    def test_vector_collection_count_uses_direct_client_count(self):
        from backend.rag import vector_runtime

        vector_runtime._VECTOR_INFO_CACHE["value"] = None
        vector_runtime._VECTOR_INFO_CACHE["expires_at"] = 0.0

        count = vector_runtime.vector_collection_count(DummyVectorDb(42))

        self.assertEqual(count, 42)

    def test_vector_documents_snapshot_reads_cursor_pages(self):
        from backend.rag.vector_snapshots import get_vector_documents_snapshot

        point_a = SimpleNamespace(payload={"text": "chunk a", "document_id": "doc-a"})
        point_b = SimpleNamespace(payload={"text": "chunk b", "document_id": "doc-b"})
        dummy_db = SimpleNamespace(
            scroll=lambda **kwargs: (
                ([point_a], "cursor-1")
                if kwargs.get("offset") is None
                else ([point_b], None)
            )
        )

        get_vector_documents_snapshot.cache_clear()
        with patch("backend.rag.vector_snapshots.get_retrieval_vector_db", return_value=dummy_db), patch(
            "backend.rag.vector_snapshots.vector_collection_count", return_value=2
        ), patch("backend.rag.vector_snapshots.annotate_documents", side_effect=lambda docs: docs), patch(
            "backend.rag.vector_snapshots.is_active_document_id", return_value=True
        ):
            documents = get_vector_documents_snapshot()

        self.assertEqual(len(documents), 2)
        self.assertEqual(documents[0].page_content, "chunk a")
        self.assertEqual(documents[1].page_content, "chunk b")


if __name__ == "__main__":
    unittest.main()

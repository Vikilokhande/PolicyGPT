import hashlib
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from backend.core.document_jobs import start_document_embedding_job, start_document_reindex_job


class _FakeSessionContext:
    def __init__(self, document):
        self._document = document

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class DocumentJobsTests(unittest.TestCase):
    def test_start_document_embedding_job_enqueues_durable_upload_job(self):
        captured = {}

        def fake_enqueue(document_id, **kwargs):
            captured["document_id"] = document_id
            captured.update(kwargs)
            return "job-123"

        with (
            patch("backend.core.document_jobs.enqueue_indexing_job", side_effect=fake_enqueue),
            patch("backend.core.document_jobs.start_queue_worker") as start_worker,
        ):
            start_document_embedding_job(
                7,
                user_id=5,
                user_role="management",
                stored_document={"stored_filename": "policy.pdf"},
                tenant_id="tenant-a",
                file_bytes=b"policy-bytes",
                request_id="req-upload",
                source="upload_route",
            )

        self.assertEqual(captured["document_id"], 7)
        self.assertEqual(captured["tenant_id"], "tenant-a")
        self.assertTrue(captured["skip_if_active"])
        self.assertEqual(
            captured["document_hash"],
            hashlib.sha256(b"policy-bytes").hexdigest(),
        )
        self.assertEqual(captured["stored_document"]["request_id"], "req-upload")
        self.assertEqual(captured["stored_document"]["source"], "upload_route")
        self.assertEqual(captured["stored_document"]["operation_type"], "upload")
        self.assertFalse(captured["stored_document"]["force"])
        start_worker.assert_called_once()

    def test_start_document_reindex_job_enqueues_force_flag(self):
        captured = {}
        fake_document = SimpleNamespace(
            id=42,
            filename="policy.pdf",
            tenant_id="tenant-b",
            document_hash="hash-42",
        )

        def fake_enqueue(document_id, **kwargs):
            captured["document_id"] = document_id
            captured.update(kwargs)
            return "job-456"

        with (
            patch("backend.core.document_jobs.SessionLocal", return_value=_FakeSessionContext(fake_document)),
            patch("backend.core.document_jobs.get_document_by_id", return_value=fake_document),
            patch("backend.core.document_jobs.enqueue_indexing_job", side_effect=fake_enqueue),
            patch("backend.core.document_jobs.start_queue_worker") as start_worker,
        ):
            start_document_reindex_job(
                42,
                user_id=9,
                force=True,
                request_id="req-reindex",
                source="manual_reindex",
            )

        self.assertEqual(captured["document_id"], 42)
        self.assertEqual(captured["document_hash"], "hash-42")
        self.assertEqual(captured["tenant_id"], "tenant-b")
        self.assertFalse(captured["skip_if_active"])
        self.assertEqual(captured["stored_document"]["operation_type"], "reindex")
        self.assertTrue(captured["stored_document"]["force"])
        self.assertEqual(captured["stored_document"]["request_id"], "req-reindex")
        start_worker.assert_called_once()


if __name__ == "__main__":
    unittest.main()

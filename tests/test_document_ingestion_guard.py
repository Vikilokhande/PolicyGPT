import unittest
from types import SimpleNamespace
from unittest.mock import patch

from backend.services.document_ingestion_guard import (
    _document_text_fingerprint,
    detect_duplicates,
)


class _FakeQuery:
    def __init__(self, documents):
        self._documents = documents

    def filter(self, *args, **kwargs):
        return self

    def order_by(self, *args, **kwargs):
        return self

    def limit(self, *args, **kwargs):
        return self

    def all(self):
        return list(self._documents)

    def first(self):
        return None


class _FakeSession:
    def __init__(self, documents):
        self._documents = documents

    def query(self, *args, **kwargs):
        return _FakeQuery(self._documents)


class DocumentIngestionGuardTests(unittest.TestCase):
    def test_document_text_fingerprint_prefers_local_file_content(self):
        document = SimpleNamespace(
            local_source_path="C:\\tmp\\stored.pdf",
            original_filename="policy.pdf",
            filename="renamed.pdf",
            document_hash="abc123",
        )

        with patch(
            "backend.services.document_ingestion_guard._extract_text_fingerprint_from_path",
            return_value="leave policy entitlement carry forward",
        ):
            fingerprint = _document_text_fingerprint(document)

        self.assertEqual(fingerprint, "leave policy entitlement carry forward")

    def test_detect_duplicates_uses_stored_document_content_for_semantic_match(self):
        candidate = SimpleNamespace(
            id=42,
            local_source_path="C:\\tmp\\existing.pdf",
            original_filename="Leave Policy.pdf",
            filename="leave_policy_copy.pdf",
            document_hash="existing-hash",
        )
        session = _FakeSession([candidate])

        def fake_similarity(left: str, right: str) -> float:
            if "carry forward up to 10 days" in left and "carry forward up to 10 days" in right:
                return 0.99
            return 0.08

        with (
            patch(
                "backend.services.document_ingestion_guard._extract_text_fingerprint",
                return_value="employees may carry forward up to 10 days of annual leave",
            ),
            patch(
                "backend.services.document_ingestion_guard._extract_text_fingerprint_from_path",
                return_value="employees may carry forward up to 10 days of annual leave",
            ),
            patch(
                "backend.services.document_ingestion_guard.text_similarity",
                side_effect=fake_similarity,
            ),
        ):
            result = detect_duplicates(
                session=session,
                file_bytes=b"%PDF-test%",
                document_hash="incoming-hash",
                tenant_id="default",
                document_type="policy",
                semantic_threshold=0.95,
            )

        self.assertTrue(result.is_duplicate)
        self.assertEqual(result.reason, "semantic_similarity")
        self.assertEqual(result.existing_document_id, 42)
        self.assertGreaterEqual(result.similarity, 0.95)


if __name__ == "__main__":
    unittest.main()

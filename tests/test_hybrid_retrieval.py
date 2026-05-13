import unittest
from types import SimpleNamespace

from backend.rag.context_compression import compress_context_for_question
from backend.rag.hybrid_retrieval import build_retry_queries, fuse_retrieval_candidates, score_bm25_candidates
from backend.rag.reranking import post_retrieval_rank_entries


def _doc(text: str, *, document_id: str, page: int, chunk_id: str, source_name: str = "Leave Policy"):
    return SimpleNamespace(
        page_content=text,
        metadata={
            "document_id": document_id,
            "page": page,
            "chunk_id": chunk_id,
            "source_name": source_name,
            "source": source_name,
        },
    )


def _entry(document, *, combined_relevance: float, raw_score: float | None = None):
    return {
        "document": document,
        "raw_score": raw_score,
        "combined_relevance": combined_relevance,
        "hybrid_score": combined_relevance,
        "similarity": combined_relevance,
        "score": combined_relevance,
    }


class HybridRetrievalTests(unittest.TestCase):
    def test_bm25_scoring_boosts_exact_policy_terms(self):
        generic = _doc(
            "Managers should approve employee absences according to local guidance.",
            document_id="doc-generic",
            page=0,
            chunk_id="generic-1",
            source_name="Attendance Guideline",
        )
        specific = _doc(
            "Employees are entitled to 12 days of casual leave each year under the leave policy.",
            document_id="doc-specific",
            page=1,
            chunk_id="specific-1",
            source_name="Leave Policy",
        )

        ranked = score_bm25_candidates(
            "What is the casual leave entitlement?",
            [generic, specific],
            limit=5,
        )

        self.assertEqual(ranked[0][0].metadata["document_id"], "doc-specific")
        self.assertGreater(ranked[0][0].metadata.get("exact_query_term_hits", 0), 0)
        self.assertGreater(ranked[0][0].metadata.get("policy_keyword_hits", 0), 0)

    def test_hybrid_fusion_caps_bm25_only_chunk_even_when_it_is_an_exact_match(self):
        vector_generic = _doc(
            "Managers approve leave requests and maintain leave records.",
            document_id="doc-generic",
            page=0,
            chunk_id="generic-1",
            source_name="Leave Manual",
        )
        lexical_specific = _doc(
            "Employees are entitled to 12 days of casual leave per year under the leave policy.",
            document_id="doc-specific",
            page=1,
            chunk_id="specific-1",
            source_name="Leave Policy",
        )

        lexical_candidates = score_bm25_candidates(
            "How many casual leave days are allowed?",
            [lexical_specific],
            limit=5,
        )
        fused = fuse_retrieval_candidates(
            "How many casual leave days are allowed?",
            [(vector_generic, 0.83)],
            lexical_candidates,
            limit=5,
        )

        fused_ids = [document.metadata["document_id"] for document, _score in fused]
        self.assertIn("doc-specific", fused_ids)
        specific_entry = next((document, score) for document, score in fused if document.metadata["document_id"] == "doc-specific")
        self.assertIn("bm25", specific_entry[0].metadata.get("retrieval_channels", ()))
        self.assertGreater(specific_entry[0].metadata.get("hybrid_fusion_score", 0.0), 0.0)
        self.assertLessEqual(float(specific_entry[0].metadata.get("hybrid_seed_score", 1.0) or 1.0), 0.65)

    def test_retry_queries_are_disabled_temporarily(self):
        retry_queries = build_retry_queries("What is the carry forward limit for privilege leave?")

        self.assertEqual(retry_queries, ())

    def test_reranking_penalizes_repeated_documents(self):
        primary_doc_first = _doc(
            "Employees are entitled to 12 days of casual leave each year.",
            document_id="doc-primary",
            page=0,
            chunk_id="primary-1",
        )
        primary_doc_second = _doc(
            "Casual leave requests require manager approval before the leave begins.",
            document_id="doc-primary",
            page=1,
            chunk_id="primary-2",
        )
        secondary_doc = _doc(
            "Unused casual leave cannot be carried forward beyond the stated policy limit.",
            document_id="doc-secondary",
            page=2,
            chunk_id="secondary-1",
        )

        ranked_entries = post_retrieval_rank_entries(
            "What are the casual leave rules?",
            [
                _entry(primary_doc_first, combined_relevance=0.84, raw_score=0.84),
                _entry(primary_doc_second, combined_relevance=0.83, raw_score=0.83),
                _entry(secondary_doc, combined_relevance=0.81, raw_score=0.81),
            ],
            model=None,
        )

        ranked_ids = [entry["document"].metadata["document_id"] for entry in ranked_entries]
        self.assertEqual(ranked_ids[0], "doc-primary")
        self.assertEqual(ranked_ids[1], "doc-secondary")
        self.assertGreater(
            ranked_entries[1]["final_score"],
            ranked_entries[2]["final_score"],
        )

    def test_context_compression_merges_overlapping_chunks_and_dedupes_sentences(self):
        first_chunk = _doc(
            (
                "Employees are entitled to 12 days of casual leave each year. "
                "Leave requests require manager approval."
            ),
            document_id="doc-1",
            page=0,
            chunk_id="chunk-a",
        )
        second_chunk = _doc(
            (
                "Employees are entitled to 12 days of casual leave each year. "
                "Unused casual leave may not be carried forward."
            ),
            document_id="doc-1",
            page=0,
            chunk_id="chunk-b",
        )

        compressed = compress_context_for_question(
            "How many casual leave days are allowed?",
            [first_chunk, second_chunk],
        )
        context = compressed["context"]

        self.assertEqual(context.count("Employees are entitled to 12 days of casual leave each year."), 1)
        self.assertIn("Leave requests require manager approval.", context)
        self.assertIn("Unused casual leave may not be carried forward.", context)
        self.assertIn("Chunk ID: chunk-a, chunk-b", context)
        self.assertEqual(context.count("Document ID: doc-1"), 1)


if __name__ == "__main__":
    unittest.main()

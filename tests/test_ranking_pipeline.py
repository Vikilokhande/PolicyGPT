import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from backend.rag.query_normalizer import normalize_query_for_retrieval
from backend.rag.ranking_entries import rank_candidate_matches
from backend.rag.reranking import post_retrieval_rank_entries

LANGCHAIN_TEXT_SPLITTERS_AVAILABLE = importlib.util.find_spec("langchain_text_splitters") is not None

if LANGCHAIN_TEXT_SPLITTERS_AVAILABLE:
    from backend.rag.rag_retrieval_flow import _refine_final_matches
else:
    _refine_final_matches = None


def _doc(text: str, *, document_id: str, page: int, chunk_id: str, source_name: str):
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


class RankingPipelineTests(unittest.TestCase):
    def test_query_normalizer_rewrites_telegraphic_query(self):
        normalized = normalize_query_for_retrieval("hat goal work home leave")

        self.assertTrue(normalized.rewrite_applied)
        self.assertIn("goal", normalized.rewritten_question.lower())
        self.assertIn("work from home", normalized.rewritten_question.lower())

    def test_rank_candidate_matches_keeps_secondary_recall_candidates(self):
        secondary_match = _doc(
            "Employees may work remotely in exceptional cases with manager approval.",
            document_id="doc-low",
            page=0,
            chunk_id="low-1",
            source_name="Remote Work Guideline",
        )
        above_threshold = _doc(
            "The work from home policy explains the purpose, eligibility, and approval rules for remote work.",
            document_id="doc-high",
            page=1,
            chunk_id="high-1",
            source_name="Work From Home Policy",
        )

        ranked = rank_candidate_matches(
            "hat goal work home leave",
            [
                (secondary_match, 0.59),
                (above_threshold, 0.64),
            ],
        )

        ranked_document_ids = [document.metadata["document_id"] for document, _score in ranked]
        self.assertEqual(ranked_document_ids[0], "doc-high")
        self.assertIn("doc-low", ranked_document_ids)

    def test_post_retrieval_ranking_dedupes_duplicate_entries_and_keeps_best_score(self):
        duplicate_low = _doc(
            "Employees may extend leave with manager approval.",
            document_id="doc-extend",
            page=1,
            chunk_id="chunk-1",
            source_name="Leave Policy",
        )
        duplicate_high = _doc(
            "Employees may extend leave with manager approval.",
            document_id="doc-extend",
            page=1,
            chunk_id="chunk-1-variant",
            source_name="Leave Policy",
        )
        distinct = _doc(
            "Leave extensions require HR approval in exceptional cases.",
            document_id="doc-hr",
            page=2,
            chunk_id="chunk-2",
            source_name="HR Manual",
        )

        ranked_entries = post_retrieval_rank_entries(
            "Can employees extend leave?",
            [
                _entry(duplicate_low, combined_relevance=0.54, raw_score=0.18),
                _entry(duplicate_high, combined_relevance=0.82, raw_score=0.22),
                _entry(distinct, combined_relevance=0.71, raw_score=0.27),
            ],
            model=None,
        )

        self.assertEqual(len(ranked_entries), 2)
        self.assertEqual(ranked_entries[0]["document"].metadata["document_id"], "doc-extend")
        self.assertAlmostEqual(ranked_entries[0]["cross_encoder_score"], 0.82, places=4)
        self.assertGreater(ranked_entries[0]["final_score"], ranked_entries[1]["final_score"])

    def test_post_retrieval_ranking_falls_back_to_original_scores_when_reranker_fails(self):
        generic = _doc(
            "Purpose: This leave policy describes the overall policy framework for employees.",
            document_id="doc-generic",
            page=0,
            chunk_id="generic-1",
            source_name="Leave Policy",
        )
        specific = _doc(
            "Employees may extend leave only with HR approval and a written justification.",
            document_id="doc-specific",
            page=2,
            chunk_id="specific-1",
            source_name="Leave Policy",
        )

        class FailingModel:
            def predict(self, pairs, show_progress_bar=False, batch_size=8):
                raise RuntimeError("reranker unavailable")

        ranked_entries = post_retrieval_rank_entries(
            "Can employees extend leave?",
            [
                _entry(generic, combined_relevance=0.91, raw_score=0.12),
                _entry(specific, combined_relevance=0.68, raw_score=0.31),
            ],
            model=FailingModel(),
        )

        self.assertEqual(
            {entry["document"].metadata["document_id"] for entry in ranked_entries},
            {"doc-generic", "doc-specific"},
        )
        self.assertFalse(any(bool(entry.get("rerank_applied")) for entry in ranked_entries))

    def test_cross_encoder_reranking_penalizes_generic_sections(self):
        generic = _doc(
            "Purpose: This leave policy explains the overall purpose and scope for employees.",
            document_id="doc-generic",
            page=0,
            chunk_id="generic-1",
            source_name="Leave Policy",
        )
        generic.metadata["section_title"] = "Purpose"
        specific = _doc(
            "Employees may extend leave only with HR approval and a written justification.",
            document_id="doc-specific",
            page=2,
            chunk_id="specific-1",
            source_name="Leave Policy",
        )
        specific.metadata["section_title"] = "Leave Extension"

        class FakeModel:
            def predict(self, pairs, show_progress_bar=False, batch_size=8):
                return [0.81, 0.88]

        ranked_entries = post_retrieval_rank_entries(
            "Can employees extend leave?",
            [
                _entry(generic, combined_relevance=0.94, raw_score=0.11),
                _entry(specific, combined_relevance=0.66, raw_score=0.29),
            ],
            model=FakeModel(),
        )

        self.assertEqual(ranked_entries[0]["document"].metadata["document_id"], "doc-specific")
        self.assertGreater(ranked_entries[0]["rerank_score"], ranked_entries[1]["rerank_score"])

    def test_security_principles_reranking_boosts_answer_chunk(self):
        generic_security = _doc(
            "Humans are the weakest link in the information security chain unless everyone follows the policy.",
            document_id="doc-security",
            page=33,
            chunk_id="security-33",
            source_name="Security Policy",
        )
        generic_password = _doc(
            "Passwords should avoid common patterns and include work-related context required by the security policy.",
            document_id="doc-security",
            page=4,
            chunk_id="security-4",
            source_name="Security Policy",
        )
        principles_chunk = _doc(
            "Availability means the information is available when needed. "
            "Confidentiality ensures only authorized entities can read the information. "
            "Integrity ensures the information remains accurate and complete.",
            document_id="doc-security",
            page=36,
            chunk_id="security-36",
            source_name="Security Policy",
        )

        ranked_entries = post_retrieval_rank_entries(
            "What are the three principles of information security?",
            [
                {
                    "document": generic_security,
                    "raw_score": None,
                    "keyword_score": 0.2776,
                    "title_boost": 0.15,
                    "combined_relevance": 0.9751,
                    "final_score": 0.9751,
                },
                {
                    "document": generic_password,
                    "raw_score": None,
                    "keyword_score": 0.2655,
                    "title_boost": 0.15,
                    "combined_relevance": 0.9648,
                    "final_score": 0.9648,
                },
                {
                    "document": principles_chunk,
                    "raw_score": 0.062,
                    "vector_similarity": 0.0,
                    "keyword_score": 0.04,
                    "title_boost": 0.0,
                    "combined_relevance": 1.0,
                    "final_score": 1.0,
                },
            ],
            model=None,
        )

        ranked_pages = [entry["document"].metadata["page"] for entry in ranked_entries[:3]]
        self.assertIn(36, ranked_pages)
        principles_entry = next(entry for entry in ranked_entries if entry["document"].metadata["page"] == 36)
        self.assertGreater(principles_entry.get("domain_keyword_boost", 0.0), 0.0)

    def test_hybrid_ranking_keeps_entitlement_chunk_in_diverse_results(self):
        generic_leave_chunk = _doc(
            "Leave requests must be approved by the reporting manager before an employee proceeds on leave.",
            document_id="doc-approval",
            page=0,
            chunk_id="approval-1",
            source_name="Leave Manual",
        )
        entitlement_chunk = _doc(
            "Employees are entitled to 12 days of casual leave and 10 days of sick leave per year. "
            "This entitlement applies to all eligible employees under the leave policy.",
            document_id="doc-entitlement",
            page=1,
            chunk_id="entitlement-1",
            source_name="Leave Policy",
        )

        ranked = rank_candidate_matches(
            "What is the casual leave and sick leave entitlement?",
            [
                (generic_leave_chunk, 0.92),
                (entitlement_chunk, 0.61),
            ],
        )

        ranked_document_ids = [document.metadata["document_id"] for document, _score in ranked]
        self.assertIn("doc-entitlement", ranked_document_ids)
        self.assertIn("doc-approval", ranked_document_ids)

    @unittest.skipUnless(LANGCHAIN_TEXT_SPLITTERS_AVAILABLE, "langchain_text_splitters is not installed")
    def test_refinement_keeps_strong_chunk_from_later_document(self):
        weak_doc_a_1 = _doc(
            "Leave applications should be submitted to the manager one day in advance.",
            document_id="doc-a",
            page=0,
            chunk_id="doc-a-1",
            source_name="Leave Procedure",
        )
        weak_doc_a_2 = _doc(
            "Managers review leave applications and record them in the attendance system.",
            document_id="doc-a",
            page=1,
            chunk_id="doc-a-2",
            source_name="Leave Procedure",
        )
        weak_doc_a_3 = _doc(
            "Employees must follow the approval workflow before proceeding on leave.",
            document_id="doc-a",
            page=2,
            chunk_id="doc-a-3",
            source_name="Leave Procedure",
        )
        strong_doc_b = _doc(
            "Employees are entitled to 12 days of casual leave and 10 days of sick leave each calendar year.",
            document_id="doc-b",
            page=0,
            chunk_id="doc-b-1",
            source_name="Leave Policy",
        )

        def fake_vector_tier_candidates(question, tier, user_role, scope, document_id="", user_id="", tenant_id="default"):
            if document_id == "doc-a":
                return [
                    (weak_doc_a_1, 0.95),
                    (weak_doc_a_2, 0.93),
                    (weak_doc_a_3, 0.91),
                ]
            if document_id == "doc-b":
                return [(strong_doc_b, 0.62)]
            return []

        with (
            patch("backend.rag.rag_retrieval_flow.vector_tier_candidates", side_effect=fake_vector_tier_candidates),
            patch("backend.rag.rag_retrieval_flow._document_snapshot_candidates", return_value=[]),
        ):
            refined = _refine_final_matches(
                "What is the casual leave and sick leave entitlement?",
                "employee",
                "user-1",
                [
                    (weak_doc_a_1, 0.95),
                    (weak_doc_a_2, 0.93),
                    (weak_doc_a_3, 0.91),
                    (strong_doc_b, 0.62),
                ],
            )

        refined_document_ids = [document.metadata["document_id"] for document, _score in refined]
        self.assertIn("doc-b", refined_document_ids)

    def test_final_selection_does_not_drop_different_documents_with_same_page_number(self):
        leave_chunk = _doc(
            "Employees are entitled to 12 days of casual leave and 10 days of sick leave each year.",
            document_id="doc-leave",
            page=0,
            chunk_id="leave-1",
            source_name="Leave Policy",
        )
        carry_forward_chunk = _doc(
            "Employees may carry forward up to 10 days of annual leave into the next calendar year.",
            document_id="doc-carry-forward",
            page=0,
            chunk_id="carry-forward-1",
            source_name="Annual Leave Policy",
        )

        ranked = rank_candidate_matches(
            "What do the leave policy documents say about leave entitlement and carry forward?",
            [
                (leave_chunk, 0.88),
                (carry_forward_chunk, 0.84),
            ],
        )

        ranked_document_ids = [document.metadata["document_id"] for document, _score in ranked]
        self.assertIn("doc-leave", ranked_document_ids)
        self.assertIn("doc-carry-forward", ranked_document_ids)

    def test_rank_candidate_matches_returns_three_to_seven_diverse_chunks(self):
        candidates = [
            (
                _doc(
                    "Section 1 responsibilities: managers approve leave and maintain records.",
                    document_id="doc-handbook",
                    page=0,
                    chunk_id="doc-handbook-1",
                    source_name="Employee Handbook",
                ),
                0.86,
            ),
            (
                _doc(
                    "Section 2 responsibilities: employees must submit supporting documents for leave.",
                    document_id="doc-handbook",
                    page=1,
                    chunk_id="doc-handbook-2",
                    source_name="Employee Handbook",
                ),
                0.82,
            ),
            (
                _doc(
                    "Policy roles: HR validates exceptional leave requests and policy compliance.",
                    document_id="doc-policy",
                    page=2,
                    chunk_id="doc-policy-1",
                    source_name="Leave Policy",
                ),
                0.79,
            ),
            (
                _doc(
                    "Policy responsibilities: reporting managers escalate unresolved leave disputes.",
                    document_id="doc-policy",
                    page=3,
                    chunk_id="doc-policy-2",
                    source_name="Leave Policy",
                ),
                0.77,
            ),
            (
                _doc(
                    "Annual policy overview: roles and responsibilities are reviewed every year.",
                    document_id="doc-overview",
                    page=4,
                    chunk_id="doc-overview-1",
                    source_name="Policy Overview",
                ),
                0.74,
            ),
            (
                _doc(
                    "Appendix: contact HR for clarification on policy responsibilities.",
                    document_id="doc-appendix",
                    page=5,
                    chunk_id="doc-appendix-1",
                    source_name="HR Appendix",
                ),
                0.72,
            ),
        ]

        ranked = rank_candidate_matches(
            "What are the roles and responsibilities in the policy?",
            candidates,
        )

        self.assertGreaterEqual(len(ranked), 3)
        self.assertLessEqual(len(ranked), 7)
        pages = [document.metadata["page"] for document, _score in ranked]
        self.assertEqual(len(pages), len(set(pages)))


if __name__ == "__main__":
    unittest.main()

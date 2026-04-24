import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from backend.rag.answer_formatter import extract_consistent_numeric_answer
from backend.rag.cache_utils import build_answer_cache_key, should_bypass_cache_for_question

try:
    from backend.routes.query_answers import build_frontend_answer_payload, finalize_question_body
except ModuleNotFoundError:
    finalize_question_body = None
    build_frontend_answer_payload = None

try:
    from backend.routes.query_cache import prepare_question_payloads
except ModuleNotFoundError:
    prepare_question_payloads = None

LANGCHAIN_TEXT_SPLITTERS_AVAILABLE = importlib.util.find_spec("langchain_text_splitters") is not None

if LANGCHAIN_TEXT_SPLITTERS_AVAILABLE:
    from backend.rag.rag_retrieval_flow import _select_final_context_entries
else:
    _select_final_context_entries = None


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


class RagQualityControlsTests(unittest.TestCase):
    def test_numeric_consensus_prefers_specific_focus_term(self):
        context = (
            "Leave Carry forward: Employees are allowed to carry forward all of their unused "
            "Privilege leave (PL) to the succeeding year, provided that the maximum of unused "
            "leave carried forward does not exceed 90 days. "
            "Bereavement Leave allows an employee to receive paid leave because of the death of "
            "any immediate close family member. Entitlement: 5 Days. "
            "Relocation Transfer Leave. Entitlement: 3 Days."
        )

        numeric_answer = extract_consistent_numeric_answer(
            "How many bereavement leave days are allowed?",
            context,
        )

        self.assertIn("5 Days", numeric_answer)
        self.assertNotIn("90 days", numeric_answer.lower())

    @unittest.skipIf(finalize_question_body is None, "query_answers dependencies are not installed")
    def test_finalize_question_body_keeps_supported_numeric_llm_answer(self):
        context = (
            "Leave Carry forward: Employees are allowed to carry forward all of their unused "
            "Privilege leave (PL) to the succeeding year, provided that the maximum of unused "
            "leave carried forward does not exceed 90 days. "
            "Bereavement Leave allows an employee to receive paid leave because of the death of "
            "any immediate close family member. Entitlement: 5 Days."
        )

        final_body, reason, source = finalize_question_body(
            "5 Days",
            [],
            "How many bereavement leave days are allowed?",
            context,
            index=1,
            total_questions=1,
            source_lines=["Leave_Policy.pdf - Page 4"],
        )

        self.assertIn("5 Days", final_body)
        self.assertNotIn("90 days", final_body.lower())
        self.assertEqual(reason, "grounded-answer")
        self.assertEqual(source, "llm_supported")

    @unittest.skipIf(finalize_question_body is None, "query_answers dependencies are not installed")
    def test_finalize_question_body_keeps_not_found_without_context_override(self):
        with patch("backend.routes.query_answers.grounded_answer_from_context") as grounded_answer:
            final_body, reason, source = finalize_question_body(
                "The answer is not available here. Not found in document",
                [],
                "What happens to unused casual or sick leave?",
                "Leave without pay requires HR approval.",
                index=1,
                total_questions=1,
                source_lines=["Leave Policy - Page 2"],
            )

        grounded_answer.assert_not_called()
        self.assertIn("Not found in document", final_body)
        self.assertEqual(reason, "llm-not-found")
        self.assertEqual(source, "llm_not_found")

    @unittest.skipIf(finalize_question_body is None, "query_answers dependencies are not installed")
    def test_finalize_question_body_recovers_when_llm_returns_not_found_but_context_is_relevant(self):
        document = _doc(
            "The work from home policy aims to support productivity, flexibility, and business continuity.",
            document_id="doc-wfh",
            page=0,
            chunk_id="wfh-goal",
            source_name="Work_From_Home_Policy.pdf",
        )
        document.metadata["vector_similarity"] = 0.72
        document.metadata["final_score"] = 0.68

        final_body, reason, source = finalize_question_body(
            "Not found in document",
            [document],
            "What is the goal of the work from home policy?",
            "The work from home policy aims to support productivity, flexibility, and business continuity.",
            index=1,
            total_questions=1,
            source_lines=["Work_From_Home_Policy.pdf - Page 1"],
        )

        self.assertIn("support productivity", final_body.lower())
        self.assertEqual(reason, "extractive-context-grounded")
        self.assertEqual(source, "extractive_context")

    @unittest.skipIf(finalize_question_body is None, "query_answers dependencies are not installed")
    def test_finalize_question_body_does_not_chunk_fallback_over_non_empty_llm_answer(self):
        document = _doc(
            "Employee can apply leave without pay with HR approval.",
            document_id="doc-1",
            page=1,
            chunk_id="leave-without-pay",
        )

        with patch("backend.routes.query_answers.grounded_answer_from_context", return_value=("", "no_context")):
            final_body, reason, source = finalize_question_body(
                "Carry forward is allowed",
                [document],
                "What happens to unused casual or sick leave?",
                "Employee can apply leave without pay with HR approval.",
                index=1,
                total_questions=1,
                source_lines=["Leave Policy - Page 2"],
            )

        self.assertIn("Not found in document", final_body)
        self.assertEqual(reason, "ungrounded-llm-suppressed")
        self.assertEqual(source, "grounded_empty")

    @unittest.skipIf(finalize_question_body is None, "query_answers dependencies are not installed")
    def test_finalize_question_body_formats_clean_answer_and_single_source(self):
        primary_doc = _doc(
            "Casual Leave is used for unplanned personal commitments.",
            document_id="doc-1",
            page=1,
            chunk_id="leave-1",
            source_name="Leave_Policy.pdf",
        )
        duplicate_doc = _doc(
            "Casual Leave is used for unplanned personal commitments.",
            document_id="doc-99",
            page=1,
            chunk_id="leave-99",
            source_name="Leave_Policy.pdf",
        )
        primary_doc.metadata["score"] = 0.92
        duplicate_doc.metadata["score"] = 0.71

        final_body, reason, source = finalize_question_body(
            "According to the provided context, Casual Leave is used for unplanned personal commitments.",
            [duplicate_doc, primary_doc],
            "What type of leave is used for unplanned personal commitments?",
            "Casual Leave is used for unplanned personal commitments.",
            index=1,
            total_questions=1,
            source_lines=["Leave_Policy.pdf - Page 2", "Leave_Policy.pdf - Page 2"],
        )

        self.assertIn("Answer:", final_body)
        self.assertIn("Source:", final_body)
        self.assertIn("Casual Leave is used for unplanned personal commitments.", final_body)
        self.assertNotIn("According to the provided context", final_body)
        self.assertNotIn("Summary:", final_body)
        self.assertEqual(final_body.count("Leave_Policy.pdf - Page 2"), 1)
        self.assertEqual(reason, "grounded-answer")
        self.assertEqual(source, "llm_supported")

    @unittest.skipIf(build_frontend_answer_payload is None, "query_answers dependencies are not installed")
    def test_build_frontend_answer_payload_exposes_only_one_top_source(self):
        top_doc = _doc(
            "Casual Leave is used for unplanned personal commitments.",
            document_id="doc-top",
            page=1,
            chunk_id="top-1",
            source_name="Leave_Policy.pdf",
        )
        lower_doc = _doc(
            "Casual Leave is used for unplanned personal commitments.",
            document_id="doc-lower",
            page=1,
            chunk_id="lower-1",
            source_name="Leave_Policy.pdf",
        )
        top_doc.metadata["score"] = 0.94
        lower_doc.metadata["score"] = 0.58

        payload = build_frontend_answer_payload(
            "Answer:\nCasual Leave is used for unplanned personal commitments.\nSource:\nLeave_Policy.pdf - Page 2",
            [lower_doc, top_doc],
        )

        self.assertEqual(
            payload,
            {
                "answer": "Casual Leave is used for unplanned personal commitments.",
                "source": {"document_name": "Leave_Policy.pdf", "page": 2},
            },
        )

    @unittest.skipIf(build_frontend_answer_payload is None, "query_answers dependencies are not installed")
    def test_build_frontend_answer_payload_falls_back_when_source_page_is_missing(self):
        unresolved_page_doc = _doc(
            "Casual Leave is used for unplanned personal commitments.",
            document_id="doc-top",
            page=1,
            chunk_id="top-1",
            source_name="Leave_Policy.pdf",
        )
        unresolved_page_doc.metadata["page"] = None
        unresolved_page_doc.metadata["score"] = 0.94

        payload = build_frontend_answer_payload(
            "Answer:\nCasual Leave is used for unplanned personal commitments.",
            [unresolved_page_doc],
        )

        self.assertEqual(
            payload,
            {
                "answer": "Not found in document",
                "source": None,
            },
        )

    def test_answer_cache_key_changes_when_chunk_ids_change(self):
        shared_payload = dict(
            user_id=7,
            user_role="employee",
            question="What is the unused casual leave policy?",
            scope="company",
            document_id="",
            version="v-test",
            document_ids=["doc-1"],
        )

        key_a = build_answer_cache_key(**shared_payload, chunk_ids=["chunk-a", "chunk-b"])
        key_b = build_answer_cache_key(**shared_payload, chunk_ids=["chunk-a", "chunk-c"])

        self.assertNotEqual(key_a, key_b)

    def test_interrogative_questions_bypass_answer_cache(self):
        self.assertTrue(should_bypass_cache_for_question("What is the unused casual leave policy?"))
        self.assertTrue(should_bypass_cache_for_question("How many sick leave days are allowed?"))
        self.assertFalse(should_bypass_cache_for_question("unused casual leave policy"))

    @unittest.skipIf(prepare_question_payloads is None, "query_cache dependencies are not installed")
    def test_prepare_question_payloads_keeps_per_question_document_context(self):
        unused_leave_doc = _doc(
            "Employee can apply leave without pay with HR approval.",
            document_id="doc-unused",
            page=1,
            chunk_id="unused-leave",
        )
        exhausted_leave_doc = _doc(
            "If all leave balances are exhausted, leave without pay applies.",
            document_id="doc-exhausted",
            page=2,
            chunk_id="exhausted-leave",
        )

        compression_results = [
            {
                "context": "[Leave Policy - Page 2]\nDocument ID: doc-unused\nChunk ID: unused-leave\nContent:\nEmployee can apply leave without pay with HR approval.",
                "preview": "unused preview",
                "estimated_tokens": 24,
            },
            {
                "context": "[Leave Policy - Page 3]\nDocument ID: doc-exhausted\nChunk ID: exhausted-leave\nContent:\nIf all leave balances are exhausted, leave without pay applies.",
                "preview": "exhausted preview",
                "estimated_tokens": 22,
            },
        ]
        source_results = [
            {"lines": ["Leave Policy - Page 2"], "elapsed_ms": 1.0},
            {"lines": ["Leave Policy - Page 3"], "elapsed_ms": 1.0},
        ]

        def fake_source_resolution(_question, documents, *, max_sources=4):
            chunk_ids = [document.metadata["chunk_id"] for document in documents]
            if "unused-leave" in chunk_ids and "exhausted-leave" not in chunk_ids:
                return source_results[0]
            if "exhausted-leave" in chunk_ids and "unused-leave" not in chunk_ids:
                return source_results[1]
            if documents and documents[0].metadata["chunk_id"] == "unused-leave":
                return source_results[0]
            return source_results[1]

        with (
            patch("backend.routes.query_cache.compress_context_for_question", side_effect=compression_results),
            patch("backend.routes.query_cache.resolve_question_sources", side_effect=fake_source_resolution),
        ):
            payloads, total_tokens, total_source_elapsed = prepare_question_payloads(
                "What happens to unused casual or sick leave? What happens if all leave balances are exhausted?",
                [unused_leave_doc, exhausted_leave_doc],
            )

        self.assertEqual(len(payloads), 2)
        self.assertEqual([doc.metadata["chunk_id"] for doc in payloads[0]["docs"]], ["unused-leave"])
        self.assertEqual([doc.metadata["chunk_id"] for doc in payloads[1]["docs"]], ["exhausted-leave"])
        self.assertEqual(total_tokens, 46)
        self.assertEqual(total_source_elapsed, 2.0)

    @unittest.skipUnless(LANGCHAIN_TEXT_SPLITTERS_AVAILABLE, "langchain_text_splitters is not installed")
    def test_final_context_selection_dedupes_by_document_and_page_and_keeps_top_three(self):
        same_page_lower = _doc(
            "Employees may carry forward unused casual and sick leave with approval.",
            document_id="doc-1",
            page=0,
            chunk_id="doc-1-page-0-a",
        )
        same_page_higher = _doc(
            "Unused casual leave and sick leave balances are defined in the leave policy entitlements section.",
            document_id="doc-1",
            page=0,
            chunk_id="doc-1-page-0-b",
        )
        second_page = _doc(
            "Unused casual leave may be carried forward only within the stated policy limit.",
            document_id="doc-2",
            page=1,
            chunk_id="doc-2-page-1",
        )
        third_page = _doc(
            "Sick leave and casual leave entitlement rules apply to all eligible employees.",
            document_id="doc-3",
            page=2,
            chunk_id="doc-3-page-2",
        )
        fourth_page = _doc(
            "Unused leave references are tracked in the annual leave register.",
            document_id="doc-4",
            page=3,
            chunk_id="doc-4-page-3",
        )

        scored_entries = [
            {"document": same_page_lower, "raw_score": 0.28, "keyword_score": 0.10, "combined_relevance": 0.62},
            {"document": same_page_higher, "raw_score": 0.19, "keyword_score": 0.22, "combined_relevance": 0.86},
            {"document": second_page, "raw_score": 0.22, "keyword_score": 0.18, "combined_relevance": 0.78},
            {"document": third_page, "raw_score": 0.24, "keyword_score": 0.16, "combined_relevance": 0.74},
            {"document": fourth_page, "raw_score": 0.27, "keyword_score": 0.14, "combined_relevance": 0.68},
        ]

        with (
            patch("backend.rag.rag_retrieval_flow.scored_candidate_entries", return_value=scored_entries),
            patch("backend.rag.rag_retrieval_flow.semantic_similarity", return_value=0.91),
        ):
            selected_entries = _select_final_context_entries(
                "What is the unused casual sick leave policy?",
                [
                    (same_page_lower, 0.28),
                    (same_page_higher, 0.19),
                    (second_page, 0.22),
                    (third_page, 0.24),
                    (fourth_page, 0.27),
                ],
                strict_scope=False,
            )

        selected_chunk_ids = [entry["document"].metadata["chunk_id"] for entry in selected_entries]

        self.assertEqual(len(selected_entries), 3)
        self.assertIn("doc-1-page-0-b", selected_chunk_ids)
        self.assertNotIn("doc-1-page-0-a", selected_chunk_ids)
        self.assertNotIn("doc-4-page-3", selected_chunk_ids)

    @unittest.skipUnless(LANGCHAIN_TEXT_SPLITTERS_AVAILABLE, "langchain_text_splitters is not installed")
    def test_final_context_selection_falls_back_when_semantic_gate_filters_everything(self):
        first_doc = _doc(
            "Privilege leave entitlement is tracked in the annual leave policy section.",
            document_id="doc-1",
            page=0,
            chunk_id="doc-1-page-0",
        )
        second_doc = _doc(
            "Privilege leave days are described in the leave entitlement table for employees.",
            document_id="doc-2",
            page=1,
            chunk_id="doc-2-page-1",
        )

        scored_entries = [
            {
                "document": first_doc,
                "raw_score": 0.18,
                "vector_similarity": 0.63,
                "keyword_score": 0.46,
                "title_boost": 0.15,
                "combined_relevance": 0.82,
            },
            {
                "document": second_doc,
                "raw_score": 0.21,
                "vector_similarity": 0.61,
                "keyword_score": 0.42,
                "title_boost": 0.12,
                "combined_relevance": 0.79,
            },
        ]

        with (
            patch("backend.rag.rag_retrieval_flow.scored_candidate_entries", return_value=scored_entries),
            patch("backend.rag.rag_retrieval_flow.semantic_similarity", side_effect=[0.41, 0.39]),
        ):
            selected_entries = _select_final_context_entries(
                "How many privilege leave days are allowed per year?",
                [
                    (first_doc, 0.18),
                    (second_doc, 0.21),
                ],
                strict_scope=False,
            )

        self.assertGreaterEqual(len(selected_entries), 1)
        self.assertGreater(selected_entries[0].get("combined_score", 0.0), 0.0)


if __name__ == "__main__":
    unittest.main()

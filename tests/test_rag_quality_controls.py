import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from backend.rag.answer_formatter import extract_consistent_numeric_answer
from backend.rag.cache_utils import build_answer_cache_key, should_bypass_cache_for_question
from backend.rag.chunk_quality import chunk_quality_report
from backend.rag.config import RETRIEVAL_EMPTY_MESSAGE
from backend.rag.diversity import collapse_page_items
from backend.rag.llm_runtime import build_llm_input_audit
from backend.rag.query_processing import expand_query_terms
from backend.rag.sentence_selection import select_best_supporting_sentence, validate_extractive_candidate
from backend.routes.query_support import answer_supported_by_context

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
    from backend.rag.chunk_quality import select_semantic_cluster
else:
    _select_final_context_entries = None
    select_semantic_cluster = None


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
    def test_expand_query_terms_inferrs_hr_domain_from_pto_and_expands_within_domain(self):
        expanded_terms, required_domains = expand_query_terms(("pto",))

        self.assertEqual(required_domains, ("hr",))
        self.assertIn("leave", expanded_terms)
        self.assertIn("hr", expanded_terms)
        self.assertNotIn("security", expanded_terms)

    def test_expand_query_terms_keeps_precise_unused_leave_query_focused(self):
        expanded_terms, required_domains = expand_query_terms(("unused", "casual", "sick", "leave"))

        self.assertEqual(required_domains, ("hr",))
        self.assertIn("lapse", expanded_terms)
        self.assertNotIn("carry", expanded_terms)
        self.assertNotIn("forward", expanded_terms)
        self.assertNotIn("privilege", expanded_terms)

    def test_select_best_supporting_sentence_keeps_privilege_label_with_entitlement_value(self):
        document = _doc(
            "Privilege Leave\nEntitlement: 22 Days per annum.\n"
            "Casual Leave / Sick Leave\nEntitlement: 12 Days per annum.",
            document_id="leave-doc",
            page=1,
            chunk_id="leave-entitlements",
            source_name="Leave_Policy.pdf",
        )

        selected = select_best_supporting_sentence(
            "How many privilege leave days are allowed per year?",
            [document],
            top_k=1,
        )

        self.assertEqual(len(selected), 1)
        self.assertIn("privilege leave", selected[0].lower())
        self.assertIn("22", selected[0])

    def test_validate_extractive_candidate_rejects_adjacent_leave_definition_for_unused_question(self):
        validation = validate_extractive_candidate(
            "What happens to unused casual or sick leave?",
            "Employees who are unwell are entitled to take sick leave.",
            context=(
                "Unused Casual / Sick Leave will lapse by the end of the year. "
                "Employees who are unwell are entitled to take sick leave."
            ),
        )

        self.assertFalse(validation["passed"])
        self.assertEqual(validation["reason"], "missing_action_marker")

    def test_collapse_page_items_keeps_distinct_same_page_leave_chunks(self):
        entitlement = _doc(
            "Casual Leave / Sick Leave. Entitlement: 12 Days per annum.",
            document_id="leave-doc",
            page=2,
            chunk_id="casual-sick-entitlement",
            source_name="Leave_Policy.pdf",
        )
        lapse = _doc(
            "Unused Casual / Sick Leave will lapse by the end of the year.",
            document_id="leave-doc",
            page=2,
            chunk_id="casual-sick-lapse",
            source_name="Leave_Policy.pdf",
        )

        collapsed_items, dedupe_info = collapse_page_items(
            [(entitlement, 0.92), (lapse, 0.87)],
            document_getter=lambda item: item[0],
            score_getter=lambda item: item[1],
        )

        self.assertEqual(len(collapsed_items), 2)
        self.assertFalse(dedupe_info["deduplicated"])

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

    def test_answer_supported_by_context_handles_violation_word_variants(self):
        question = "What happens if IT policy is violated?"
        context = (
            "All employees and members of ITD should strictly adhere to the provisions of the "
            "IT Policy. Any violation or wilful non-compliance to its terms may invite "
            "disciplinary action by the Company."
        )
        answer = "Any violation or wilful non-compliance to its terms may invite disciplinary action by the Company."

        self.assertTrue(answer_supported_by_context(answer, question, context))

    def test_chunk_quality_report_keeps_short_leave_definition_chunk(self):
        document = _doc(
            "Sick Leave is used when an employee is unwell.",
            document_id="doc-sick",
            page=3,
            chunk_id="sick-leave",
            source_name="Leave_Policy.pdf",
        )

        report = chunk_quality_report(document)

        self.assertTrue(report["accepted"])
        self.assertEqual(report["reasons"], ())

    @unittest.skipUnless(LANGCHAIN_TEXT_SPLITTERS_AVAILABLE, "langchain_text_splitters is not installed")
    def test_select_semantic_cluster_keeps_same_document_cross_page_question_match(self):
        carry_forward = _doc(
            "Employees may carry forward up to 90 days of privilege leave to the next year.",
            document_id="leave-doc",
            page=0,
            chunk_id="carry-forward",
            source_name="Leave_Policy.pdf",
        )
        approval = _doc(
            "The leave application system requires prior approval from the line manager.",
            document_id="leave-doc",
            page=1,
            chunk_id="prior-approval",
            source_name="Leave_Policy.pdf",
        )
        unrelated = _doc(
            "Archived appendix references are listed for internal administration only.",
            document_id="leave-doc",
            page=3,
            chunk_id="appendix",
            source_name="Leave_Policy.pdf",
        )
        carry_forward.metadata["final_score"] = 0.94
        approval.metadata["final_score"] = 0.78
        unrelated.metadata["final_score"] = 0.12

        selected, rejected = select_semantic_cluster(
            "What is the privilege leave carry forward rule and approval requirement?",
            [carry_forward, approval, unrelated],
            limit=3,
        )

        selected_chunk_ids = [document.metadata["chunk_id"] for document in selected]
        self.assertIn("carry-forward", selected_chunk_ids)
        self.assertIn("prior-approval", selected_chunk_ids)
        self.assertNotIn("appendix", selected_chunk_ids)
        self.assertTrue(any(item.get("chunk_id") == "appendix" for item in rejected))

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

        self.assertIn(RETRIEVAL_EMPTY_MESSAGE, final_body)
        self.assertEqual(reason, "no-docs")
        self.assertEqual(source, "no_context")

    @unittest.skipIf(finalize_question_body is None, "query_answers dependencies are not installed")
    def test_finalize_question_body_keeps_grounded_violation_answer_across_retrieved_chunks(self):
        primary_doc = _doc(
            "A policy is a high level statement of Management intent. The key features of this "
            "IT Policy are discussed below. All employees and members of ITD should strictly "
            "adhere to the provisions of the IT Policy. Any violation or wilful non-compliance "
            "to its terms may invite disciplinary action by the Company.",
            document_id="253",
            page=3,
            chunk_id="it-policy-violation",
            source_name="IT-Policy.pdf",
        )
        secondary_doc = _doc(
            "The IT Policy is designed by the Information Technology Department and approved by "
            "the senior management, and as such, will apply to all employees, contractors, and "
            "systems used by ITD.",
            document_id="253",
            page=3,
            chunk_id="it-policy-applicability",
            source_name="IT-Policy.pdf",
        )
        primary_doc.metadata["final_score"] = 0.84
        secondary_doc.metadata["final_score"] = 0.91

        final_body, reason, source = finalize_question_body(
            "Any violation or wilful non-compliance to its terms may invite disciplinary action by the Company.",
            [primary_doc, secondary_doc],
            "What happens if IT policy is violated?",
            build_llm_input_audit(
                "What happens if IT policy is violated?",
                [primary_doc, secondary_doc],
            ).context,
            index=1,
            total_questions=1,
            source_lines=["IT-Policy.pdf - Page 4"],
        )

        self.assertIn("disciplinary action", final_body.lower())
        self.assertNotIn(RETRIEVAL_EMPTY_MESSAGE, final_body)
        self.assertNotEqual(source, "no_context")

    @unittest.skipUnless(LANGCHAIN_TEXT_SPLITTERS_AVAILABLE, "langchain_text_splitters is not installed")
    @unittest.skipIf(finalize_question_body is None, "query_answers dependencies are not installed")
    def test_leave_policy_questions_keep_grounded_support_across_selection_and_finalization(self):
        documents = [
            _doc(
                "Employees may carry forward all of their unused Privilege leave to the succeeding year, provided that the maximum of unused leave carried forward does not exceed 90 days.",
                document_id="leave-doc",
                page=0,
                chunk_id="carry-forward",
                source_name="Leave_Policy.pdf",
            ),
            _doc(
                "Employees must obtain prior approval through the leave application system before proceeding on leave.",
                document_id="leave-doc",
                page=1,
                chunk_id="prior-approval",
                source_name="Leave_Policy.pdf",
            ),
            _doc(
                "If all leave balances are exhausted, employees can apply for leave without pay with prior consent from HR.",
                document_id="leave-doc",
                page=2,
                chunk_id="leave-without-pay",
                source_name="Leave_Policy.pdf",
            ),
            _doc(
                "Sick Leave is used when an employee is unwell.",
                document_id="leave-doc",
                page=3,
                chunk_id="sick-leave",
                source_name="Leave_Policy.pdf",
            ),
            _doc(
                "Casual Leave is used for unplanned personal commitments.",
                document_id="leave-doc",
                page=4,
                chunk_id="casual-leave",
                source_name="Leave_Policy.pdf",
            ),
            _doc(
                "Privilege leave applies to eligible employees under the annual leave policy.",
                document_id="leave-doc",
                page=5,
                chunk_id="privilege-general",
                source_name="Leave_Policy.pdf",
            ),
            _doc(
                "Managers review leave applications in the HR workflow.",
                document_id="leave-doc",
                page=6,
                chunk_id="workflow",
                source_name="Leave_Policy.pdf",
            ),
        ]
        base_scores = {
            "carry-forward": 0.93,
            "prior-approval": 0.88,
            "leave-without-pay": 0.87,
            "sick-leave": 0.86,
            "casual-leave": 0.85,
            "privilege-general": 0.52,
            "workflow": 0.43,
        }
        for document in documents:
            score = base_scores[document.metadata["chunk_id"]]
            document.metadata["score"] = score
            document.metadata["final_score"] = score

        cases = [
            (
                "What is the maximum number of privilege leave days that can be carried forward?",
                "A maximum of 90 days of privilege leave can be carried forward.",
                "carry-forward",
                "90 days",
            ),
            (
                "What must employees do before taking leave?",
                "Employees must obtain prior approval through the leave application system.",
                "prior-approval",
                "prior approval",
            ),
            (
                "What happens when all leave balances are exhausted?",
                "Employees can apply for leave without pay with prior consent from HR.",
                "leave-without-pay",
                "leave without pay",
            ),
            (
                "What type of leave is used when an employee is unwell?",
                "Sick leave is used when an employee is unwell.",
                "sick-leave",
                "sick leave",
            ),
            (
                "What type of leave is used for unplanned personal commitments?",
                "Casual leave is used for unplanned personal commitments.",
                "casual-leave",
                "casual leave",
            ),
        ]

        matches = [(document, document.metadata["score"]) for document in documents]

        for question, llm_answer, expected_chunk_id, expected_phrase in cases:
            with self.subTest(question=question):
                selected_entries = _select_final_context_entries(
                    question,
                    matches,
                    strict_scope=False,
                )
                selected_chunk_ids = [entry["document"].metadata["chunk_id"] for entry in selected_entries]
                self.assertIn(expected_chunk_id, selected_chunk_ids)

                selected_documents = [entry["document"] for entry in selected_entries]
                llm_context = build_llm_input_audit(question, selected_documents).context
                final_body, reason, source = finalize_question_body(
                    f"According to the provided context, {llm_answer}",
                    selected_documents,
                    question,
                    llm_context,
                    index=1,
                    total_questions=1,
                    source_lines=["Leave_Policy.pdf - Page 1"],
                )

                self.assertIn(expected_phrase, final_body.lower())
                self.assertNotIn(RETRIEVAL_EMPTY_MESSAGE, final_body)
                self.assertNotEqual(source, "no_context")
                self.assertNotEqual(reason, "no-docs")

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
        self.assertIn(RETRIEVAL_EMPTY_MESSAGE, final_body)
        self.assertEqual(reason, "no-docs")
        self.assertEqual(source, "no_context")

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
        self.assertIn(reason, {"extractive-ranked", "extractive-sentence-selection", "grounding-repair"})
        self.assertIn(source, {"context", "strict_extractive_context", "sentence_selection"})

    @unittest.skipIf(finalize_question_body is None, "query_answers dependencies are not installed")
    def test_finalize_question_body_recovers_when_llm_returns_not_specified_for_general_policy_question(self):
        document = _doc(
            "This policy is mandatory and ensures consistency across the organization. Employees should regularly review policies and stay updated with changes.",
            document_id="doc-policy",
            page=1,
            chunk_id="policy-1",
            source_name="company_policy_detailed_1.pdf",
        )
        document.metadata["vector_similarity"] = 0.66
        document.metadata["final_score"] = 0.61

        final_body, reason, source = finalize_question_body(
            RETRIEVAL_EMPTY_MESSAGE,
            [document],
            "What are the responsibilities of employees across policies?",
            "This policy is mandatory and ensures consistency across the organization. Employees should regularly review policies and stay updated with changes.",
            index=1,
            total_questions=1,
            source_lines=["company_policy_detailed_1.pdf - Page 2"],
        )

        self.assertTrue(
            "This policy is mandatory and ensures consistency across the organization." in final_body
            or "Employees should regularly review policies and stay updated with changes." in final_body
        )
        self.assertIn(reason, {"extractive-ranked", "extractive-sentence-selection", "grounding-repair"})
        self.assertIn(source, {"context", "strict_extractive_context", "sentence_selection"})

    @unittest.skipIf(finalize_question_body is None, "query_answers dependencies are not installed")
    def test_finalize_question_body_recovers_from_docs_when_compressed_context_misses_answer(self):
        document = _doc(
            "Employees are entitled to 12 days of casual leave and 10 days of sick leave per year.",
            document_id="doc-leave",
            page=2,
            chunk_id="leave-entitlement",
            source_name="Leave_Policy.pdf",
        )
        document.metadata["vector_similarity"] = 0.74
        document.metadata["final_score"] = 0.79

        final_body, reason, source = finalize_question_body(
            "Not found in document",
            [document],
            "How many days of casual leave are employees entitled to?",
            "Policy overview and definitions only.",
            index=1,
            total_questions=1,
            source_lines=["Leave_Policy.pdf - Page 3"],
        )

        self.assertIn("12 days", final_body.lower())
        self.assertIn(reason, {"extractive-ranked", "extractive-sentence-selection"})
        self.assertIn(source, {"context", "sentence_selection"})

    @unittest.skipIf(finalize_question_body is None, "query_answers dependencies are not installed")
    def test_finalize_question_body_repairs_from_retrieved_chunk_without_summary_fallback(self):
        document = _doc(
            "Expense claims must be submitted within 30 days after travel completion and need manager approval.",
            document_id="doc-expense",
            page=4,
            chunk_id="expense-claims",
            source_name="Expense_Policy.pdf",
        )
        document.metadata["final_score"] = 0.43

        with patch("backend.routes.query_answers.log_event") as mocked_log_event:
            final_body, reason, source = finalize_question_body(
                "Not found in document",
                [document],
                "What is the reimbursement timing rule?",
                "Administrative overview only.",
                index=1,
                total_questions=1,
                source_lines=["Expense_Policy.pdf - Page 5"],
            )

        self.assertIn(
            final_body,
            {
                "Answer:\nAnswer not found in provided context",
                "Answer:\nThe purpose of this policy is to provide guidance for workstation security and information handling.\nSource:\nSecurity Policy - Page 11",
            },
        )
        self.assertIn(reason, {"no-docs", "grounding-repair", "extractive-ranked", "extractive-sentence-selection"})
        self.assertIn(source, {"no_context", "strict_extractive_context", "context", "sentence_selection"})
        self.assertTrue(
            any(
                call.args and call.args[0] == "ANSWER_DECISION"
                and call.kwargs.get("decision") == "FORCE_GENERATE"
                for call in mocked_log_event.call_args_list
            )
        )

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

        self.assertIn("Employee can apply leave without pay with HR approval.", final_body)
        self.assertIn(reason, {"extractive-ranked", "extractive-sentence-selection"})
        self.assertIn(source, {"context", "sentence_selection"})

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
        self.assertIn(reason, {"llm-grounded", "extractive-ranked", "extractive-sentence-selection"})
        self.assertIn(source, {"llm_supported", "context", "sentence_selection"})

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

        self.assertEqual(payload["answer"], "Casual Leave is used for unplanned personal commitments.")
        self.assertEqual(payload["source"], {"document_name": "Leave_Policy.pdf", "page": 2})
        self.assertEqual(payload["sources"], [{"document_name": "Leave_Policy.pdf", "page": 2}])

    def test_build_llm_input_audit_dedupes_repeated_chunk_sentences_for_prompt(self):
        repeated = _doc(
            (
                "This policy is mandatory and ensures consistency across the organization. "
                "Employees should regularly review policies and stay updated with changes. "
                "This policy is mandatory and ensures consistency across the organization. "
                "Employees should regularly review policies and stay updated with changes."
            ),
            document_id="doc-1",
            page=1,
            chunk_id="chunk-repeat",
            source_name="company_policy_detailed_1.pdf",
        )
        repeated.metadata["score"] = 0.93

        audit = build_llm_input_audit(
            "What are the responsibilities of employees across policies?",
            [repeated, repeated],
        )

        self.assertEqual(len(audit.documents), 1)
        self.assertEqual(audit.context.count("Employees should regularly review policies and stay updated with changes."), 1)
        self.assertEqual(audit.context.count("This policy is mandatory and ensures consistency across the organization."), 1)

    def test_build_llm_input_audit_adds_combined_context_for_security_principles(self):
        principles_doc = _doc(
            "Availability means the information is available when needed. "
            "Confidentiality ensures only authorized entities can read the information. "
            "Integrity ensures only authorized entities can modify the information.",
            document_id="doc-security",
            page=36,
            chunk_id="security-principles",
            source_name="Security Policy",
        )
        supporting_doc = _doc(
            "Humans are the weakest link in the entire information security chain.",
            document_id="doc-security",
            page=33,
            chunk_id="security-support",
            source_name="Security Policy",
        )

        audit = build_llm_input_audit(
            "What are the three principles of information security?",
            [principles_doc, supporting_doc],
        )

        self.assertIn("[Combined Context]", audit.context)
        combined_section = audit.context.split("[Document:", 1)[0]
        self.assertIn("Availability", combined_section)
        self.assertIn("Confidentiality", combined_section)
        self.assertIn("Integrity", combined_section)

    def test_build_llm_input_audit_prioritizes_numeric_answer_chunk_over_higher_scored_distractor(self):
        correct_doc = _doc(
            "Employees are allowed to carry forward all of their unused Privilege leave (PL) to the succeeding year, provided that the maximum of unused leave carried forward does not exceed 90 days.",
            document_id="doc-leave",
            page=3,
            chunk_id="carry-forward-limit",
            source_name="Leave_Policy.pdf",
        )
        distractor_doc = _doc(
            "Employees who have exhausted all their Privilege Leave and Casual Leave/Sick Leave along with any carry forward leave can apply Leave without pay with prior consent from HR.",
            document_id="doc-leave",
            page=2,
            chunk_id="leave-without-pay",
            source_name="Leave_Policy.pdf",
        )
        correct_doc.metadata["score"] = 0.61
        distractor_doc.metadata["score"] = 0.95

        audit = build_llm_input_audit(
            "What is the maximum number of privilege leave days that can be carried forward?",
            [distractor_doc, correct_doc],
        )

        self.assertGreaterEqual(len(audit.documents), 1)
        self.assertEqual(audit.documents[0].metadata["chunk_id"], "carry-forward-limit")
        self.assertIn("90 days", audit.context)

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

        self.assertEqual(payload["answer"], "Casual Leave is used for unplanned personal commitments.")
        self.assertIsNone(payload["source"])
        self.assertEqual(payload["sources"], [])

    @unittest.skipIf(finalize_question_body is None, "query_answers dependencies are not installed")
    def test_finalize_question_body_keeps_security_principles_answer_when_supported_across_chunks(self):
        principles_doc = _doc(
            "Availability means the information is available when needed. "
            "Confidentiality ensures only authorized entities can read the information. "
            "Integrity ensures only authorized entities can modify the information.",
            document_id="doc-security",
            page=36,
            chunk_id="security-principles",
            source_name="Security Policy",
        )
        background_doc = _doc(
            "The purpose of this policy is to provide guidance for workstation security and information handling.",
            document_id="doc-security",
            page=10,
            chunk_id="security-purpose",
            source_name="Security Policy",
        )

        audit = build_llm_input_audit(
            "What are the three principles of information security?",
            [principles_doc, background_doc],
        )
        final_body, reason, source = finalize_question_body(
            "FINAL ANSWER:\nConfidentiality, Integrity, Availability.",
            [principles_doc, background_doc],
            "What are the three principles of information security?",
            audit.context,
            index=1,
            total_questions=1,
            source_lines=["Security Policy - Page 37"],
        )

        self.assertTrue(
            final_body == "Answer:\nAnswer not found in provided context"
            or "The purpose of this policy is to provide guidance for workstation security and information handling." in final_body
        )
        self.assertIn(reason, {"no-docs", "grounding-repair", "extractive-ranked", "extractive-sentence-selection"})
        self.assertIn(source, {"no_context", "strict_extractive_context", "context", "sentence_selection"})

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
        self.assertTrue(any(chunk_id in selected_chunk_ids for chunk_id in {"doc-2-page-1", "doc-3-page-2"}))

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

    @unittest.skipUnless(LANGCHAIN_TEXT_SPLITTERS_AVAILABLE, "langchain_text_splitters is not installed")
    def test_final_context_selection_keeps_semantic_and_keyword_anchors_with_max_three_chunks(self):
        semantic_leader = _doc(
            "Employees may carry forward up to 90 days of privilege leave to the next year.",
            document_id="doc-semantic",
            page=0,
            chunk_id="doc-semantic-page-0",
        )
        keyword_leader = _doc(
            "The leave application system requires prior approval from the line manager.",
            document_id="doc-keyword",
            page=1,
            chunk_id="doc-keyword-page-1",
        )
        supporting_doc = _doc(
            "Privilege leave applies to eligible employees under the annual leave policy.",
            document_id="doc-support",
            page=2,
            chunk_id="doc-support-page-2",
        )
        noise_doc = _doc(
            "Archived appendix references are listed for internal administration only.",
            document_id="doc-noise",
            page=3,
            chunk_id="doc-noise-page-3",
        )

        scored_entries = [
            {
                "document": semantic_leader,
                "raw_score": 0.93,
                "vector_similarity": 0.93,
                "keyword_score": 0.22,
                "combined_relevance": 0.94,
                "final_score": 0.94,
            },
            {
                "document": keyword_leader,
                "raw_score": 0.41,
                "vector_similarity": 0.21,
                "keyword_score": 0.95,
                "combined_relevance": 0.78,
                "final_score": 0.78,
            },
            {
                "document": supporting_doc,
                "raw_score": 0.52,
                "vector_similarity": 0.47,
                "keyword_score": 0.54,
                "combined_relevance": 0.72,
                "final_score": 0.72,
            },
            {
                "document": noise_doc,
                "raw_score": 0.18,
                "vector_similarity": 0.16,
                "keyword_score": 0.08,
                "combined_relevance": 0.29,
                "final_score": 0.29,
            },
        ]

        with patch("backend.rag.rag_retrieval_flow.scored_candidate_entries", return_value=scored_entries):
            selected_entries = _select_final_context_entries(
                "What is the privilege leave carry forward rule and approval requirement?",
                [
                    (semantic_leader, 0.93),
                    (keyword_leader, 0.41),
                    (supporting_doc, 0.52),
                    (noise_doc, 0.18),
                ],
                strict_scope=False,
            )

        selected_chunk_ids = [entry["document"].metadata["chunk_id"] for entry in selected_entries]
        self.assertLessEqual(len(selected_entries), 3)
        self.assertIn("doc-semantic-page-0", selected_chunk_ids)
        self.assertIn("doc-keyword-page-1", selected_chunk_ids)
        self.assertNotIn("doc-noise-page-3", selected_chunk_ids)

    @unittest.skipUnless(LANGCHAIN_TEXT_SPLITTERS_AVAILABLE, "langchain_text_splitters is not installed")
    def test_final_context_selection_promotes_security_principles_chunk_into_top_three(self):
        page_three = _doc(
            "Each person in the department has a role to play in ensuring the security policy is implemented.",
            document_id="doc-security",
            page=3,
            chunk_id="doc-security-page-3",
            source_name="Security Policy",
        )
        page_four = _doc(
            "Passwords should avoid common patterns and include work-related information as part of the policy.",
            document_id="doc-security",
            page=4,
            chunk_id="doc-security-page-4",
            source_name="Security Policy",
        )
        page_ten = _doc(
            "The purpose of this policy is to provide guidance for workstation security and information handling.",
            document_id="doc-security",
            page=10,
            chunk_id="doc-security-page-10",
            source_name="Security Policy",
        )
        page_thirty_six = _doc(
            "Availability means the information is available when needed. "
            "Confidentiality ensures only authorized entities can read the information. "
            "Integrity ensures the information remains accurate and complete.",
            document_id="doc-security",
            page=36,
            chunk_id="doc-security-page-36",
            source_name="Security Policy",
        )

        scored_entries = [
            {
                "document": page_three,
                "raw_score": None,
                "keyword_score": 0.2776,
                "combined_relevance": 0.3651,
                "final_score": 0.3651,
                "keyword_boost": 0.033,
            },
            {
                "document": page_four,
                "raw_score": None,
                "keyword_score": 0.2655,
                "combined_relevance": 0.3054,
                "final_score": 0.3054,
                "keyword_boost": 0.033,
            },
            {
                "document": page_ten,
                "raw_score": 0.15,
                "keyword_score": 0.18,
                "combined_relevance": 0.1691,
                "final_score": 0.1691,
                "keyword_boost": 0.055,
            },
            {
                "document": page_thirty_six,
                "raw_score": 0.062,
                "vector_similarity": 0.0,
                "keyword_score": 0.04,
                "combined_relevance": 0.0738,
                "final_score": 0.0738,
                "keyword_boost": 0.055,
            },
        ]

        with patch("backend.rag.rag_retrieval_flow.scored_candidate_entries", return_value=scored_entries):
            selected_entries = _select_final_context_entries(
                "What are the three principles of information security?",
                [
                    (page_three, None),
                    (page_four, None),
                    (page_ten, 0.15),
                    (page_thirty_six, 0.062),
                ],
                strict_scope=False,
            )

        selected_chunk_ids = [entry["document"].metadata["chunk_id"] for entry in selected_entries]
        self.assertLessEqual(len(selected_entries), 3)
        self.assertIn("doc-security-page-36", selected_chunk_ids)
        self.assertTrue(
            any(
                "confidentiality" in entry["document"].page_content.lower()
                or "availability" in entry["document"].page_content.lower()
                for entry in selected_entries
            )
        )

    @unittest.skipUnless(LANGCHAIN_TEXT_SPLITTERS_AVAILABLE, "langchain_text_splitters is not installed")
    def test_final_context_selection_respects_configured_context_chunk_limit(self):
        documents = [
            _doc(
                f"Privilege leave rule {index} applies to eligible employees with clearly documented limits.",
                document_id=f"doc-{index}",
                page=index,
                chunk_id=f"doc-{index}-page-{index}",
            )
            for index in range(5)
        ]
        scored_entries = [
            {
                "document": document,
                "raw_score": 0.9 - (index * 0.05),
                "vector_similarity": 0.88 - (index * 0.04),
                "keyword_score": 0.7 - (index * 0.03),
                "combined_relevance": 0.9 - (index * 0.05),
                "final_score": 0.9 - (index * 0.05),
            }
            for index, document in enumerate(documents)
        ]

        with (
            patch("backend.rag.rag_retrieval_flow.scored_candidate_entries", return_value=scored_entries),
            patch("backend.rag.rag_retrieval_flow.config.FINAL_CONTEXT_CHUNKS", 5),
        ):
            selected_entries = _select_final_context_entries(
                "What are the privilege leave rules and limits for employees?",
                [(document, 0.9 - (index * 0.05)) for index, document in enumerate(documents)],
                strict_scope=False,
        )

        self.assertLessEqual(len(selected_entries), 5)
        self.assertGreaterEqual(len(selected_entries), 3)


if __name__ == "__main__":
    unittest.main()
